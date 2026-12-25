"""Offline LLM-as-judge using gemini-3.5-flash-lite cached in SQLite eval_cache."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

from src.db.sqlite_store import SQLiteStore

logger = logging.getLogger(__name__)

DEFAULT_JUDGE_MODEL = "gemini-3.5-flash-lite"
MAX_RETRY_ATTEMPTS = 4

_RETRY_DELAY_RE = re.compile(
    r"(?:Please retry in\s+|'retryDelay':\s*')(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)

JUDGE_SYSTEM_PROMPT = """\
You are a strict offline evaluation judge grading an Azure Functions RAG answer.
Compare `candidate_answer` strictly against `golden_answer`.
Return valid JSON with exactly these keys:
{
  "answer_correctness": 0 | 0.5 | 1,
  "completeness": 0 | 0.5 | 1,
  "rationale": "short one-sentence justification"
}
Scoring rubric:
- answer_correctness: 1 = factually accurate vs golden_answer; \
0.5 = partially accurate / minor omission; 0 = incorrect or contradicted.
- completeness: 1 = covers all key facts in golden_answer; \
0.5 = covers some key facts; 0 = misses core facts.
"""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_retry_delay_sec(exc: Exception) -> float | None:
    match = _RETRY_DELAY_RE.search(str(exc))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    if "perday" in msg or "per day" in msg:
        return False
    hinted = _extract_retry_delay_sec(exc)
    if hinted is not None and hinted > 120.0:
        return False
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    return any(tok in msg for tok in ("429", "resource_exhausted", "rate limit", "503"))


def _snap_score(val: Any) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 0.0
    if num >= 0.75:
        return 1.0
    if num >= 0.25:
        return 0.5
    return 0.0


def _parse_judge_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"Judge response is not valid JSON: {raw_text[:200]}") from None
        data = json.loads(match.group(0))
    return {
        "answer_correctness": _snap_score(data.get("answer_correctness")),
        "completeness": _snap_score(data.get("completeness")),
        "rationale": str(data.get("rationale", "")).strip(),
    }


@dataclass
class JudgeVerdict:
    """Graded offline judge output."""

    answer_correctness: float
    completeness: float
    rationale: str
    cached: bool = False


class OfflineJudge:
    """Rate-limited, SQLite-cached offline judge using gemini-3.5-flash-lite."""

    def __init__(
        self,
        api_key: str,
        sqlite_store: SQLiteStore | None = None,
        *,
        judge_model: str = DEFAULT_JUDGE_MODEL,
        min_interval_sec: float = 4.0,
        request_timeout_ms: int = 30_000,
        max_retries: int = MAX_RETRY_ATTEMPTS,
        genai_client: Any | None = None,
    ) -> None:
        self._api_key = api_key
        self._sqlite = sqlite_store
        self.judge_model = judge_model
        self.min_interval_sec = max(0.0, min_interval_sec)
        self.request_timeout_ms = max(1_000, request_timeout_ms)
        self.max_retries = min(max_retries, MAX_RETRY_ATTEMPTS)
        self._client = genai_client
        self._pace_lock = threading.Lock()
        self._last_ts = 0.0
        self.api_calls = 0
        self.cache_hits = 0

    def _get_client(self) -> Any:
        if self._client is None:
            if not self._api_key:
                raise RuntimeError("GEMINI_API_KEY is not set and eval_cache missed.")
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _pace(self) -> None:
        if self.min_interval_sec <= 0.0:
            return
        with self._pace_lock:
            now = time.monotonic()
            wait = self.min_interval_sec - (now - self._last_ts)
            if wait > 0.0 and self._last_ts > 0.0:
                time.sleep(wait)
            self._last_ts = time.monotonic()

    def grade(
        self,
        question: str,
        golden_answer: str,
        candidate_answer: str,
    ) -> JudgeVerdict:
        """Grade candidate_answer against golden_answer, checking SQLite eval_cache first."""
        prompt = (
            f"Question: {question.strip()}\n\n"
            f"Golden Answer: {golden_answer.strip()}\n\n"
            f"Candidate Answer: {candidate_answer.strip()}\n"
        )
        prompt_hash = _sha256(f"{JUDGE_SYSTEM_PROMPT}\n---\n{prompt}")

        if self._sqlite is not None:
            cached = self._sqlite.get_eval_cache(self.judge_model, prompt_hash)
            if cached is not None:
                parsed = _parse_judge_json(cached)
                self.cache_hits += 1
                return JudgeVerdict(
                    answer_correctness=parsed["answer_correctness"],
                    completeness=parsed["completeness"],
                    rationale=parsed["rationale"],
                    cached=True,
                )

        from google.genai import types

        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=JUDGE_SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            http_options=types.HttpOptions(timeout=self.request_timeout_ms),
        )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                resp = client.models.generate_content(
                    model=self.judge_model,
                    contents=prompt,
                    config=config,
                )
                self.api_calls += 1
                raw_text = getattr(resp, "text", "") or ""
                parsed = _parse_judge_json(raw_text)
                if self._sqlite is not None:
                    self._sqlite.put_eval_cache(
                        self.judge_model,
                        prompt_hash,
                        json.dumps(parsed),
                    )
                return JudgeVerdict(
                    answer_correctness=parsed["answer_correctness"],
                    completeness=parsed["completeness"],
                    rationale=parsed["rationale"],
                    cached=False,
                )
            except Exception as exc:
                last_exc = exc
                is_503 = getattr(exc, "code", None) == 503 or "503" in str(exc)
                eff_retries = min(self.max_retries, 1) if is_503 else self.max_retries
                if _is_retryable_error(exc) and attempt < eff_retries:
                    backoff = (2**attempt) * 1.5 + random.uniform(0.0, 0.75)
                    hinted = _extract_retry_delay_sec(exc)
                    delay = min(max(backoff, (hinted + 1.0) if hinted is not None else 0.0), 75.0)
                    logger.warning(
                        "Judge call failed (attempt %d/%d): %s; retrying in %.2fs",
                        attempt + 1,
                        eff_retries,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise

        if last_exc:
            raise last_exc
        raise RuntimeError("Unexpected judge termination.")
