"""Grounded answer synthesis via google-genai with pacing, 429 backoff, and fallback."""

from __future__ import annotations

import logging
import random
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.generation.prompts import GROUNDED_SYSTEM_PROMPT, build_user_prompt
from src.models import RetrievalHit

logger = logging.getLogger(__name__)

DEFAULT_PRIMARY_MODEL = "gemini-4-hydrogen"
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash-lite"
MAX_RETRY_ATTEMPTS = 4

_VALID_THINKING_LEVELS = frozenset({"low", "medium", "high"})
_RETRY_DELAY_RE = re.compile(
    r"(?:Please retry in\s+|'retryDelay':\s*')(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)


def _extract_retry_delay_sec(exc: Exception) -> float | None:
    match = _RETRY_DELAY_RE.search(str(exc))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _is_quota_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "resource_exhausted", "quota", "rate limit"))


def _is_overload_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 503:
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("503", "unavailable", "high demand", "overloaded"))


def _is_fallback_eligible(exc: Exception) -> bool:
    return _is_quota_error(exc) or _is_overload_error(exc)


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    if "perday" in msg or "per day" in msg:
        return True
    hinted = _extract_retry_delay_sec(exc)
    return hinted is not None and hinted > 120.0


def _is_retryable_error(exc: Exception) -> bool:
    if _is_daily_quota_error(exc):
        return False
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("429", "resource_exhausted", "rate limit", "too many requests", "503")
    )


@dataclass
class SynthesisResult:
    """Generated answer text paired with the model that succeeded."""

    text: str
    model_used: str


class GeminiSynthesizer:
    """Calls Gemini with strict grounded prompt, thinking_level, pacing, and fallback."""

    def __init__(
        self,
        api_key: str,
        *,
        primary_model: str = DEFAULT_PRIMARY_MODEL,
        fallback_model: str = DEFAULT_FALLBACK_MODEL,
        thinking_level: str = "low",
        min_interval_sec: float = 6.0,
        request_timeout_ms: int = 30_000,
        max_retries: int = MAX_RETRY_ATTEMPTS,
        genai_client: Any | None = None,
    ) -> None:
        normalized_level = thinking_level.strip().lower()
        if normalized_level == "minimal" or normalized_level not in _VALID_THINKING_LEVELS:
            raise ValueError(
                f"Invalid thinking_level {thinking_level!r}; "
                "must be one of 'low', 'medium', or 'high' ('minimal' is rejected)."
            )
        self._api_key = api_key
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.thinking_level = normalized_level
        self.min_interval_sec = max(0.0, min_interval_sec)
        self.request_timeout_ms = max(1_000, request_timeout_ms)
        self.max_retries = min(max_retries, MAX_RETRY_ATTEMPTS)
        self._client = genai_client
        self._pace_lock = threading.Lock()
        self._last_call_ts = 0.0
        self.llm_calls = 0

    def _get_client(self) -> Any:
        if self._client is None:
            if not self._api_key:
                raise RuntimeError("GEMINI_API_KEY is not set; cannot call generator LLM.")
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _pace(self) -> None:
        if self.min_interval_sec <= 0.0:
            return
        with self._pace_lock:
            now = time.monotonic()
            elapsed = now - self._last_call_ts
            wait = self.min_interval_sec - elapsed
            if wait > 0.0 and self._last_call_ts > 0.0:
                time.sleep(wait)
            self._last_call_ts = time.monotonic()

    def _build_config(self, model_name: str) -> Any:
        from google.genai import types

        kwargs: dict[str, Any] = {
            "system_instruction": GROUNDED_SYSTEM_PROMPT,
            "temperature": 0.0,
            "http_options": types.HttpOptions(timeout=self.request_timeout_ms),
        }
        # Set thinking_level on Gemini 4 Hydrogen (never "minimal", no cachedContents,
        # and no low hardcoded max_output_tokens cap).
        if "gemini-4" in model_name:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=self.thinking_level.upper()
            )
        return types.GenerateContentConfig(**kwargs)

    def _invoke_model(
        self,
        model_name: str,
        user_prompt: str,
        *,
        max_retries_override: int | None = None,
    ) -> str:
        client = self._get_client()
        config = self._build_config(model_name)
        retries = self.max_retries if max_retries_override is None else max_retries_override

        for attempt in range(retries + 1):
            self._pace()
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=config,
                )
                self.llm_calls += 1
                text = getattr(response, "text", None)
                if not isinstance(text, str) or not text.strip():
                    raise RuntimeError(f"Model {model_name} returned empty text response.")
                return text.strip()
            except Exception as exc:
                # Cap retries at 1 on 503 overload so we fall back quickly instead of stalling.
                effective_retries = min(retries, 1) if _is_overload_error(exc) else retries
                if _is_retryable_error(exc) and attempt < effective_retries:
                    backoff = (2**attempt) * 1.5 + random.uniform(0.0, 0.75)
                    hinted = _extract_retry_delay_sec(exc)
                    delay = min(max(backoff, (hinted + 1.0) if hinted is not None else 0.0), 75.0)
                    logger.warning(
                        "LLM call (%s) failed (attempt %d/%d): %s; retrying in %.2fs",
                        model_name,
                        attempt + 1,
                        effective_retries,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise

        raise RuntimeError(f"Exceeded max retries for model {model_name}.")

    def generate(self, question: str, hits: Sequence[RetrievalHit]) -> SynthesisResult:
        """Generate a grounded cited answer; falls back on quota (429) or overload (503)."""
        user_prompt = build_user_prompt(question, hits)
        try:
            text = self._invoke_model(self.primary_model, user_prompt)
            return SynthesisResult(text=text, model_used=self.primary_model)
        except Exception as exc:
            if (
                self.fallback_model
                and self.fallback_model != self.primary_model
                and _is_fallback_eligible(exc)
            ):
                logger.warning(
                    "Primary model %s failed (%s); falling back to %s.",
                    self.primary_model,
                    exc,
                    self.fallback_model,
                )
                text = self._invoke_model(self.fallback_model, user_prompt)
                return SynthesisResult(text=text, model_used=self.fallback_model)
            raise
