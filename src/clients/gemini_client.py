"""Rate-limited Google GenAI client wrapper with SQLite embedding cache & L2 normalization."""

from __future__ import annotations

import hashlib
import logging
import random
import re
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.db.sqlite_store import SQLiteStore

logger = logging.getLogger(__name__)

MAX_RETRY_ATTEMPTS = 4  # Capped at 4 retries on HTTP 429 / transient errors


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Manually L2-normalize an MRL embedding vector (required when dim < 3072)."""
    arr = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr.astype(float).tolist()
    return (arr / norm).astype(float).tolist()


_RETRY_DELAY_RE = re.compile(
    r"(?:Please retry in\s+|'retryDelay':\s*')(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)


def _extract_retry_delay_sec(exc: Exception) -> float | None:
    """Parse server-provided retryDelay / 'Please retry in Xs' from a 429 error."""
    match = _RETRY_DELAY_RE.search(str(exc))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _is_retryable_error(exc: Exception) -> bool:
    """Detect HTTP 429 / RPM rate-limit or transient 5xx responses (fail fast on daily caps)."""
    msg = str(exc).lower()
    # Daily quota exhaustion won't recover within retry backoff; fail fast so cache stays safe.
    if "perday" in msg or "per day" in msg:
        return False
    hinted = _extract_retry_delay_sec(exc)
    if hinted is not None and hinted > 120.0:
        return False
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    return any(
        token in msg
        for token in (
            "429",
            "rate limit",
            "resource_exhausted",
            "quota",
            "too many requests",
            "temporarily unavailable",
            "503",
        )
    )


@dataclass
class EmbeddingStats:
    """Counters for verifying cache hits and zero wasted quota."""

    cache_hits: int = 0
    cache_misses: int = 0
    api_calls: int = 0
    embedded_texts: int = 0


class GeminiClient:
    """Wrapper around google-genai providing cached, L2-normalized embeddings."""

    def __init__(
        self,
        api_key: str,
        sqlite_store: SQLiteStore | None = None,
        embedding_model: str = "gemini-embedding-001",
        embedding_dim: int = 768,
        embed_batch_size: int = 20,
        embed_min_interval_sec: float = 0.2,
        embed_max_texts_per_min: int = 85,
        llm_min_interval_sec: float = 6.0,
        max_retries: int = MAX_RETRY_ATTEMPTS,
        genai_client: Any | None = None,
    ) -> None:
        self._api_key = api_key
        self._sqlite = sqlite_store
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self.embed_batch_size = max(1, embed_batch_size)
        self.embed_min_interval_sec = max(0.0, embed_min_interval_sec)
        self.embed_max_texts_per_min = max(0, embed_max_texts_per_min)
        self.llm_min_interval_sec = max(0.0, llm_min_interval_sec)
        self.max_retries = min(max_retries, MAX_RETRY_ATTEMPTS)
        self._client = genai_client
        self._pace_lock = threading.Lock()
        self._last_embed_ts = 0.0
        self._embed_window: deque[tuple[float, int]] = deque()
        self.stats = EmbeddingStats()

    def _get_client(self) -> Any:
        if self._client is None:
            if not self._api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set and embedding was not found in SQLite cache."
                )
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _pace_embed(self, batch_len: int = 1) -> None:
        if self.embed_min_interval_sec <= 0 and self.embed_max_texts_per_min <= 0:
            return
        with self._pace_lock:
            now = time.monotonic()
            # Sliding 60-second window to stay under Free Tier RPM (100 texts/min)
            if self.embed_max_texts_per_min > 0:
                while self._embed_window and (now - self._embed_window[0][0]) >= 60.5:
                    self._embed_window.popleft()
                used = sum(count for _, count in self._embed_window)
                if used + batch_len > self.embed_max_texts_per_min and self._embed_window:
                    sleep_for = 60.5 - (now - self._embed_window[0][0])
                    if sleep_for > 0:
                        logger.info(
                            "Pacing embed batch (%d texts; %d/%d used in window): sleeping %.1fs",
                            batch_len,
                            used,
                            self.embed_max_texts_per_min,
                            sleep_for,
                        )
                        time.sleep(sleep_for)
                    now = time.monotonic()
                    while self._embed_window and (now - self._embed_window[0][0]) >= 60.5:
                        self._embed_window.popleft()

            elapsed = now - self._last_embed_ts
            wait = self.embed_min_interval_sec - elapsed
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._last_embed_ts = now
            if self.embed_max_texts_per_min > 0:
                self._embed_window.append((now, batch_len))

    def _call_embed_batch(
        self,
        batch_texts: list[str],
        task_type: str,
        model: str,
        output_dim: int,
    ) -> list[list[float]]:
        from google.genai import types

        client = self._get_client()
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=output_dim,
        )

        for attempt in range(self.max_retries + 1):
            self._pace_embed(len(batch_texts))
            try:
                response = client.models.embed_content(
                    model=model,
                    contents=batch_texts,
                    config=config,
                )
                self.stats.api_calls += 1
                self.stats.embedded_texts += len(batch_texts)
                embeddings = getattr(response, "embeddings", None)
                if not embeddings or len(embeddings) != len(batch_texts):
                    raise RuntimeError(
                        f"Expected {len(batch_texts)} embeddings from {model}, "
                        f"got {0 if not embeddings else len(embeddings)}"
                    )
                return [l2_normalize(emb.values) for emb in embeddings]
            except Exception as exc:
                if _is_retryable_error(exc) and attempt < self.max_retries:
                    backoff = (2**attempt) * 1.5 + random.uniform(0.0, 0.75)
                    hinted = _extract_retry_delay_sec(exc)
                    delay = min(max(backoff, (hinted + 1.0) if hinted is not None else 0.0), 75.0)
                    logger.warning(
                        "Embedding call failed (attempt %d/%d): %s; retrying in %.2fs",
                        attempt + 1,
                        self.max_retries,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise

        raise RuntimeError("Exceeded maximum embedding retries.")

    def embed_texts(
        self,
        texts: Sequence[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        model: str | None = None,
        output_dim: int | None = None,
    ) -> list[list[float]]:
        """Embed texts using SQLite cache + batching + manual L2 normalization."""
        if not texts:
            return []

        active_model = model or self.embedding_model
        active_dim = output_dim or self.embedding_dim

        hashes = [sha256_text(t) for t in texts]
        resolved: dict[str, list[float]] = {}

        if self._sqlite is not None:
            cached = self._sqlite.get_cached_embeddings_batch(
                model=active_model,
                output_dim=active_dim,
                task_type=task_type,
                text_sha256s=hashes,
            )
            resolved.update(cached)

        # Deduplicate misses while preserving order
        missing_pairs: list[tuple[str, str]] = []
        seen_missing: set[str] = set()
        for text, digest in zip(texts, hashes, strict=True):
            if digest in resolved:
                self.stats.cache_hits += 1
            else:
                self.stats.cache_misses += 1
                if digest not in seen_missing:
                    seen_missing.add(digest)
                    missing_pairs.append((digest, text))

        # Batch API calls for cache misses
        for start in range(0, len(missing_pairs), self.embed_batch_size):
            batch = missing_pairs[start : start + self.embed_batch_size]
            batch_hashes = [d for d, _ in batch]
            batch_texts = [t for _, t in batch]
            vectors = self._call_embed_batch(
                batch_texts=batch_texts,
                task_type=task_type,
                model=active_model,
                output_dim=active_dim,
            )
            new_entries = dict(zip(batch_hashes, vectors, strict=True))
            resolved.update(new_entries)
            if self._sqlite is not None:
                self._sqlite.put_cached_embeddings(
                    model=active_model,
                    output_dim=active_dim,
                    task_type=task_type,
                    items=new_entries,
                )

        return [resolved[digest] for digest in hashes]

    def embed_query(
        self,
        query: str,
        model: str | None = None,
        output_dim: int | None = None,
    ) -> list[float]:
        """Embed a single query string with task_type='RETRIEVAL_QUERY'."""
        return self.embed_texts(
            [query],
            task_type="RETRIEVAL_QUERY",
            model=model,
            output_dim=output_dim,
        )[0]
