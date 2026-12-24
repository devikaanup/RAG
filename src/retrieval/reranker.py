"""Local CPU CrossEncoder reranker with numerically stable sigmoid calibration."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from src.models import RetrievalHit

DEFAULT_RERANKER_MODEL = "cross-encoder/ettin-reranker-32m-v1"


def sigmoid(logit: float) -> float:
    """Numerically stable sigmoid mapping raw logit -> calibrated probability in [0, 1]."""
    x = float(logit)
    if math.isnan(x):
        return 0.0
    if x >= 0.0:
        if x > 709.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))
    if x < -709.0:
        return 0.0
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def _extract_scalar_logits(raw_scores: Any, expected: int) -> list[float]:
    arr = np.asarray(raw_scores, dtype=np.float64)
    if arr.ndim == 0:
        logits = [float(arr)]
    elif arr.ndim == 1:
        logits = [float(v) for v in arr.tolist()]
    elif arr.ndim == 2:
        if arr.shape[1] == 1:
            logits = [float(v) for v in arr[:, 0].tolist()]
        elif arr.shape[1] == 2:
            logits = [float(v) for v in (arr[:, 1] - arr[:, 0]).tolist()]
        else:
            raise ValueError(f"Unexpected CrossEncoder output shape: {arr.shape}")
    else:
        raise ValueError(f"Unexpected CrossEncoder output ndim: {arr.ndim}")

    if len(logits) != expected:
        raise ValueError(f"Expected {expected} reranker scores, got {len(logits)}")
    return logits


class CrossEncoderReranker:
    """Lazy-loading CrossEncoder reranker preserving both raw logits and sigmoid probs."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        model: Any | None = None,
        device: str = "cpu",
        logit_shift: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.logit_shift = float(logit_shift)
        self._model = model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalHit],
        *,
        top_n: int = 5,
        max_candidates: int = 20,
    ) -> list[RetrievalHit]:
        """Score (query, hit.display_text) pairs and return top_n sorted by descending prob.

        Preserves raw CrossEncoder output on `rerank_logit` and applies optional `logit_shift`
        before sigmoid calibration (`sigmoid(logit - logit_shift)`) for shifted-logit models
        such as `cross-encoder/ettin-reranker-32m-v1`.
        """
        if not candidates or top_n <= 0:
            return []

        pool = list(candidates[:max_candidates])
        model = self.load()
        pairs = [(query, hit.display_text or hit.text) for hit in pool]
        raw_scores = model.predict(pairs)
        logits = _extract_scalar_logits(raw_scores, expected=len(pool))

        scored: list[RetrievalHit] = []
        for hit, logit in zip(pool, logits, strict=True):
            prob = sigmoid(logit - self.logit_shift)
            scored.append(
                hit.model_copy(
                    update={
                        "rerank_logit": float(logit),
                        "rerank_prob": float(prob),
                    }
                )
            )

        scored.sort(key=lambda h: (-(h.rerank_prob or 0.0), -(h.rerank_logit or 0.0), h.chunk_id))
        return scored[:top_n]
