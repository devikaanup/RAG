"""Deterministic confidence scoring and pre-LLM abstention gate (SPEC.md Section 7.3)."""

from __future__ import annotations

from collections.abc import Sequence

from src.models import ClaimVerification, ConfidenceBreakdown, RetrievalHit

TOP3_WEIGHTS: tuple[float, float, float] = (0.5, 0.3, 0.2)
CONTRADICTION_PENALTY_PER_CLAIM = 0.25


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def check_abstention(
    hits: Sequence[RetrievalHit],
    threshold: float = 0.35,
    *,
    require_rerank_prob: bool = True,
) -> tuple[bool, str | None]:
    """Gate the generator LLM behind the calibrated reranker confidence threshold.

    Returns (should_abstain, reason).
    """
    if not hits:
        return True, "No relevant documentation chunks were retrieved."

    top_prob = hits[0].rerank_prob
    if top_prob is None:
        if require_rerank_prob:
            return True, "Top retrieved chunk is missing a calibrated reranker probability."
        return False, None

    if top_prob < threshold:
        return (
            True,
            f"Best chunk confidence ({top_prob:.4f}) is below abstention threshold "
            f"({threshold:.2f}). Refusing to call the generator LLM to prevent ungrounded answers.",
        )
    return False, None


def compute_retrieval_confidence(hits: Sequence[RetrievalHit]) -> float:
    """Weighted average of top-3 rerank_prob values [0.5, 0.3, 0.2], normalized for <3 hits."""
    probs = [h.rerank_prob for h in hits[:3] if h.rerank_prob is not None]
    if not probs:
        return 0.0
    weights = TOP3_WEIGHTS[: len(probs)]
    weight_sum = sum(weights)
    weighted_avg = sum(w * p for w, p in zip(weights, probs, strict=True)) / weight_sum
    return clamp(weighted_avg, 0.0, 1.0)


def compute_confidence(
    hits: Sequence[RetrievalHit],
    claim_verifications: Sequence[ClaimVerification],
) -> ConfidenceBreakdown:
    """Compute deterministic composite confidence (never LLM self-reported).

    Formula:
        retrieval_confidence = weighted avg of top-3 rerank_prob ([0.5, 0.3, 0.2])
        citation_coverage    = verified_claims / max(total_factual_claims, 1)
        contradiction_penalty = 0.25 * contradicted_count (capped for model bounds)
        composite            = clamp(0.45 * retrieval + 0.55 * coverage - penalty, 0.0, 1.0)
    """
    retrieval_conf = compute_retrieval_confidence(hits)
    total_claims = len(claim_verifications)
    verified_count = sum(1 for c in claim_verifications if c.status == "verified")
    contradicted_count = sum(1 for c in claim_verifications if c.status == "contradicted")

    citation_coverage = clamp(verified_count / max(total_claims, 1), 0.0, 1.0)
    raw_penalty = CONTRADICTION_PENALTY_PER_CLAIM * contradicted_count
    composite = clamp(0.45 * retrieval_conf + 0.55 * citation_coverage - raw_penalty, 0.0, 1.0)

    return ConfidenceBreakdown(
        retrieval=round(retrieval_conf, 4),
        citation_coverage=round(citation_coverage, 4),
        contradiction_penalty=round(clamp(raw_penalty, 0.0, 1.0), 4),
        composite=round(composite, 4),
    )
