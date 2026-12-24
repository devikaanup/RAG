"""Unit tests for deterministic confidence scoring and abstention gating."""

from __future__ import annotations

import math

from src.generation.confidence import check_abstention, compute_confidence
from src.models import ClaimVerification, RetrievalHit


def _hit(prob: float | None) -> RetrievalHit:
    return RetrievalHit(
        chunk_id="c1",
        doc_id="d1",
        source_file="a.md",
        doc_title="A",
        section_path="A > S",
        chunk_index=0,
        chunking_strategy="recursive_header",
        text="text",
        display_text="[A > S]\ntext",
        rerank_prob=prob,
    )


def _claim(status: str) -> ClaimVerification:
    return ClaimVerification(claim_text="claim", status=status)


def test_confidence_formula_top3_weights_and_partial_hits() -> None:
    hits = [_hit(0.9), _hit(0.6), _hit(0.3)]
    claims = [_claim("verified"), _claim("verified")]
    conf = compute_confidence(hits, claims)

    expected_ret = 0.5 * 0.9 + 0.3 * 0.6 + 0.2 * 0.3
    expected_comp = 0.45 * expected_ret + 0.55 * 1.0
    assert math.isclose(conf.retrieval, expected_ret, abs_tol=1e-4)
    assert conf.citation_coverage == 1.0
    assert conf.contradiction_penalty == 0.0
    assert math.isclose(conf.composite, expected_comp, abs_tol=1e-4)

    # Normalized weights for 2 hits: [0.5, 0.3] / 0.8
    conf2 = compute_confidence([_hit(0.8), _hit(0.4)], [_claim("verified"), _claim("unsupported")])
    expected_ret2 = (0.5 * 0.8 + 0.3 * 0.4) / 0.8
    assert math.isclose(conf2.retrieval, expected_ret2, abs_tol=1e-4)
    assert conf2.citation_coverage == 0.5


def test_confidence_contradiction_penalty_and_clamping_floor() -> None:
    hits = [_hit(0.2)]
    claims = [_claim("contradicted"), _claim("contradicted"), _claim("contradicted")]
    conf = compute_confidence(hits, claims)
    assert conf.contradiction_penalty == 0.75
    assert conf.composite == 0.0


def test_check_abstention_gate() -> None:
    abstain_empty, _ = check_abstention([], threshold=0.35)
    assert abstain_empty is True

    abstain_low, reason_low = check_abstention([_hit(0.34)], threshold=0.35)
    assert abstain_low is True
    assert reason_low is not None and "0.3400" in reason_low

    abstain_ok, reason_ok = check_abstention([_hit(0.35)], threshold=0.35)
    assert abstain_ok is False
    assert reason_ok is None
