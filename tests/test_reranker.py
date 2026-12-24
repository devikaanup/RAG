"""Unit tests for CrossEncoder reranker and numerically stable sigmoid calibration."""

from __future__ import annotations

import math
from unittest.mock import MagicMock

from src.models import RetrievalHit
from src.retrieval.reranker import CrossEncoderReranker, sigmoid


def _hit(chunk_id: str, text: str) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        doc_id="doc1",
        source_file="doc.md",
        doc_title="Doc",
        section_path="Doc > Sec",
        chunk_index=0,
        chunking_strategy="recursive_header",
        text=text,
        display_text=f"[Doc > Sec]\n{text}",
        rrf_score=0.01,
    )


def test_sigmoid_extreme_logits_no_overflow() -> None:
    assert math.isclose(sigmoid(0.0), 0.5, rel_tol=1e-12)
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(float("inf")) == 1.0
    assert sigmoid(-1000.0) == 0.0
    assert sigmoid(float("-inf")) == 0.0
    assert math.isclose(sigmoid(2.0), 1.0 / (1.0 + math.exp(-2.0)), rel_tol=1e-12)
    assert math.isclose(sigmoid(-2.0), 1.0 / (1.0 + math.exp(2.0)), rel_tol=1e-12)
    assert sigmoid(float("nan")) == 0.0


def test_reranker_preserves_logits_and_sorts_descending() -> None:
    mock_model = MagicMock()
    mock_model.predict.return_value = [-1.5, 2.4, 0.0]

    candidates = [
        _hit("c1", "low relevance"),
        _hit("c2", "exact match AZFD0010"),
        _hit("c3", "partial match"),
    ]
    reranker = CrossEncoderReranker(model=mock_model)
    out = reranker.rerank("AZFD0010", candidates, top_n=2)

    assert len(out) == 2
    assert [h.chunk_id for h in out] == ["c2", "c3"]
    assert math.isclose(out[0].rerank_logit, 2.4, rel_tol=1e-12)
    assert math.isclose(out[0].rerank_prob, sigmoid(2.4), rel_tol=1e-12)
    assert math.isclose(out[1].rerank_logit, 0.0, rel_tol=1e-12)
    assert math.isclose(out[1].rerank_prob, 0.5, rel_tol=1e-12)
    # Scores (query, hit.display_text) pairs
    pairs = mock_model.predict.call_args[0][0]
    assert pairs[0] == ("AZFD0010", "[Doc > Sec]\nlow relevance")


def test_reranker_caps_candidate_pool_at_20() -> None:
    mock_model = MagicMock()
    mock_model.predict.return_value = [float(i) for i in range(20)]
    candidates = [_hit(f"c{i}", f"text {i}") for i in range(25)]

    reranker = CrossEncoderReranker(model=mock_model)
    out = reranker.rerank("query", candidates, top_n=5, max_candidates=20)
    assert len(mock_model.predict.call_args[0][0]) == 20
    assert len(out) == 5
    assert out[0].chunk_id == "c19"


def test_reranker_logit_shift_preserves_raw_logit_and_calibrates_prob() -> None:
    mock_model = MagicMock()
    mock_model.predict.return_value = [6.65, 9.76]
    candidates = [_hit("oos", "Cosmos DB RU/s"), _hit("in_scope", "AZFD0010 error")]

    reranker = CrossEncoderReranker(model=mock_model, logit_shift=8.2)
    out = reranker.rerank("query", candidates, top_n=2)

    assert out[0].chunk_id == "in_scope"
    assert math.isclose(out[0].rerank_logit, 9.76, rel_tol=1e-12)
    assert math.isclose(out[0].rerank_prob, sigmoid(9.76 - 8.2), rel_tol=1e-12)
    assert out[0].rerank_prob > 0.35

    assert out[1].chunk_id == "oos"
    assert math.isclose(out[1].rerank_logit, 6.65, rel_tol=1e-12)
    assert math.isclose(out[1].rerank_prob, sigmoid(6.65 - 8.2), rel_tol=1e-12)
    assert out[1].rerank_prob < 0.35
