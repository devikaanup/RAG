"""Strict unit tests for 1-indexed weighted Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math

import pytest

from src.models import RetrievalHit
from src.retrieval.fusion import reciprocal_rank_fusion


def _hit(chunk_id: str, **kwargs) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        doc_id="doc1",
        source_file="doc.md",
        doc_title="Doc",
        section_path="Doc > Sec",
        chunk_index=0,
        chunking_strategy="recursive_header",
        text=f"text-{chunk_id}",
        display_text=f"[Doc > Sec]\ntext-{chunk_id}",
        **kwargs,
    )


def test_weighted_rrf_exact_one_indexed_math() -> None:
    dense = [
        _hit("A", dense_rank=1, dense_score=0.92),
        _hit("B", dense_rank=2, dense_score=0.81),
    ]
    sparse = [
        _hit("B", sparse_rank=1, sparse_score=24.5),
        _hit("C", sparse_rank=2, sparse_score=19.2),
    ]
    fused = reciprocal_rank_fusion(dense, sparse, k=60, dense_weight=0.6, sparse_weight=0.4)
    by_id = {h.chunk_id: h for h in fused}

    expected_a = 0.6 / 61
    expected_b = 0.6 / 62 + 0.4 / 61
    expected_c = 0.4 / 62

    assert [h.chunk_id for h in fused] == ["B", "A", "C"]
    assert math.isclose(by_id["A"].rrf_score, expected_a, rel_tol=1e-12)
    assert math.isclose(by_id["B"].rrf_score, expected_b, rel_tol=1e-12)
    assert math.isclose(by_id["C"].rrf_score, expected_c, rel_tol=1e-12)

    # Absent list contributes 0 and keeps rank/score None
    assert by_id["A"].dense_rank == 1
    assert by_id["A"].sparse_rank is None
    assert by_id["A"].sparse_score is None
    assert by_id["B"].dense_rank == 2
    assert by_id["B"].sparse_rank == 1
    assert by_id["C"].dense_rank is None
    assert by_id["C"].sparse_rank == 2


def test_rrf_deterministic_tie_breaking_by_chunk_id() -> None:
    dense = [_hit("z-chunk", dense_rank=1)]
    sparse = [_hit("a-chunk", sparse_rank=1)]
    # Equal weights -> exact RRF tie (0.5 / 61 each); chunk_id ascending wins
    fused = reciprocal_rank_fusion(dense, sparse, k=60, dense_weight=0.5, sparse_weight=0.5)
    assert [h.chunk_id for h in fused] == ["a-chunk", "z-chunk"]
    assert math.isclose(fused[0].rrf_score, fused[1].rrf_score, rel_tol=1e-12)


def test_rrf_handles_empty_lists_and_invalid_params() -> None:
    assert reciprocal_rank_fusion([], []) == []
    only_sparse = reciprocal_rank_fusion([], [_hit("S1")])
    assert len(only_sparse) == 1
    assert math.isclose(only_sparse[0].rrf_score, 0.4 / 61, rel_tol=1e-12)

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], dense_weight=-0.1)
