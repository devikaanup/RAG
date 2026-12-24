"""Pure deterministic weighted Reciprocal Rank Fusion (RRF) — SPEC.md Section 7.2."""

from __future__ import annotations

from collections.abc import Sequence

from src.models import RetrievalHit


def reciprocal_rank_fusion(
    dense_hits: Sequence[RetrievalHit],
    sparse_hits: Sequence[RetrievalHit],
    *,
    k: int = 60,
    dense_weight: float = 0.6,
    sparse_weight: float = 0.4,
) -> list[RetrievalHit]:
    """Fuse dense and sparse hit lists using 1-indexed weighted RRF.

    Formula:
        RRF(d) = sum_{r in {dense, sparse}} w_r / (k + rank_r(d))
    where rank_r(d) is 1-indexed. Absent hits contribute 0 for that list.
    Ties break deterministically by chunk_id ascending.
    """
    if k <= 0:
        raise ValueError(f"RRF k must be positive, got {k}")
    if dense_weight < 0.0 or sparse_weight < 0.0:
        raise ValueError("RRF weights must be non-negative")

    merged: dict[str, RetrievalHit] = {}
    scores: dict[str, float] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        cid = hit.chunk_id
        scores[cid] = scores.get(cid, 0.0) + (dense_weight / (k + rank))
        if cid not in merged:
            merged[cid] = hit.model_copy(
                update={
                    "dense_rank": hit.dense_rank if hit.dense_rank is not None else rank,
                    "dense_score": hit.dense_score,
                }
            )
        else:
            existing = merged[cid]
            merged[cid] = existing.model_copy(
                update={
                    "dense_rank": (
                        existing.dense_rank
                        if existing.dense_rank is not None
                        else (hit.dense_rank if hit.dense_rank is not None else rank)
                    ),
                    "dense_score": (
                        existing.dense_score
                        if existing.dense_score is not None
                        else hit.dense_score
                    ),
                }
            )

    for rank, hit in enumerate(sparse_hits, start=1):
        cid = hit.chunk_id
        scores[cid] = scores.get(cid, 0.0) + (sparse_weight / (k + rank))
        if cid not in merged:
            merged[cid] = hit.model_copy(
                update={
                    "sparse_rank": hit.sparse_rank if hit.sparse_rank is not None else rank,
                    "sparse_score": hit.sparse_score,
                }
            )
        else:
            existing = merged[cid]
            merged[cid] = existing.model_copy(
                update={
                    "sparse_rank": (
                        existing.sparse_rank
                        if existing.sparse_rank is not None
                        else (hit.sparse_rank if hit.sparse_rank is not None else rank)
                    ),
                    "sparse_score": (
                        existing.sparse_score
                        if existing.sparse_score is not None
                        else hit.sparse_score
                    ),
                }
            )

    ordered_ids = sorted(merged.keys(), key=lambda cid: (-scores[cid], cid))
    return [merged[cid].model_copy(update={"rrf_score": scores[cid]}) for cid in ordered_ids]
