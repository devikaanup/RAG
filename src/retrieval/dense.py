"""Dense semantic retrieval via Qdrant named 'dense' cosine index."""

from __future__ import annotations

from typing import Any

from src.clients.gemini_client import GeminiClient
from src.db.qdrant_store import QdrantStore
from src.models import ChunkingStrategy, RetrievalHit


def scored_point_to_hit(
    point: Any,
    *,
    chunking_strategy: ChunkingStrategy,
    dense_rank: int | None = None,
    dense_score: float | None = None,
    sparse_rank: int | None = None,
    sparse_score: float | None = None,
) -> RetrievalHit:
    """Convert a Qdrant ScoredPoint into a RetrievalHit preserving all provenance fields."""
    payload = point.payload or {}
    return RetrievalHit(
        chunk_id=str(point.id),
        doc_id=str(payload.get("doc_id", "")),
        source_file=str(payload.get("source_file", "")),
        doc_title=str(payload.get("doc_title", "")),
        section_path=str(payload.get("section_path", "")),
        pivot_scope=payload.get("pivot_scope"),
        page_number=payload.get("page_number"),
        chunk_index=int(payload.get("chunk_index", 0)),
        chunking_strategy=payload.get("chunking_strategy") or chunking_strategy,
        text=str(payload.get("text", "")),
        display_text=str(payload.get("display_text", "")),
        source_repo=payload.get("source_repo"),
        commit_sha=payload.get("commit_sha"),
        source_url=payload.get("source_url"),
        ms_date=payload.get("ms_date"),
        license=payload.get("license"),
        dense_rank=dense_rank,
        dense_score=dense_score,
        sparse_rank=sparse_rank,
        sparse_score=sparse_score,
    )


def dense_search(
    query: str,
    qdrant_store: QdrantStore,
    gemini_client: GeminiClient,
    *,
    chunking_strategy: ChunkingStrategy = "recursive_header",
    top_k: int = 20,
) -> list[RetrievalHit]:
    """Run dense top-K search using an L2-normalized RETRIEVAL_QUERY embedding."""
    if not query.strip():
        return []
    query_vec = gemini_client.embed_query(query)
    points = qdrant_store.search_dense(
        query_vector=query_vec,
        chunking_strategy=chunking_strategy,
        limit=top_k,
    )
    return [
        scored_point_to_hit(
            pt,
            chunking_strategy=chunking_strategy,
            dense_rank=rank,
            dense_score=float(pt.score),
        )
        for rank, pt in enumerate(points, start=1)
    ]
