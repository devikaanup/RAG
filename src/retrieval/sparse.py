"""Sparse BM25 retrieval via Qdrant named 'bm25' vector (Qdrant/bm25 with Modifier.IDF)."""

from __future__ import annotations

from src.db.qdrant_store import QdrantStore
from src.models import ChunkingStrategy, RetrievalHit
from src.retrieval.dense import scored_point_to_hit


def sparse_search(
    query: str,
    qdrant_store: QdrantStore,
    *,
    chunking_strategy: ChunkingStrategy = "recursive_header",
    top_k: int = 20,
) -> list[RetrievalHit]:
    """Run sparse BM25 top-K search using Qdrant/bm25."""
    if not query.strip():
        return []
    points = qdrant_store.search_sparse(
        query_text=query,
        chunking_strategy=chunking_strategy,
        limit=top_k,
    )
    return [
        scored_point_to_hit(
            pt,
            chunking_strategy=chunking_strategy,
            sparse_rank=rank,
            sparse_score=float(pt.score),
        )
        for rank, pt in enumerate(points, start=1)
    ]
