"""Unified retrieval engine: dense_only | sparse_only | hybrid | hybrid_reranked."""

from __future__ import annotations

import time
from dataclasses import dataclass

from src.clients.gemini_client import GeminiClient
from src.db.qdrant_store import QdrantStore
from src.models import ChunkingStrategy, RetrievalHit, RetrievalMode
from src.retrieval.dense import dense_search
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.sparse import sparse_search


@dataclass
class RetrievalResult:
    """Output of a retrieval pass with stage timing metadata."""

    hits: list[RetrievalHit]
    retrieve_ms: float
    rerank_ms: float
    dense_count: int
    sparse_count: int
    mode: RetrievalMode
    chunking_strategy: ChunkingStrategy


class RetrievalEngine:
    """Orchestrates dense, sparse, RRF fusion, and local CrossEncoder reranking."""

    def __init__(
        self,
        qdrant_store: QdrantStore,
        gemini_client: GeminiClient,
        reranker: CrossEncoderReranker | None = None,
        *,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        rrf_k: int = 60,
        rrf_weight_dense: float = 0.6,
        rrf_weight_sparse: float = 0.4,
        rerank_top_n: int = 5,
    ) -> None:
        self.qdrant_store = qdrant_store
        self.gemini_client = gemini_client
        self.reranker = reranker
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.rrf_k = rrf_k
        self.rrf_weight_dense = rrf_weight_dense
        self.rrf_weight_sparse = rrf_weight_sparse
        self.rerank_top_n = rerank_top_n

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_reranked",
        chunking_strategy: ChunkingStrategy = "recursive_header",
        top_k: int | None = None,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        rrf_k: int | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
        rerank_candidates: int = 20,
    ) -> RetrievalResult:
        """Execute retrieval in the requested mode preserving all per-stage scores/ranks."""
        final_k = top_k if top_k is not None else self.rerank_top_n
        d_k = dense_top_k if dense_top_k is not None else self.dense_top_k
        s_k = sparse_top_k if sparse_top_k is not None else self.sparse_top_k
        k_val = rrf_k if rrf_k is not None else self.rrf_k
        w_d = dense_weight if dense_weight is not None else self.rrf_weight_dense
        w_s = sparse_weight if sparse_weight is not None else self.rrf_weight_sparse

        t0 = time.perf_counter()
        dense_hits: list[RetrievalHit] = []
        sparse_hits: list[RetrievalHit] = []

        if mode in ("dense_only", "hybrid", "hybrid_reranked"):
            dense_hits = dense_search(
                query,
                self.qdrant_store,
                self.gemini_client,
                chunking_strategy=chunking_strategy,
                top_k=max(d_k, final_k) if mode == "dense_only" else d_k,
            )

        if mode in ("sparse_only", "hybrid", "hybrid_reranked"):
            sparse_hits = sparse_search(
                query,
                self.qdrant_store,
                chunking_strategy=chunking_strategy,
                top_k=max(s_k, final_k) if mode == "sparse_only" else s_k,
            )

        if mode == "dense_only":
            retrieve_ms = (time.perf_counter() - t0) * 1000.0
            return RetrievalResult(
                hits=dense_hits[:final_k],
                retrieve_ms=round(retrieve_ms, 2),
                rerank_ms=0.0,
                dense_count=len(dense_hits),
                sparse_count=0,
                mode=mode,
                chunking_strategy=chunking_strategy,
            )

        if mode == "sparse_only":
            retrieve_ms = (time.perf_counter() - t0) * 1000.0
            return RetrievalResult(
                hits=sparse_hits[:final_k],
                retrieve_ms=round(retrieve_ms, 2),
                rerank_ms=0.0,
                dense_count=0,
                sparse_count=len(sparse_hits),
                mode=mode,
                chunking_strategy=chunking_strategy,
            )

        fused = reciprocal_rank_fusion(
            dense_hits,
            sparse_hits,
            k=k_val,
            dense_weight=w_d,
            sparse_weight=w_s,
        )
        retrieve_ms = (time.perf_counter() - t0) * 1000.0

        if mode == "hybrid":
            return RetrievalResult(
                hits=fused[:final_k],
                retrieve_ms=round(retrieve_ms, 2),
                rerank_ms=0.0,
                dense_count=len(dense_hits),
                sparse_count=len(sparse_hits),
                mode=mode,
                chunking_strategy=chunking_strategy,
            )

        if mode == "hybrid_reranked":
            if self.reranker is None:
                raise ValueError("hybrid_reranked mode requires a configured CrossEncoderReranker.")
            # Pre-load local CrossEncoder outside rerank_ms so rerank_ms reflects inference latency
            if hasattr(self.reranker, "is_loaded") and not self.reranker.is_loaded:
                self.reranker.load()
            t1 = time.perf_counter()
            reranked = self.reranker.rerank(
                query,
                fused,
                top_n=final_k,
                max_candidates=rerank_candidates,
            )
            rerank_ms = (time.perf_counter() - t1) * 1000.0
            return RetrievalResult(
                hits=reranked,
                retrieve_ms=round(retrieve_ms, 2),
                rerank_ms=round(rerank_ms, 2),
                dense_count=len(dense_hits),
                sparse_count=len(sparse_hits),
                mode=mode,
                chunking_strategy=chunking_strategy,
            )

        raise ValueError(f"Unsupported retrieval mode: {mode!r}")
