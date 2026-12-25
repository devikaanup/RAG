"""FastAPI application with lifespan local-model pre-loading and CORS."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router as v1_router
from src.clients.gemini_client import GeminiClient
from src.config import Settings, get_settings
from src.db.qdrant_store import QdrantStore
from src.db.sqlite_store import SQLiteStore
from src.generation.pipeline import RAGPipeline
from src.generation.synthesizer import GeminiSynthesizer
from src.generation.verifier import NLIVerifier
from src.retrieval.engine import RetrievalEngine
from src.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def _init_services(app: FastAPI, settings: Settings) -> None:
    sqlite_store = SQLiteStore(settings.sqlite_path)
    qdrant_store = QdrantStore(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        embedding_dim=settings.embedding_dim,
    )
    gemini_client = GeminiClient(
        api_key=settings.gemini_api_key,
        sqlite_store=sqlite_store,
        embedding_model=settings.embedding_model,
        embedding_dim=settings.embedding_dim,
        embed_batch_size=settings.embed_batch_size,
        llm_min_interval_sec=settings.llm_min_interval_sec,
    )
    reranker = CrossEncoderReranker(
        model_name=settings.reranker_model,
        logit_shift=settings.effective_reranker_logit_shift,
    )
    verifier = NLIVerifier(model_name=settings.nli_model)
    retrieval_engine = RetrievalEngine(
        qdrant_store=qdrant_store,
        gemini_client=gemini_client,
        reranker=reranker,
        dense_top_k=settings.dense_top_k,
        sparse_top_k=settings.sparse_top_k,
        rrf_k=settings.rrf_k,
        rrf_weight_dense=settings.rrf_weight_dense,
        rrf_weight_sparse=settings.rrf_weight_sparse,
        rerank_top_n=settings.rerank_top_n,
    )
    synthesizer = GeminiSynthesizer(
        api_key=settings.gemini_api_key,
        primary_model=settings.llm_model,
        thinking_level=settings.llm_thinking_level,
        min_interval_sec=settings.llm_min_interval_sec,
    )
    rag_pipeline = RAGPipeline(
        retrieval_engine=retrieval_engine,
        synthesizer=synthesizer,
        verifier=verifier,
        abstention_threshold=settings.abstention_threshold,
    )

    app.state.settings = settings
    app.state.sqlite_store = sqlite_store
    app.state.qdrant_store = qdrant_store
    app.state.gemini_client = gemini_client
    app.state.reranker = reranker
    app.state.verifier = verifier
    app.state.retrieval_engine = retrieval_engine
    app.state.synthesizer = synthesizer
    app.state.rag_pipeline = rag_pipeline


def create_app(
    *,
    settings: Settings | None = None,
    preload_models: bool = True,
    overrides: dict[str, Any] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application (injectable for unit tests)."""
    active_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_sqlite = False
        if not overrides:
            _init_services(app, active_settings)
            owns_sqlite = True
        else:
            app.state.settings = active_settings
            for key, val in overrides.items():
                setattr(app.state, key, val)

        if preload_models:
            for name in ("reranker", "verifier"):
                model_obj = getattr(app.state, name, None)
                if model_obj is not None and not getattr(model_obj, "is_loaded", True):
                    try:
                        logger.info("Pre-loading local model: %s", name)
                        model_obj.load()
                    except Exception as exc:
                        logger.warning("Failed to pre-load %s model: %s", name, exc)

        yield

        if owns_sqlite and hasattr(app.state, "sqlite_store"):
            app.state.sqlite_store.close()

    app = FastAPI(
        title="Azure Functions Hybrid-Search RAG API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=DEFAULT_CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(v1_router)
    return app


app = create_app()
