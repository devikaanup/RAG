"""Application settings loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration matching .env.example and SPEC.md Section 4."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Gemini / LLM
    gemini_api_key: str = Field(default="", description="Google AI Studio free-tier API key.")
    llm_model: str = "gemini-4-hydrogen"
    llm_thinking_level: Literal["low", "medium", "high"] = "low"
    eval_judge_model: str = "gemini-3.5-flash-lite"

    # Embeddings
    embedding_provider: Literal["gemini", "local"] = "gemini"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = Field(default=768, gt=0, le=3072)

    # Storage
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "internal_docs_v1"
    sqlite_path: Path = Path("./data/state.db")

    # Local ML models
    reranker_model: str = "cross-encoder/ettin-reranker-32m-v1"
    reranker_logit_shift: float | None = Field(
        default=None,
        description=(
            "Optional logit shift subtracted before sigmoid(z - shift). "
            "Defaults to 7.58 for ettin-reranker-32m-v1 and 0.0 otherwise."
        ),
    )
    nli_model: str = "cross-encoder/nli-deberta-v3-small"

    # Retrieval & scoring parameters
    dense_top_k: int = Field(default=20, ge=1)
    sparse_top_k: int = Field(default=20, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    rrf_weight_dense: float = Field(default=0.6, ge=0.0)
    rrf_weight_sparse: float = Field(default=0.4, ge=0.0)
    rerank_top_n: int = Field(default=5, ge=1)
    abstention_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    dedup_cosine_threshold: float = Field(default=0.95, ge=0.0, le=1.0)

    # Rate limiting / batching
    llm_min_interval_sec: float = Field(default=6.0, ge=0.0)
    embed_batch_size: int = Field(default=20, ge=1)

    # API CORS
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        description="Comma-separated list of allowed CORS origins.",
    )

    # Optional GitHub token for scripts/fetch_corpus.py
    github_token: str | None = None

    # Standard repository data paths
    corpus_manifest_path: Path = Path("./data/corpus_manifest.json")
    notice_path: Path = Path("./data/NOTICE.md")
    raw_corpus_dir: Path = Path("./data/raw/azure-functions")
    uploads_dir: Path = Path("./data/raw/uploads")
    processed_dir: Path = Path("./data/processed")
    licenses_dir: Path = Path("./data/licenses")
    eval_report_json_path: Path = Path("./data/eval/reports/latest_report.json")
    eval_report_md_path: Path = Path("./data/eval/reports/latest_report.md")

    @field_validator("llm_thinking_level", mode="before")
    @classmethod
    def _validate_thinking_level(cls, value: str) -> str:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized == "minimal":
                raise ValueError("LLM_THINKING_LEVEL='minimal' is rejected by gemini-4-hydrogen.")
            return normalized
        return value

    @field_validator("embedding_provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: str) -> str:
        return value.strip().lower() if isinstance(value, str) else value


    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS_ORIGINS into a cleaned list."""
        origins = [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["http://localhost:5173", "http://127.0.0.1:5173"]

    @property
    def effective_reranker_logit_shift(self) -> float:
        """Resolve per-model sigmoid centering shift (measured on golden_qa sample)."""
        if self.reranker_logit_shift is not None:
            return self.reranker_logit_shift
        if "ettin-reranker" in self.reranker_model.lower():
            return 7.58
        return 0.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
