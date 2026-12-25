"""Shared Pydantic v2 schemas used across ingestion, retrieval, generation, eval, and API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

ChunkingStrategy = Literal["fixed", "recursive_header", "semantic"]
RetrievalMode = Literal["dense_only", "sparse_only", "hybrid", "hybrid_reranked"]
VerificationStatus = Literal["verified", "unsupported", "contradicted", "invalid_id"]

DEFAULT_LICENSE = "CC-BY-4.0 (docs) / MIT (code samples)"


class Provenance(BaseModel):
    """End-to-end source provenance preserved from corpus_manifest.json."""

    source_repo: str | None = None
    commit_sha: str | None = None
    source_url: str | None = None
    ms_date: str | None = None
    license: str | None = None


class NormalizedSection(BaseModel):
    """Normalized structural block within a document (optional page/pivot granularity)."""

    heading_path: str = ""
    pivot_scope: str | None = None
    page_number: int | None = None
    text: str


class NormalizedDoc(Provenance):
    """Normalized document output produced by loaders before chunking."""

    doc_id: str
    source_file: str
    mime_type: str
    file_sha256: str
    title: str
    description: str | None = None
    zone_pivot_groups: str | None = None
    text: str
    sections: list[NormalizedSection] = Field(default_factory=list)
    includes_stripped: int = 0
    frontmatter: dict[str, Any] = Field(default_factory=dict)
    raw_path: str | None = None
    processed_path: str | None = None


class Chunk(Provenance):
    """Single indexed chunk ready for embedding and upsert into Qdrant."""

    chunk_id: str
    doc_id: str
    source_file: str
    doc_title: str
    section_path: str
    pivot_scope: str | None = None
    page_number: int | None = None
    chunk_index: int
    chunking_strategy: ChunkingStrategy
    content_hash: str
    char_count: int
    text: str
    display_text: str


class RetrievalHit(Provenance):
    """Candidate chunk returned by dense, sparse, hybrid, or reranked retrieval."""

    chunk_id: str
    doc_id: str
    source_file: str
    doc_title: str
    section_path: str
    pivot_scope: str | None = None
    page_number: int | None = None
    chunk_index: int
    chunking_strategy: ChunkingStrategy
    text: str
    display_text: str
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_logit: float | None = None
    rerank_prob: float | None = None


class Citation(Provenance):
    """Numbered citation returned to API clients and rendered in the dashboard."""

    id: int = Field(..., ge=1)
    chunk_id: str
    doc_id: str
    source_file: str
    doc_title: str
    section_path: str
    pivot_scope: str | None = None
    page_number: int | None = None
    text: str
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rrf_score: float | None = None
    rerank_logit: float | None = None
    rerank_prob: float | None = None


class NLIProbabilities(BaseModel):
    """Softmax probabilities aligned with label order [contradiction, entailment, neutral]."""

    contradiction: float = Field(..., ge=0.0, le=1.0)
    entailment: float = Field(..., ge=0.0, le=1.0)
    neutral: float = Field(..., ge=0.0, le=1.0)


class ClaimVerification(BaseModel):
    """Local NLI verification result for a single generated claim sentence."""

    claim_text: str
    cited_ids: list[int] = Field(default_factory=list)
    invalid_ids: list[int] = Field(default_factory=list)
    status: VerificationStatus
    nli_probs: NLIProbabilities | None = None
    per_citation_status: dict[int, VerificationStatus] = Field(default_factory=dict)


class ConfidenceBreakdown(BaseModel):
    """Deterministic confidence calculation (never LLM self-reported)."""

    retrieval: float = Field(..., ge=0.0, le=1.0)
    citation_coverage: float = Field(..., ge=0.0, le=1.0)
    contradiction_penalty: float = Field(..., ge=0.0, le=1.0)
    composite: float = Field(..., ge=0.0, le=1.0)


class LatencyBreakdown(BaseModel):
    """Per-stage latency measurements in milliseconds."""

    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    verify_ms: float = 0.0
    total_ms: float = 0.0


class SuggestedDoc(BaseModel):
    """Top candidate file returned when pre-LLM abstention triggers."""

    source_file: str
    section_path: str
    source_url: str | None = None
    rerank_prob: float | None = None


class AskRequest(BaseModel):
    """Request payload for POST /v1/ask."""

    question: str = Field(..., min_length=1)
    mode: RetrievalMode = "hybrid_reranked"
    chunking_strategy: ChunkingStrategy = "recursive_header"
    top_k: int = Field(default=5, ge=1, le=20)
    dense_weight: float = Field(default=0.6, ge=0.0)
    sparse_weight: float = Field(default=0.4, ge=0.0)


class AskResponse(BaseModel):
    """Response payload for POST /v1/ask."""

    answer: str
    abstained: bool = False
    abstention_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    claim_verifications: list[ClaimVerification] = Field(default_factory=list)
    confidence: ConfidenceBreakdown
    latency_ms: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    suggested_docs: list[SuggestedDoc] = Field(default_factory=list)
    mode: RetrievalMode = "hybrid_reranked"
    chunking_strategy: ChunkingStrategy = "recursive_header"
    model_used: str | None = None


class DocumentRecord(Provenance):
    """Document manifest row stored in SQLite and returned by /v1/documents."""

    doc_id: str
    source_file: str
    mime_type: str
    file_sha256: str
    raw_path: str | None = None
    processed_path: str | None = None
    chunking_strategy: ChunkingStrategy
    chunk_count: int = 0
    duplicates_skipped: int = 0
    includes_stripped: int = 0
    ingested_at: datetime | str | None = None


class IngestResponse(BaseModel):
    """Response payload for POST /v1/ingest."""

    document: DocumentRecord
    message: str = "ingested"


class CorpusAttribution(BaseModel):
    """Attribution metadata surfaced on /v1/health and the dashboard footer."""

    repo: str | None = None
    commit_sha: str | None = None
    commit_sha_short: str | None = None
    license_docs: str | None = None
    license_code: str | None = None
    non_endorsement_notice: str = (
        "Independent portfolio project. Not affiliated with, sponsored by, "
        "or endorsed by Microsoft Corporation."
    )


class HealthResponse(BaseModel):
    """Response payload for GET /v1/health."""

    status: Literal["ok", "degraded"]
    qdrant_ok: bool
    sqlite_ok: bool
    loaded_models: dict[str, str] = Field(default_factory=dict)
    active_gemini_models: dict[str, str] = Field(default_factory=dict)
    collection_name: str
    collection_point_count: int = 0
    corpus_attribution: CorpusAttribution = Field(default_factory=CorpusAttribution)
