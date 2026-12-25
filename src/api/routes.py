"""FastAPI routes: /v1/health, /v1/documents, /v1/ingest, /v1/ask, /v1/eval/latest."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile, status

from src.ingestion.loaders import SUPPORTED_EXTENSIONS, guess_mime_type
from src.ingestion.pipeline import ingest_file
from src.models import (
    AskRequest,
    AskResponse,
    ChunkingStrategy,
    CorpusAttribution,
    DocumentRecord,
    HealthResponse,
    IngestResponse,
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

SUPPORTED_MIME_TYPES: frozenset[str] = frozenset(
    {
        "text/markdown",
        "text/x-markdown",
        "text/plain",
        "text/html",
        "application/pdf",
        "application/octet-stream",  # browsers often send this for .md
    }
)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

router = APIRouter(prefix="/v1", tags=["rag"])


def _load_corpus_attribution(manifest_path: Path) -> CorpusAttribution:
    if not manifest_path.exists():
        return CorpusAttribution()
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return CorpusAttribution()
    sha = data.get("commit_sha")
    return CorpusAttribution(
        repo=data.get("repo"),
        commit_sha=sha,
        commit_sha_short=sha[:12] if isinstance(sha, str) and len(sha) >= 12 else sha,
        license_docs=data.get("license_docs"),
        license_code=data.get("license_code"),
    )


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or "upload.txt"


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    state = request.app.state
    settings = state.settings
    qdrant_ok = bool(state.qdrant_store.ping())
    sqlite_ok = bool(state.sqlite_store.ping())
    point_count = state.qdrant_store.count_points() if qdrant_ok else 0

    loaded_models: dict[str, str] = {}
    if getattr(state.reranker, "is_loaded", False):
        loaded_models["reranker"] = settings.reranker_model
    if getattr(state.verifier, "is_loaded", False):
        loaded_models["nli_verifier"] = settings.nli_model

    return HealthResponse(
        status="ok" if (qdrant_ok and sqlite_ok) else "degraded",
        qdrant_ok=qdrant_ok,
        sqlite_ok=sqlite_ok,
        loaded_models=loaded_models,
        active_gemini_models={
            "llm": settings.llm_model,
            "eval_judge": settings.eval_judge_model,
            "embedding": settings.embedding_model,
        },
        collection_name=settings.qdrant_collection,
        collection_point_count=point_count,
        corpus_attribution=_load_corpus_attribution(settings.corpus_manifest_path),
    )


@router.get("/documents", response_model=list[DocumentRecord])
def list_documents(
    request: Request,
    chunking_strategy: ChunkingStrategy | None = Query(default=None),  # noqa: B008
) -> list[DocumentRecord]:
    return request.app.state.sqlite_store.list_documents(chunking_strategy=chunking_strategy)


@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_upload(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    chunking_strategy: ChunkingStrategy = Query(default="recursive_header"),  # noqa: B008
) -> IngestResponse:
    state = request.app.state
    settings = state.settings

    orig_name = file.filename or ""
    ext = Path(orig_name).suffix.lower()
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type {ext or content_type!r}. "
                f"Allowed extensions: {sorted(SUPPORTED_EXTENSIONS)}"
            ),
        )
    if content_type and content_type not in SUPPORTED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported MIME type {content_type!r}.",
        )

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload cap.",
        )

    uploads_dir = Path(settings.uploads_dir)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _sanitize_filename(orig_name)
    if not safe_name.lower().endswith(ext):
        safe_name = f"{safe_name}{ext}"
    dest = uploads_dir / safe_name
    dest.write_bytes(raw_bytes)

    _ = guess_mime_type(dest)
    record = ingest_file(
        file_path=dest,
        sqlite_store=state.sqlite_store,
        qdrant_store=state.qdrant_store,
        gemini_client=state.gemini_client,
        chunking_strategy=chunking_strategy,
        source_file=f"uploads/{safe_name}",
        processed_dir=settings.processed_dir,
        dedup_cosine_threshold=settings.dedup_cosine_threshold,
    )
    return IngestResponse(document=record, message="ingested")


@router.delete("/documents/{doc_id}")
def delete_document(request: Request, doc_id: str) -> dict[str, Any]:
    state = request.app.state
    existing = state.sqlite_store.get_document(doc_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {doc_id!r} not found.",
        )
    deleted = state.qdrant_store.delete_document(doc_id, state.sqlite_store)
    return {"doc_id": doc_id, "deleted": bool(deleted)}


@router.post("/ask", response_model=AskResponse)
def ask(request: Request, payload: AskRequest) -> AskResponse:
    state = request.app.state
    return state.rag_pipeline.ask(
        payload.question,
        mode=payload.mode,
        chunking_strategy=payload.chunking_strategy,
        top_k=payload.top_k,
        dense_weight=payload.dense_weight,
        sparse_weight=payload.sparse_weight,
    )


@router.get("/eval/latest")
def get_latest_eval(request: Request) -> dict[str, Any]:
    report_path = Path(request.app.state.settings.eval_report_json_path)
    if not report_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No evaluation report found. Run `python -m src.eval.run_eval` first.",
        )
    return json.loads(report_path.read_text(encoding="utf-8"))
