"""End-to-end ingestion orchestration: normalize -> sidecar -> chunk -> embed -> dedup -> upsert."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.clients.gemini_client import GeminiClient
from src.db.qdrant_store import QdrantStore
from src.db.sqlite_store import SQLiteStore
from src.ingestion.chunkers import chunk_document
from src.ingestion.dedup import deduplicate_chunks
from src.ingestion.loaders import load_document
from src.models import ChunkingStrategy, DocumentRecord, NormalizedDoc

logger = logging.getLogger(__name__)


def write_processed_sidecar(doc: NormalizedDoc, processed_dir: str | Path) -> Path:
    """Persist normalized document JSON sidecar under data/processed/."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{doc.doc_id}.json"
    out_path.write_text(doc.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return out_path


def ingest_file(
    file_path: str | Path,
    *,
    sqlite_store: SQLiteStore,
    qdrant_store: QdrantStore,
    gemini_client: GeminiClient,
    chunking_strategy: ChunkingStrategy = "recursive_header",
    source_file: str | None = None,
    manifest_entry: dict[str, Any] | None = None,
    processed_dir: str | Path = "./data/processed",
    dedup_cosine_threshold: float = 0.95,
    upsert_batch_size: int = 64,
) -> DocumentRecord:
    """Ingest a single file into Qdrant (dense + BM25) and SQLite manifest."""
    qdrant_store.ensure_collection()

    doc = load_document(
        path=file_path,
        source_file=source_file,
        manifest_entry=manifest_entry,
    )
    sidecar_path = write_processed_sidecar(doc, processed_dir)
    doc.processed_path = sidecar_path.as_posix()

    # If file content changed for this doc_id + strategy, clear stale points first
    existing = sqlite_store.get_document(doc.doc_id)
    if (
        existing is not None
        and existing.chunking_strategy == chunking_strategy
        and existing.file_sha256 != doc.file_sha256
    ):
        logger.info(
            "File content changed for doc_id=%s (%s); clearing old %s points.",
            doc.doc_id,
            doc.source_file,
            chunking_strategy,
        )
        qdrant_store.delete_document_points(doc.doc_id, chunking_strategy=chunking_strategy)

    # Chunk document (semantic strategy uses cached Gemini embeddings)
    chunks = chunk_document(
        doc,
        strategy=chunking_strategy,
        embed_fn=(
            lambda texts: gemini_client.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
            if chunking_strategy == "semantic"
            else None
        ),
    )

    if not chunks:
        record = DocumentRecord(
            doc_id=doc.doc_id,
            source_file=doc.source_file,
            mime_type=doc.mime_type,
            file_sha256=doc.file_sha256,
            raw_path=doc.raw_path,
            processed_path=doc.processed_path,
            chunking_strategy=chunking_strategy,
            chunk_count=0,
            duplicates_skipped=0,
            includes_stripped=doc.includes_stripped,
            source_repo=doc.source_repo,
            commit_sha=doc.commit_sha,
            source_url=doc.source_url,
            ms_date=doc.ms_date,
            license=doc.license,
        )
        sqlite_store.upsert_document(record)
        return record

    # Embed chunk display_text (includes breadcrumb + pivot scope) via SQLite-cached Gemini client
    display_texts = [c.display_text for c in chunks]
    dense_vectors = gemini_client.embed_texts(
        display_texts,
        task_type="RETRIEVAL_DOCUMENT",
    )

    # Deduplicate against other docs in the same chunking_strategy namespace
    dedup_result = deduplicate_chunks(
        chunks=chunks,
        dense_vectors=dense_vectors,
        qdrant_store=qdrant_store,
        chunking_strategy=chunking_strategy,
        cosine_threshold=dedup_cosine_threshold,
        exclude_doc_id=doc.doc_id,
    )

    if dedup_result.kept_chunks:
        qdrant_store.upsert_chunks(
            chunks=dedup_result.kept_chunks,
            dense_vectors=dedup_result.kept_vectors,
            batch_size=upsert_batch_size,
        )

    record = DocumentRecord(
        doc_id=doc.doc_id,
        source_file=doc.source_file,
        mime_type=doc.mime_type,
        file_sha256=doc.file_sha256,
        raw_path=doc.raw_path,
        processed_path=doc.processed_path,
        chunking_strategy=chunking_strategy,
        chunk_count=len(dedup_result.kept_chunks),
        duplicates_skipped=dedup_result.duplicates_skipped,
        includes_stripped=doc.includes_stripped,
        source_repo=doc.source_repo,
        commit_sha=doc.commit_sha,
        source_url=doc.source_url,
        ms_date=doc.ms_date,
        license=doc.license,
    )
    sqlite_store.upsert_document(record)
    return record


def load_sidecar(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
