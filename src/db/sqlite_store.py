"""SQLite metadata manifest, embedding cache, and offline eval cache."""

from __future__ import annotations

import datetime as dt
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.models import DocumentRecord


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()


def _encode_vector(vec: Sequence[float]) -> bytes:
    """Serialize float vector as little-endian float32 BLOB."""
    return np.asarray(vec, dtype="<f4").tobytes()


def _decode_vector(blob: bytes) -> list[float]:
    """Deserialize little-endian float32 BLOB back to Python float list."""
    return np.frombuffer(blob, dtype="<f4").astype(float).tolist()


class SQLiteStore:
    """Single SQLite database holding document records, embedding cache, and eval cache."""

    def __init__(self, db_path: str | Path = "./data/state.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self.init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SQLiteStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    source_file TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    file_sha256 TEXT NOT NULL,
                    raw_path TEXT,
                    processed_path TEXT,
                    chunking_strategy TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    duplicates_skipped INTEGER NOT NULL DEFAULT 0,
                    includes_stripped INTEGER NOT NULL DEFAULT 0,
                    source_repo TEXT,
                    commit_sha TEXT,
                    source_url TEXT,
                    ms_date TEXT,
                    license TEXT,
                    ingested_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_documents_source_file
                    ON documents(source_file);
                CREATE INDEX IF NOT EXISTS idx_documents_strategy
                    ON documents(chunking_strategy);

                CREATE TABLE IF NOT EXISTS embedding_cache (
                    model TEXT NOT NULL,
                    output_dim INTEGER NOT NULL,
                    task_type TEXT NOT NULL,
                    text_sha256 TEXT NOT NULL,
                    vector_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (model, output_dim, task_type, text_sha256)
                );

                CREATE TABLE IF NOT EXISTS eval_cache (
                    judge_model TEXT NOT NULL,
                    prompt_sha256 TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (judge_model, prompt_sha256)
                );
                """
            )
            self._conn.commit()

    def ping(self) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1").fetchone()
            return bool(row and row[0] == 1)

    # ---- documents ----

    def upsert_document(self, record: DocumentRecord) -> None:
        ingested_at = (
            record.ingested_at.isoformat()
            if isinstance(record.ingested_at, dt.datetime)
            else (record.ingested_at or _utc_now_iso())
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_id, source_file, mime_type, file_sha256, raw_path, processed_path,
                    chunking_strategy, chunk_count, duplicates_skipped, includes_stripped,
                    source_repo, commit_sha, source_url, ms_date, license, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source_file=excluded.source_file,
                    mime_type=excluded.mime_type,
                    file_sha256=excluded.file_sha256,
                    raw_path=excluded.raw_path,
                    processed_path=excluded.processed_path,
                    chunking_strategy=excluded.chunking_strategy,
                    chunk_count=excluded.chunk_count,
                    duplicates_skipped=excluded.duplicates_skipped,
                    includes_stripped=excluded.includes_stripped,
                    source_repo=excluded.source_repo,
                    commit_sha=excluded.commit_sha,
                    source_url=excluded.source_url,
                    ms_date=excluded.ms_date,
                    license=excluded.license,
                    ingested_at=excluded.ingested_at
                """,
                (
                    record.doc_id,
                    record.source_file,
                    record.mime_type,
                    record.file_sha256,
                    record.raw_path,
                    record.processed_path,
                    record.chunking_strategy,
                    record.chunk_count,
                    record.duplicates_skipped,
                    record.includes_stripped,
                    record.source_repo,
                    record.commit_sha,
                    record.source_url,
                    record.ms_date,
                    record.license,
                    ingested_at,
                ),
            )
            self._conn.commit()

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def get_document_by_source(
        self,
        source_file: str,
        chunking_strategy: str | None = None,
    ) -> DocumentRecord | None:
        with self._lock:
            if chunking_strategy:
                row = self._conn.execute(
                    "SELECT * FROM documents WHERE source_file = ? AND chunking_strategy = ?",
                    (source_file, chunking_strategy),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM documents WHERE source_file = ?",
                    (source_file,),
                ).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self, chunking_strategy: str | None = None) -> list[DocumentRecord]:
        with self._lock:
            if chunking_strategy:
                rows = self._conn.execute(
                    "SELECT * FROM documents WHERE chunking_strategy = ? ORDER BY source_file",
                    (chunking_strategy,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM documents ORDER BY source_file"
                ).fetchall()
        return [self._row_to_document(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self._conn.commit()
            return cur.rowcount > 0

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            source_file=row["source_file"],
            mime_type=row["mime_type"],
            file_sha256=row["file_sha256"],
            raw_path=row["raw_path"],
            processed_path=row["processed_path"],
            chunking_strategy=row["chunking_strategy"],
            chunk_count=row["chunk_count"],
            duplicates_skipped=row["duplicates_skipped"],
            includes_stripped=row["includes_stripped"],
            source_repo=row["source_repo"],
            commit_sha=row["commit_sha"],
            source_url=row["source_url"],
            ms_date=row["ms_date"],
            license=row["license"],
            ingested_at=row["ingested_at"],
        )

    # ---- embedding_cache ----

    def get_cached_embedding(
        self,
        model: str,
        output_dim: int,
        task_type: str,
        text_sha256: str,
    ) -> list[float] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT vector_blob FROM embedding_cache
                WHERE model = ? AND output_dim = ? AND task_type = ? AND text_sha256 = ?
                """,
                (model, output_dim, task_type, text_sha256),
            ).fetchone()
        return _decode_vector(row["vector_blob"]) if row else None

    def get_cached_embeddings_batch(
        self,
        model: str,
        output_dim: int,
        task_type: str,
        text_sha256s: Sequence[str],
    ) -> dict[str, list[float]]:
        if not text_sha256s:
            return {}
        unique_hashes = list(dict.fromkeys(text_sha256s))
        results: dict[str, list[float]] = {}
        # Stay well below SQLite's default 999-parameter bind limit
        step = 500
        with self._lock:
            for start in range(0, len(unique_hashes), step):
                batch = unique_hashes[start : start + step]
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"""
                    SELECT text_sha256, vector_blob FROM embedding_cache
                    WHERE model = ? AND output_dim = ? AND task_type = ?
                      AND text_sha256 IN ({placeholders})
                    """,
                    (model, output_dim, task_type, *batch),
                ).fetchall()
                for row in rows:
                    results[row["text_sha256"]] = _decode_vector(row["vector_blob"])
        return results

    def put_cached_embeddings(
        self,
        model: str,
        output_dim: int,
        task_type: str,
        items: dict[str, Sequence[float]],
    ) -> None:
        if not items:
            return
        now = _utc_now_iso()
        rows = [
            (model, output_dim, task_type, text_sha, _encode_vector(vec), now)
            for text_sha, vec in items.items()
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO embedding_cache
                    (model, output_dim, task_type, text_sha256, vector_blob, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(model, output_dim, task_type, text_sha256) DO UPDATE SET
                    vector_blob=excluded.vector_blob,
                    created_at=excluded.created_at
                """,
                rows,
            )
            self._conn.commit()

    def count_cached_embeddings(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()
            return int(row[0]) if row else 0

    # ---- eval_cache ----

    def get_eval_cache(self, judge_model: str, prompt_sha256: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT response_json FROM eval_cache
                WHERE judge_model = ? AND prompt_sha256 = ?
                """,
                (judge_model, prompt_sha256),
            ).fetchone()
        return str(row["response_json"]) if row else None

    def put_eval_cache(self, judge_model: str, prompt_sha256: str, response_json: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO eval_cache (judge_model, prompt_sha256, response_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(judge_model, prompt_sha256) DO UPDATE SET
                    response_json=excluded.response_json,
                    created_at=excluded.created_at
                """,
                (judge_model, prompt_sha256, response_json, _utc_now_iso()),
            )
            self._conn.commit()
