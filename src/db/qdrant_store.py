"""Qdrant vector + BM25 sparse store (single collection source of truth)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient, models

from src.db.sqlite_store import SQLiteStore
from src.models import Chunk

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
BM25_MODEL_NAME = "Qdrant/bm25"

POINT_NAMESPACE = uuid.UUID("7f3d4b8c-9e2a-4c1b-8d5e-6a7b8c9d0e1f")

INDEXED_KEYWORD_FIELDS: tuple[str, ...] = (
    "doc_id",
    "chunking_strategy",
    "source_file",
    "pivot_scope",
)


def make_point_id(
    doc_id: str,
    chunking_strategy: str,
    chunk_index: int,
    content_hash: str,
) -> str:
    """Derive deterministic UUIDv5 point ID matching SPEC.md Section 6.1."""
    key = f"{doc_id}:{chunking_strategy}:{chunk_index}:{content_hash}"
    return str(uuid.uuid5(POINT_NAMESPACE, key))


class QdrantStore:
    """Manages a single Qdrant collection storing both dense and BM25 sparse vectors."""

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "internal_docs_v1",
        embedding_dim: int = 768,
        client: QdrantClient | None = None,
    ) -> None:
        self.url = url
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.client = client or QdrantClient(url=url)

    def ping(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    def ensure_collection(self) -> None:
        """Create collection with dense + BM25 sparse vectors and keyword payload indexes."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self.embedding_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )

        info = self.client.get_collection(self.collection_name)
        existing_indexes = set((info.payload_schema or {}).keys())
        for field_name in INDEXED_KEYWORD_FIELDS:
            if field_name not in existing_indexes:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        dense_vectors: Sequence[Sequence[float]],
        batch_size: int = 64,
    ) -> list[str]:
        """Upsert chunks with both L2-normalized dense and Qdrant/bm25 sparse vectors."""
        if len(chunks) != len(dense_vectors):
            raise ValueError(
                f"chunks length ({len(chunks)}) != dense_vectors length ({len(dense_vectors)})"
            )
        if not chunks:
            return []

        point_ids: list[str] = []
        points: list[models.PointStruct] = []
        for chunk, vec in zip(chunks, dense_vectors, strict=True):
            if len(vec) != self.embedding_dim:
                raise ValueError(
                    f"Expected dense vector dim {self.embedding_dim}, got {len(vec)}"
                )
            pid = make_point_id(
                doc_id=chunk.doc_id,
                chunking_strategy=chunk.chunking_strategy,
                chunk_index=chunk.chunk_index,
                content_hash=chunk.content_hash,
            )
            point_ids.append(pid)
            payload: dict[str, Any] = {
                "doc_id": chunk.doc_id,
                "source_file": chunk.source_file,
                "doc_title": chunk.doc_title,
                "section_path": chunk.section_path,
                "pivot_scope": chunk.pivot_scope,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "chunking_strategy": chunk.chunking_strategy,
                "content_hash": chunk.content_hash,
                "char_count": chunk.char_count,
                "text": chunk.text,
                "display_text": chunk.display_text,
                "source_repo": chunk.source_repo,
                "commit_sha": chunk.commit_sha,
                "source_url": chunk.source_url,
                "ms_date": chunk.ms_date,
                "license": chunk.license,
            }
            points.append(
                models.PointStruct(
                    id=pid,
                    vector={
                        DENSE_VECTOR_NAME: list(vec),
                        SPARSE_VECTOR_NAME: models.Document(
                            text=chunk.display_text,
                            model=BM25_MODEL_NAME,
                        ),
                    },
                    payload=payload,
                )
            )

        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
                wait=True,
            )
        return point_ids

    def search_dense(
        self,
        query_vector: Sequence[float],
        chunking_strategy: str | None = None,
        limit: int = 20,
        exclude_doc_id: str | None = None,
    ) -> list[models.ScoredPoint]:
        """Run dense cosine similarity search filtered by chunking_strategy."""
        must_conds: list[models.Condition] = []
        must_not_conds: list[models.Condition] = []
        if chunking_strategy:
            must_conds.append(
                models.FieldCondition(
                    key="chunking_strategy",
                    match=models.MatchValue(value=chunking_strategy),
                )
            )
        if exclude_doc_id:
            must_not_conds.append(
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=exclude_doc_id),
                )
            )
        q_filter = (
            models.Filter(must=must_conds or None, must_not=must_not_conds or None)
            if (must_conds or must_not_conds)
            else None
        )
        res = self.client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            using=DENSE_VECTOR_NAME,
            query_filter=q_filter,
            limit=limit,
            with_payload=True,
        )
        return list(res.points)

    def search_sparse(
        self,
        query_text: str,
        chunking_strategy: str | None = None,
        limit: int = 20,
    ) -> list[models.ScoredPoint]:
        """Run sparse BM25 search via Qdrant/bm25 filtered by chunking_strategy."""
        q_filter = (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="chunking_strategy",
                        match=models.MatchValue(value=chunking_strategy),
                    )
                ]
            )
            if chunking_strategy
            else None
        )
        res = self.client.query_points(
            collection_name=self.collection_name,
            query=models.Document(text=query_text, model=BM25_MODEL_NAME),
            using=SPARSE_VECTOR_NAME,
            query_filter=q_filter,
            limit=limit,
            with_payload=True,
        )
        return list(res.points)

    def find_existing_hashes(
        self,
        chunking_strategy: str,
        exclude_doc_id: str | None = None,
    ) -> dict[str, str]:
        """Return {content_hash: point_id} for points in the given strategy namespace."""
        must_conds: list[models.Condition] = [
            models.FieldCondition(
                key="chunking_strategy",
                match=models.MatchValue(value=chunking_strategy),
            )
        ]
        must_not_conds: list[models.Condition] = []
        if exclude_doc_id:
            must_not_conds.append(
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=exclude_doc_id),
                )
            )
        scroll_filter = models.Filter(
            must=must_conds,
            must_not=must_not_conds or None,
        )
        hashes: dict[str, str] = {}
        offset: Any = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=256,
                offset=offset,
                with_payload=["content_hash"],
                with_vectors=False,
            )
            for pt in points:
                content_hash = (pt.payload or {}).get("content_hash")
                if isinstance(content_hash, str):
                    hashes[content_hash] = str(pt.id)
            if next_offset is None:
                break
            offset = next_offset
        return hashes

    def delete_document_points(
        self,
        doc_id: str,
        chunking_strategy: str | None = None,
    ) -> None:
        """Delete points matching doc_id (and optionally chunking_strategy)."""
        must_conds: list[models.Condition] = [
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
        ]
        if chunking_strategy:
            must_conds.append(
                models.FieldCondition(
                    key="chunking_strategy",
                    match=models.MatchValue(value=chunking_strategy),
                )
            )
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=must_conds)
            ),
            wait=True,
        )

    def delete_document(self, doc_id: str, sqlite_store: SQLiteStore) -> bool:
        """Atomically delete points for doc_id from Qdrant and its row from SQLite.

        Deletes from Qdrant first so that if the vector store raises an error,
        the SQLite manifest row remains intact and retryable.
        """
        self.delete_document_points(doc_id)
        return sqlite_store.delete_document(doc_id)

    def count_points(self, chunking_strategy: str | None = None) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        count_filter = (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="chunking_strategy",
                        match=models.MatchValue(value=chunking_strategy),
                    )
                ]
            )
            if chunking_strategy
            else None
        )
        res = self.client.count(
            collection_name=self.collection_name,
            count_filter=count_filter,
            exact=True,
        )
        return int(res.count)
