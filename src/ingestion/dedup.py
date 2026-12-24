"""Near-duplicate chunk filtering using exact SHA-256 and dense cosine similarity > 0.95."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from src.db.qdrant_store import QdrantStore
from src.models import Chunk

logger = logging.getLogger(__name__)


@dataclass
class SkippedDuplicate:
    """Audit record describing a skipped duplicate chunk."""

    chunk_id: str
    matched_id: str
    reason: str
    similarity: float | None = None


@dataclass
class DedupResult:
    """Filtered chunks + dense vectors + telemetry."""

    kept_chunks: list[Chunk] = field(default_factory=list)
    kept_vectors: list[list[float]] = field(default_factory=list)
    duplicates_skipped: int = 0
    skipped: list[SkippedDuplicate] = field(default_factory=list)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def deduplicate_chunks(
    chunks: Sequence[Chunk],
    dense_vectors: Sequence[Sequence[float]],
    qdrant_store: QdrantStore | None = None,
    chunking_strategy: str = "recursive_header",
    cosine_threshold: float = 0.95,
    exclude_doc_id: str | None = None,
    check_in_doc_cosine: bool = False,
) -> DedupResult:
    """Drop chunks matching an existing content_hash or cross-doc cosine > cosine_threshold.

    Checks exact content_hash everywhere (in-doc and cross-doc) and checks dense cosine
    similarity against existing Qdrant vectors in OTHER documents (excluding exclude_doc_id).
    In-document cosine dedup is disabled by default because short sibling sections/tabs sharing
    a long [doc_title > h1] breadcrumb routinely score > 0.95 despite distinct content
    (e.g. AZFD0010 overview vs fix steps, or JS vs TS Dockerfiles).
    """
    if len(chunks) != len(dense_vectors):
        raise ValueError(
            f"chunks length ({len(chunks)}) != dense_vectors length ({len(dense_vectors)})"
        )

    existing_hashes: dict[str, str] = {}
    if qdrant_store is not None and qdrant_store.client.collection_exists(
        qdrant_store.collection_name
    ):
        existing_hashes = qdrant_store.find_existing_hashes(
            chunking_strategy=chunking_strategy,
            exclude_doc_id=exclude_doc_id,
        )

    seen_hashes: dict[str, str] = dict(existing_hashes)
    kept_chunks: list[Chunk] = []
    kept_vectors: list[list[float]] = []
    kept_matrix: list[np.ndarray] = []
    skipped: list[SkippedDuplicate] = []

    for chunk, raw_vec in zip(chunks, dense_vectors, strict=True):
        vec_list = list(raw_vec)

        # (a) Exact content_hash match (in-doc or cross-doc)
        matched_hash_id = seen_hashes.get(chunk.content_hash)
        if matched_hash_id is not None:
            skipped.append(
                SkippedDuplicate(
                    chunk_id=chunk.chunk_id,
                    matched_id=matched_hash_id,
                    reason="exact_content_hash",
                    similarity=1.0,
                )
            )
            logger.info(
                "Dedup skipped exact match chunk=%s matched=%s source=%s",
                chunk.chunk_id,
                matched_hash_id,
                chunk.source_file,
            )
            continue

        # (b) Cross-document near-duplicate cosine check against existing Qdrant vectors
        qdrant_match: tuple[str, float] | None = None
        if qdrant_store is not None and qdrant_store.client.collection_exists(
            qdrant_store.collection_name
        ):
            hits = qdrant_store.search_dense(
                query_vector=vec_list,
                chunking_strategy=chunking_strategy,
                limit=1,
                exclude_doc_id=exclude_doc_id,
            )
            if hits and float(hits[0].score) > cosine_threshold:
                qdrant_match = (str(hits[0].id), float(hits[0].score))

        if qdrant_match is not None:
            skipped.append(
                SkippedDuplicate(
                    chunk_id=chunk.chunk_id,
                    matched_id=qdrant_match[0],
                    reason="qdrant_cosine",
                    similarity=qdrant_match[1],
                )
            )
            logger.info(
                "Dedup skipped near-duplicate chunk=%s matched=%s sim=%.4f source=%s",
                chunk.chunk_id,
                qdrant_match[0],
                qdrant_match[1],
                chunk.source_file,
            )
            continue

        # (c) Optional in-doc cosine dedup (off by default to protect distinct sibling sections)
        vec_arr = np.asarray(vec_list, dtype=np.float64)
        vec_norm = float(np.linalg.norm(vec_arr))
        local_match: tuple[str, float] | None = None
        if check_in_doc_cosine and kept_matrix and vec_norm > 0.0:
            unit_vec = vec_arr / vec_norm
            sims = np.vstack(kept_matrix) @ unit_vec
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])
            if best_sim > cosine_threshold:
                local_match = (kept_chunks[best_idx].chunk_id, best_sim)

        if local_match is not None:
            skipped.append(
                SkippedDuplicate(
                    chunk_id=chunk.chunk_id,
                    matched_id=local_match[0],
                    reason="in_doc_cosine",
                    similarity=local_match[1],
                )
            )
            logger.info(
                "Dedup skipped in-doc near-duplicate chunk=%s matched=%s sim=%.4f source=%s",
                chunk.chunk_id,
                local_match[0],
                local_match[1],
                chunk.source_file,
            )
            continue

        # Keep chunk
        seen_hashes[chunk.content_hash] = chunk.chunk_id
        kept_chunks.append(chunk)
        kept_vectors.append(vec_list)
        if check_in_doc_cosine and vec_norm > 0.0:
            kept_matrix.append(vec_arr / vec_norm)

    return DedupResult(
        kept_chunks=kept_chunks,
        kept_vectors=kept_vectors,
        duplicates_skipped=len(skipped),
        skipped=skipped,
    )
