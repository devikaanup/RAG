"""Unit tests for deduplication, L2 normalization, SQLite embedding cache, and 429 backoff."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.clients.gemini_client import GeminiClient, l2_normalize
from src.db.qdrant_store import make_point_id
from src.db.sqlite_store import SQLiteStore
from src.ingestion.dedup import deduplicate_chunks
from src.models import Chunk, DocumentRecord


def _chunk(idx: int, text: str, content_hash: str, doc_id: str = "doc1") -> Chunk:
    return Chunk(
        chunk_id=make_point_id(doc_id, "recursive_header", idx, content_hash),
        doc_id=doc_id,
        source_file="a.md",
        doc_title="Doc A",
        section_path="Doc A > Sec",
        chunk_index=idx,
        chunking_strategy="recursive_header",
        content_hash=content_hash,
        char_count=len(text),
        text=text,
        display_text=f"[Doc A > Sec]\n{text}",
    )


def test_l2_normalize_produces_unit_norm_vector() -> None:
    raw = [3.0, 4.0] + [0.0] * 766
    normed = l2_normalize(raw)
    assert len(normed) == 768
    norm = math.sqrt(sum(x * x for x in normed))
    assert math.isclose(norm, 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(normed[0], 0.6, rel_tol=1e-6)
    assert math.isclose(normed[1], 0.8, rel_tol=1e-6)


def test_embedding_cache_hit_skips_api_call_without_api_key(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "state.db")
    mock_genai = MagicMock()
    unnormalized = [2.0] * 768
    mock_genai.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=unnormalized)]
    )

    # First call hits mock API and populates cache with L2-normalized vector
    client1 = GeminiClient(
        api_key="fake-key",
        sqlite_store=store,
        embed_min_interval_sec=0.0,
        genai_client=mock_genai,
    )
    vecs1 = client1.embed_texts(["AZFD0010 error note"], task_type="RETRIEVAL_DOCUMENT")
    assert mock_genai.models.embed_content.call_count == 1
    assert client1.stats.api_calls == 1
    assert client1.stats.cache_misses == 1
    assert math.isclose(float(np.linalg.norm(vecs1[0])), 1.0, rel_tol=1e-5)

    # Second call with api_key="" MUST hit SQLite cache and never invoke API
    client2 = GeminiClient(
        api_key="",
        sqlite_store=store,
        embed_min_interval_sec=0.0,
    )
    vecs2 = client2.embed_texts(["AZFD0010 error note"], task_type="RETRIEVAL_DOCUMENT")
    assert client2.stats.api_calls == 0
    assert client2.stats.cache_hits == 1
    assert np.allclose(vecs1[0], vecs2[0], atol=1e-5)
    store.close()


def test_gemini_client_retries_429_capped_at_4() -> None:
    class RateLimitError(Exception):
        code = 429

    mock_genai = MagicMock()
    mock_genai.models.embed_content.side_effect = RateLimitError("HTTP 429 RESOURCE_EXHAUSTED")

    client = GeminiClient(
        api_key="fake-key",
        sqlite_store=None,
        embed_min_interval_sec=0.0,
        max_retries=4,
        genai_client=mock_genai,
    )
    with patch("src.clients.gemini_client.time.sleep") as mock_sleep:
        with pytest.raises(RateLimitError):
            client.embed_texts(["quota test"], task_type="RETRIEVAL_QUERY")

    # 1 initial attempt + 4 retries = 5 total calls
    assert mock_genai.models.embed_content.call_count == 5
    assert mock_sleep.call_count == 4


def test_dedup_filters_exact_hash_and_protects_distinct_siblings() -> None:
    c0 = _chunk(0, "Alpha text", "hash_0")
    c1 = _chunk(1, "Alpha text duplicate", "hash_0")  # exact content_hash match
    c2 = _chunk(2, "Alpha distinct sibling section", "hash_2")  # cos ~ 0.999 > 0.95
    c3 = _chunk(3, "Completely orthogonal topic", "hash_3")  # cos = 0.0

    v0 = l2_normalize([1.0, 0.0, 0.0])
    v1 = l2_normalize([1.0, 0.0, 0.0])
    v2 = l2_normalize([0.99, 0.05, 0.0])
    v3 = l2_normalize([0.0, 0.0, 1.0])

    # Default: drops exact duplicates, keeps distinct sibling chunks in the same doc
    default_result = deduplicate_chunks(
        chunks=[c0, c1, c2, c3],
        dense_vectors=[v0, v1, v2, v3],
        qdrant_store=None,
        cosine_threshold=0.95,
    )
    assert [c.chunk_index for c in default_result.kept_chunks] == [0, 2, 3]
    assert default_result.duplicates_skipped == 1
    assert [s.reason for s in default_result.skipped] == ["exact_content_hash"]

    # Opt-in in-doc cosine check still works when explicitly requested
    strict_result = deduplicate_chunks(
        chunks=[c0, c1, c2, c3],
        dense_vectors=[v0, v1, v2, v3],
        qdrant_store=None,
        cosine_threshold=0.95,
        check_in_doc_cosine=True,
    )
    assert [c.chunk_index for c in strict_result.kept_chunks] == [0, 3]
    assert strict_result.duplicates_skipped == 2
    assert [s.reason for s in strict_result.skipped] == ["exact_content_hash", "in_doc_cosine"]


def test_dedup_checks_existing_qdrant_vectors_and_respects_exclude_doc_id() -> None:
    c_new = _chunk(0, "Shared boilerplate", "hash_new", doc_id="doc2")
    v_new = l2_normalize([1.0, 0.0, 0.0])

    mock_qdrant = MagicMock()
    mock_qdrant.collection_name = "internal_docs_v1"
    mock_qdrant.client.collection_exists.return_value = True
    mock_qdrant.find_existing_hashes.return_value = {}
    mock_qdrant.search_dense.return_value = [SimpleNamespace(id="existing-pt-1", score=0.97)]

    result = deduplicate_chunks(
        chunks=[c_new],
        dense_vectors=[v_new],
        qdrant_store=mock_qdrant,
        chunking_strategy="recursive_header",
        cosine_threshold=0.95,
        exclude_doc_id="doc2",
    )
    assert result.duplicates_skipped == 1
    assert len(result.kept_chunks) == 0
    assert result.skipped[0].matched_id == "existing-pt-1"
    assert result.skipped[0].reason == "qdrant_cosine"
    mock_qdrant.search_dense.assert_called_once_with(
        query_vector=v_new,
        chunking_strategy="recursive_header",
        limit=1,
        exclude_doc_id="doc2",
    )


def test_deterministic_point_id_and_atomic_delete(tmp_path: Path) -> None:
    id_a = make_point_id("doc1", "recursive_header", 0, "abc")
    id_b = make_point_id("doc1", "recursive_header", 0, "abc")
    id_c = make_point_id("doc1", "fixed", 0, "abc")
    assert id_a == id_b
    assert id_a != id_c

    sqlite_store = SQLiteStore(tmp_path / "state.db")
    sqlite_store.upsert_document(
        DocumentRecord(
            doc_id="doc1",
            source_file="test.md",
            mime_type="text/markdown",
            file_sha256="f" * 64,
            chunking_strategy="recursive_header",
            chunk_count=2,
        )
    )
    assert sqlite_store.get_document("doc1") is not None

    from src.db.qdrant_store import QdrantStore

    mock_client = MagicMock()
    qdrant_store = QdrantStore(client=mock_client)
    deleted = qdrant_store.delete_document("doc1", sqlite_store)
    assert deleted is True
    assert mock_client.delete.call_count == 1
    assert sqlite_store.get_document("doc1") is None
    sqlite_store.close()
