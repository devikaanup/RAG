"""Offline FastAPI endpoint tests using TestClient and mocked dependencies."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import Settings
from src.db.sqlite_store import SQLiteStore
from src.models import (
    AskResponse,
    Citation,
    ConfidenceBreakdown,
    DocumentRecord,
    LatencyBreakdown,
    SuggestedDoc,
)


def _build_test_client(
    tmp_path: Path,
    *,
    with_eval_report: bool = True,
) -> tuple[TestClient, SQLiteStore, MagicMock, MagicMock]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    manifest_path = tmp_path / "corpus_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "repo": "MicrosoftDocs/azure-docs",
                "commit_sha": "956e09257edd7e4c36b41555c84acf2f54fdc687",
                "license_docs": "CC-BY-4.0",
                "license_code": "MIT",
                "files": [],
            }
        ),
        encoding="utf-8",
    )
    eval_path = tmp_path / "latest_report.json"
    if with_eval_report:
        eval_path.write_text(json.dumps({"golden_qa_count": 30, "runs": []}), encoding="utf-8")

    settings = Settings(
        gemini_api_key="",
        sqlite_path=tmp_path / "state.db",
        corpus_manifest_path=manifest_path,
        uploads_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        eval_report_json_path=eval_path,
    )
    sqlite_store = SQLiteStore(settings.sqlite_path)
    mock_qdrant = MagicMock()
    mock_qdrant.ping.return_value = True
    mock_qdrant.count_points.return_value = 1256
    mock_qdrant.delete_document.side_effect = lambda doc_id, sq: sq.delete_document(doc_id)

    mock_reranker = MagicMock()
    mock_reranker.is_loaded = True
    mock_verifier = MagicMock()
    mock_verifier.is_loaded = True
    mock_pipeline = MagicMock()

    app = create_app(
        settings=settings,
        preload_models=False,
        overrides={
            "sqlite_store": sqlite_store,
            "qdrant_store": mock_qdrant,
            "gemini_client": MagicMock(),
            "reranker": mock_reranker,
            "verifier": mock_verifier,
            "rag_pipeline": mock_pipeline,
        },
    )
    return TestClient(app), sqlite_store, mock_qdrant, mock_pipeline


def test_health_includes_corpus_attribution(tmp_path: Path) -> None:
    client, sq, _, _ = _build_test_client(tmp_path)
    with client:
        resp = client.get("/v1/health")
    sq.close()
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["qdrant_ok"] is True
    assert body["sqlite_ok"] is True
    assert body["collection_point_count"] == 1256
    attr = body["corpus_attribution"]
    assert attr["repo"] == "MicrosoftDocs/azure-docs"
    assert attr["commit_sha_short"] == "956e09257edd"
    assert attr["license_docs"] == "CC-BY-4.0"
    assert attr["license_code"] == "MIT"
    assert "Not affiliated" in attr["non_endorsement_notice"]


def test_documents_list_and_delete(tmp_path: Path) -> None:
    client, sq, mock_qdrant, _ = _build_test_client(tmp_path)
    sq.upsert_document(
        DocumentRecord(
            doc_id="doc-abc",
            source_file="azfd0010.md",
            mime_type="text/markdown",
            file_sha256="a" * 64,
            chunking_strategy="recursive_header",
            chunk_count=4,
            duplicates_skipped=0,
            includes_stripped=0,
            source_url="https://learn.microsoft.com/en-us/azure/azure-functions/errors-diagnostics/diagnostic-events/azfd0010",
            ms_date="12/05/2023",
            license="CC-BY-4.0 (docs) / MIT (code samples)",
        )
    )
    with client:
        docs_resp = client.get("/v1/documents")
        assert docs_resp.status_code == 200
        assert len(docs_resp.json()) == 1
        assert docs_resp.json()[0]["doc_id"] == "doc-abc"

        del_ok = client.delete("/v1/documents/doc-abc")
        assert del_ok.status_code == 200
        assert del_ok.json() == {"doc_id": "doc-abc", "deleted": True}
        mock_qdrant.delete_document.assert_called_once()

        del_404 = client.delete("/v1/documents/missing-id")
        assert del_404.status_code == 404
    sq.close()


def test_ingest_valid_unsupported_and_oversize(tmp_path: Path) -> None:
    client, sq, _, _ = _build_test_client(tmp_path)
    fake_record = DocumentRecord(
        doc_id="up-1",
        source_file="uploads/note.md",
        mime_type="text/markdown",
        file_sha256="b" * 64,
        chunking_strategy="recursive_header",
        chunk_count=2,
        duplicates_skipped=0,
        includes_stripped=1,
    )
    with client:
        with patch("src.api.routes.ingest_file", return_value=fake_record) as mock_ingest:
            ok = client.post(
                "/v1/ingest?chunking_strategy=recursive_header",
                files={"file": ("note.md", b"# Hello\nContent", "text/markdown")},
            )
            assert ok.status_code == 201
            assert ok.json()["document"]["doc_id"] == "up-1"
            assert mock_ingest.call_count == 1

        bad_ext = client.post(
            "/v1/ingest",
            files={"file": ("malware.exe", b"nope", "application/octet-stream")},
        )
        assert bad_ext.status_code == 415

        bad_mime = client.post(
            "/v1/ingest",
            files={"file": ("doc.md", b"# hi", "image/png")},
        )
        assert bad_mime.status_code == 415

        too_big = client.post(
            "/v1/ingest",
            files={"file": ("big.txt", b"x" * (10 * 1024 * 1024 + 1), "text/plain")},
        )
        assert too_big.status_code == 413
    sq.close()


def test_ask_normal_and_abstained(tmp_path: Path) -> None:
    client, sq, _, mock_pipeline = _build_test_client(tmp_path)
    normal_resp = AskResponse(
        answer="Remove WEBSITE_TIME_ZONE [1].",
        abstained=False,
        citations=[
            Citation(
                id=1,
                chunk_id="c1",
                doc_id="d1",
                source_file="azfd0010.md",
                doc_title="AZFD0010",
                section_path="Fix",
                pivot_scope="consumption-plan",
                text="Remove WEBSITE_TIME_ZONE.",
                dense_rank=1,
                sparse_rank=1,
                rrf_score=0.016,
                rerank_logit=9.8,
                rerank_prob=0.83,
            )
        ],
        confidence=ConfidenceBreakdown(
            retrieval=0.83, citation_coverage=1.0, contradiction_penalty=0.0, composite=0.92
        ),
        latency_ms=LatencyBreakdown(
            retrieve_ms=10.0, rerank_ms=500.0, llm_ms=2000.0, verify_ms=400.0, total_ms=2910.0
        ),
    )
    abstain_resp = AskResponse(
        answer="Cannot answer.",
        abstained=True,
        abstention_reason="Below threshold.",
        suggested_docs=[
            SuggestedDoc(
                source_file="flex-consumption-plan.md",
                section_path="Default quota",
                rerank_prob=0.11,
            )
        ],
        confidence=ConfidenceBreakdown(
            retrieval=0.11, citation_coverage=0.0, contradiction_penalty=0.0, composite=0.05
        ),
        latency_ms=LatencyBreakdown(
            retrieve_ms=10.0, rerank_ms=450.0, llm_ms=0.0, verify_ms=0.0, total_ms=460.0
        ),
    )
    with client:
        mock_pipeline.ask.return_value = normal_resp
        r1 = client.post("/v1/ask", json={"question": "Fix AZFD0010?"})
        assert r1.status_code == 200
        assert r1.json()["abstained"] is False
        assert r1.json()["citations"][0]["rerank_logit"] == 9.8

        mock_pipeline.ask.return_value = abstain_resp
        r2 = client.post("/v1/ask", json={"question": "Cosmos DB RU/s?"})
        assert r2.status_code == 200
        assert r2.json()["abstained"] is True
        assert r2.json()["latency_ms"]["llm_ms"] == 0.0
    sq.close()


def test_eval_latest_200_and_404(tmp_path: Path) -> None:
    client_ok, sq1, _, _ = _build_test_client(tmp_path / "with_report", with_eval_report=True)
    with client_ok:
        r = client_ok.get("/v1/eval/latest")
        assert r.status_code == 200
        assert r.json()["golden_qa_count"] == 30
    sq1.close()

    client_404, sq2, _, _ = _build_test_client(tmp_path / "no_report", with_eval_report=False)
    with client_404:
        r = client_404.get("/v1/eval/latest")
        assert r.status_code == 404
    sq2.close()
