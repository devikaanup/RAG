"""Unit tests for RAGPipeline abstention gate, fallback, and thinking_level validation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.generation.pipeline import RAGPipeline
from src.generation.synthesizer import GeminiSynthesizer, SynthesisResult
from src.models import ClaimVerification, RetrievalHit
from src.retrieval.engine import RetrievalResult


def _hit(prob: float) -> RetrievalHit:
    return RetrievalHit(
        chunk_id="c1",
        doc_id="d1",
        source_file="azfd0010.md",
        doc_title="AZFD0010",
        section_path="AZFD0010 > Fix",
        pivot_scope="consumption-plan",
        chunk_index=0,
        chunking_strategy="recursive_header",
        text="Remove WEBSITE_TIME_ZONE or TZ.",
        display_text="[AZFD0010 > Fix | pivot: consumption-plan]\nRemove WEBSITE_TIME_ZONE or TZ.",
        source_url="https://learn.microsoft.com/en-us/azure/azure-functions/errors-diagnostics/diagnostic-events/azfd0010",
        dense_rank=1,
        sparse_rank=1,
        rrf_score=0.016,
        rerank_logit=2.0,
        rerank_prob=prob,
    )


def test_abstention_gate_never_calls_generator_or_verifier() -> None:
    mock_engine = MagicMock()
    mock_engine.retrieve.return_value = RetrievalResult(
        hits=[_hit(0.12)],
        retrieve_ms=15.0,
        rerank_ms=42.0,
        dense_count=20,
        sparse_count=20,
        mode="hybrid_reranked",
        chunking_strategy="recursive_header",
    )
    mock_synth = MagicMock()
    mock_verifier = MagicMock()

    pipeline = RAGPipeline(
        retrieval_engine=mock_engine,
        synthesizer=mock_synth,
        verifier=mock_verifier,
        abstention_threshold=0.35,
    )
    resp = pipeline.ask("How do I calculate Cosmos DB RU/s autoscale throughput?")

    assert resp.abstained is True
    assert resp.model_used is None
    assert mock_synth.generate.call_count == 0
    assert mock_verifier.verify.call_count == 0
    assert len(resp.suggested_docs) == 1
    assert resp.suggested_docs[0].source_file == "azfd0010.md"
    assert resp.latency_ms.llm_ms == 0.0
    assert resp.latency_ms.verify_ms == 0.0


def test_pipeline_runs_full_flow_above_threshold() -> None:
    mock_engine = MagicMock()
    mock_engine.retrieve.return_value = RetrievalResult(
        hits=[_hit(0.92)],
        retrieve_ms=12.0,
        rerank_ms=35.0,
        dense_count=20,
        sparse_count=20,
        mode="hybrid_reranked",
        chunking_strategy="recursive_header",
    )
    mock_synth = MagicMock()
    mock_synth.generate.return_value = SynthesisResult(
        text="Remove WEBSITE_TIME_ZONE or TZ [1].",
        model_used="gemini-4-hydrogen",
    )
    mock_verifier = MagicMock()
    mock_verifier.verify.return_value = [
        ClaimVerification(
            claim_text="Remove WEBSITE_TIME_ZONE or TZ.",
            cited_ids=[1],
            status="verified",
        )
    ]

    pipeline = RAGPipeline(mock_engine, mock_synth, mock_verifier, abstention_threshold=0.35)
    resp = pipeline.ask("How to fix AZFD0010?")

    assert resp.abstained is False
    assert resp.model_used == "gemini-4-hydrogen"
    assert mock_synth.generate.call_count == 1
    assert mock_verifier.verify.call_count == 1
    assert resp.confidence.citation_coverage == 1.0
    assert resp.citations[0].pivot_scope == "consumption-plan"


def test_synthesizer_rejects_minimal_and_falls_back_on_quota() -> None:
    with pytest.raises(ValueError, match="minimal"):
        GeminiSynthesizer(api_key="x", thinking_level="minimal")

    class DailyQuotaError(Exception):
        code = 429

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        DailyQuotaError("429 RESOURCE_EXHAUSTED PerDay quota exceeded"),
        SimpleNamespace(text="Fallback answer [1]."),
    ]
    synth = GeminiSynthesizer(
        api_key="fake",
        primary_model="gemini-4-hydrogen",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="low",
        min_interval_sec=0.0,
        genai_client=mock_client,
    )
    res = synth.generate("Q?", [_hit(0.9)])
    assert res.model_used == "gemini-3.5-flash-lite"
    assert res.text == "Fallback answer [1]."
    assert mock_client.models.generate_content.call_count == 2


def test_synthesizer_503_caps_retries_and_falls_back_with_timeout() -> None:
    from unittest.mock import patch

    class UnavailableError(Exception):
        code = 503

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        UnavailableError("503 UNAVAILABLE high demand"),
        UnavailableError("503 UNAVAILABLE high demand"),
        SimpleNamespace(text="Fallback after 503 [1]."),
    ]
    synth = GeminiSynthesizer(
        api_key="fake",
        primary_model="gemini-4-hydrogen",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="low",
        min_interval_sec=0.0,
        request_timeout_ms=30_000,
        genai_client=mock_client,
    )
    with patch("src.generation.synthesizer.time.sleep") as mock_sleep:
        res = synth.generate("Q?", [_hit(0.9)])

    assert res.model_used == "gemini-3.5-flash-lite"
    assert res.text == "Fallback after 503 [1]."
    # 1 initial + 1 retry on primary (503 capped), then 1 fallback call
    assert mock_client.models.generate_content.call_count == 3
    assert mock_sleep.call_count == 1
    first_cfg = mock_client.models.generate_content.call_args_list[0].kwargs["config"]
    assert first_cfg.http_options.timeout == 30_000
