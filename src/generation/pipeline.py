"""Full retrieve -> abstention gate -> generate -> verify -> confidence pipeline."""

from __future__ import annotations

import time
from collections.abc import Sequence

from src.generation.confidence import check_abstention, compute_confidence
from src.generation.synthesizer import GeminiSynthesizer
from src.generation.verifier import NLIVerifier
from src.models import (
    AskResponse,
    ChunkingStrategy,
    Citation,
    LatencyBreakdown,
    RetrievalHit,
    RetrievalMode,
    SuggestedDoc,
)
from src.retrieval.engine import RetrievalEngine


def _hits_to_citations(hits: Sequence[RetrievalHit]) -> list[Citation]:
    return [
        Citation(
            id=idx,
            chunk_id=hit.chunk_id,
            doc_id=hit.doc_id,
            source_file=hit.source_file,
            doc_title=hit.doc_title,
            section_path=hit.section_path,
            pivot_scope=hit.pivot_scope,
            page_number=hit.page_number,
            text=hit.text,
            dense_rank=hit.dense_rank,
            sparse_rank=hit.sparse_rank,
            rrf_score=hit.rrf_score,
            rerank_logit=hit.rerank_logit,
            rerank_prob=hit.rerank_prob,
            source_repo=hit.source_repo,
            commit_sha=hit.commit_sha,
            source_url=hit.source_url,
            ms_date=hit.ms_date,
            license=hit.license,
        )
        for idx, hit in enumerate(hits, start=1)
    ]


def _hits_to_suggested_docs(hits: Sequence[RetrievalHit]) -> list[SuggestedDoc]:
    seen: set[str] = set()
    suggested: list[SuggestedDoc] = []
    for hit in hits:
        key = f"{hit.source_file}:{hit.section_path}"
        if key in seen:
            continue
        seen.add(key)
        suggested.append(
            SuggestedDoc(
                source_file=hit.source_file,
                section_path=hit.section_path,
                source_url=hit.source_url,
                rerank_prob=hit.rerank_prob,
            )
        )
    return suggested


class RAGPipeline:
    """Orchestrates retrieval, pre-LLM abstention gating, generation, NLI verification."""

    def __init__(
        self,
        retrieval_engine: RetrievalEngine,
        synthesizer: GeminiSynthesizer,
        verifier: NLIVerifier,
        *,
        abstention_threshold: float = 0.35,
    ) -> None:
        self.retrieval_engine = retrieval_engine
        self.synthesizer = synthesizer
        self.verifier = verifier
        self.abstention_threshold = abstention_threshold

    def ask(
        self,
        question: str,
        *,
        mode: RetrievalMode = "hybrid_reranked",
        chunking_strategy: ChunkingStrategy = "recursive_header",
        top_k: int = 5,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
    ) -> AskResponse:
        """Execute full grounded RAG pipeline with pre-LLM abstention gating."""
        t_start = time.perf_counter()

        retrieval = self.retrieval_engine.retrieve(
            question,
            mode=mode,
            chunking_strategy=chunking_strategy,
            top_k=top_k,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )
        hits = retrieval.hits
        citations = _hits_to_citations(hits)

        # Pre-LLM abstention gate (requires rerank_prob for hybrid_reranked mode)
        abstained, abstention_reason = check_abstention(
            hits,
            threshold=self.abstention_threshold,
            require_rerank_prob=(mode == "hybrid_reranked"),
        )
        if abstained:
            suggested = _hits_to_suggested_docs(hits)
            top_prob = hits[0].rerank_prob if hits else None
            score_note = f" (best rerank_prob={top_prob:.4f})" if top_prob is not None else ""
            answer = (
                "I cannot answer this question from the indexed Azure Functions documentation"
                f"{score_note}. {abstention_reason}"
            )
            confidence = compute_confidence(hits, [])
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return AskResponse(
                answer=answer,
                abstained=True,
                abstention_reason=abstention_reason,
                citations=citations,
                claim_verifications=[],
                confidence=confidence,
                latency_ms=LatencyBreakdown(
                    retrieve_ms=retrieval.retrieve_ms,
                    rerank_ms=retrieval.rerank_ms,
                    llm_ms=0.0,
                    verify_ms=0.0,
                    total_ms=total_ms,
                ),
                suggested_docs=suggested,
                mode=mode,
                chunking_strategy=chunking_strategy,
                model_used=None,
            )

        # Synthesize grounded cited answer
        t_llm = time.perf_counter()
        synthesis = self.synthesizer.generate(question, hits)
        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 2)

        # Pre-load local NLI model outside verify_ms so verify_ms reflects inference latency
        if hasattr(self.verifier, "is_loaded") and not self.verifier.is_loaded:
            self.verifier.load()

        # Local CPU NLI citation verification
        t_verify = time.perf_counter()
        claim_verifications = self.verifier.verify(synthesis.text, hits)
        verify_ms = round((time.perf_counter() - t_verify) * 1000.0, 2)

        # Deterministic composite confidence
        confidence = compute_confidence(hits, claim_verifications)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return AskResponse(
            answer=synthesis.text,
            abstained=False,
            abstention_reason=None,
            citations=citations,
            claim_verifications=claim_verifications,
            confidence=confidence,
            latency_ms=LatencyBreakdown(
                retrieve_ms=retrieval.retrieve_ms,
                rerank_ms=retrieval.rerank_ms,
                llm_ms=llm_ms,
                verify_ms=verify_ms,
                total_ms=total_ms,
            ),
            suggested_docs=[],
            mode=mode,
            chunking_strategy=chunking_strategy,
            model_used=synthesis.model_used,
        )
