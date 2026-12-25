#!/usr/bin/env python3
"""Evaluation & ablation runner (SPEC.md Section 7.4).

Usage examples:
  .venv/bin/python -m src.eval.run_eval --strategies recursive_header --logit-sweep --skip-judge
  .venv/bin/python -m src.eval.run_eval --strategies recursive_header,fixed --skip-judge
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

from src.clients.gemini_client import GeminiClient
from src.config import get_settings
from src.db.qdrant_store import QdrantStore
from src.db.sqlite_store import SQLiteStore
from src.eval.judge import OfflineJudge
from src.eval.metrics import (
    QueryEvalResult,
    compute_live_faithfulness,
    compute_mode_deltas,
    expected_term_hit_rate,
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
    summarize_results,
)
from src.generation.confidence import check_abstention
from src.generation.pipeline import RAGPipeline
from src.generation.synthesizer import GeminiSynthesizer
from src.generation.verifier import NLIVerifier
from src.models import ChunkingStrategy
from src.retrieval.engine import RetrievalEngine
from src.retrieval.reranker import CrossEncoderReranker

DEFAULT_GOLDEN_PATH = Path("data/eval/golden_qa.json")
DEFAULT_OUTPUT_DIR = Path("data/eval/reports")


def load_golden_qa(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_logit_sweep(
    golden_items: list[dict[str, Any]],
    engine: RetrievalEngine,
    *,
    strategy: ChunkingStrategy = "recursive_header",
    abstention_threshold: float = 0.35,
    logit_shift: float = 7.58,
) -> dict[str, Any]:
    """Run hybrid_reranked retrieval (0 LLM calls) across all golden_qa items."""
    rows: list[dict[str, Any]] = []
    for item in golden_items:
        res = engine.retrieve(
            item["question"],
            mode="hybrid_reranked",
            chunking_strategy=strategy,
            top_k=5,
        )
        top = res.hits[0] if res.hits else None
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "should_abstain": bool(item["should_abstain"]),
                "top_logit": (
                    round(top.rerank_logit, 4) if (top and top.rerank_logit is not None) else None
                ),
                "top_prob": (
                    round(top.rerank_prob, 4) if (top and top.rerank_prob is not None) else None
                ),
                "top_source": top.source_file if top else None,
                "top_sparse_score": (
                    round(top.sparse_score, 2) if (top and top.sparse_score is not None) else None
                ),
            }
        )

    rows.sort(key=lambda r: (r["top_logit"] is None, r["top_logit"] or 0.0))

    answerable_logits = [
        r["top_logit"]
        for r in rows
        if not r["should_abstain"] and r["top_logit"] is not None
    ]
    oos_logits = [
        r["top_logit"]
        for r in rows
        if r["category"] == "out_of_scope_abstention" and r["top_logit"] is not None
    ]
    all_abstain_logits = [
        r["top_logit"]
        for r in rows
        if r["should_abstain"] and r["top_logit"] is not None
    ]

    min_ans = min(answerable_logits) if answerable_logits else None
    max_oos = max(oos_logits) if oos_logits else None
    max_all_abstain = max(all_abstain_logits) if all_abstain_logits else None

    overlap_oos = (min_ans is not None and max_oos is not None and max_oos >= min_ans)
    suggested_midpoint = (
        round((min_ans + max_oos) / 2.0, 4)
        if (min_ans is not None and max_oos is not None)
        else None
    )

    return {
        "strategy": strategy,
        "logit_shift_used": logit_shift,
        "abstention_threshold_prob": abstention_threshold,
        "rows": rows,
        "min_answerable_logit": min_ans,
        "max_out_of_scope_logit": max_oos,
        "max_all_should_abstain_logit": max_all_abstain,
        "overlap_detected": overlap_oos,
        "suggested_midpoint_logit": suggested_midpoint,
    }


def print_logit_sweep_table(sweep: dict[str, Any]) -> None:
    print(
        f"\n=== 30-Query Logit Sweep (strategy={sweep['strategy']}, "
        f"shift={sweep['logit_shift_used']}) ==="
    )
    print(
        f"{'ID':<7} {'Category':<27} {'Abstain':<8} "
        f"{'Logit':>8} {'Prob':>7} {'Sparse':>7} Top Source"
    )
    print("-" * 112)
    for r in sweep["rows"]:
        lg = f"{r['top_logit']:.4f}" if r["top_logit"] is not None else "N/A"
        pr = f"{r['top_prob']:.4f}" if r["top_prob"] is not None else "N/A"
        sp = f"{r['top_sparse_score']:.2f}" if r["top_sparse_score"] is not None else "None"
        print(
            f"{r['id']:<7} {r['category']:<27} {str(r['should_abstain']):<8} "
            f"{lg:>8} {pr:>7} {sp:>7} {r['top_source']}"
        )
    print("-" * 112)
    print(f"Min answerable logit         : {sweep['min_answerable_logit']}")
    print(f"Max out_of_scope logit       : {sweep['max_out_of_scope_logit']}")
    print(f"Max all-should_abstain logit : {sweep['max_all_should_abstain_logit']}")
    print(f"Overlap (OOS >= answerable)? : {sweep['overlap_detected']}")
    print(f"Suggested midpoint logit     : {sweep['suggested_midpoint_logit']}")


def _fmt(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "—"


def render_report_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Evaluation Report — Hybrid-Search RAG Over Azure Functions Docs",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Golden QA Count:** `{report['golden_qa_count']}`",
        f"- **Judge Enabled:** `{not report['skip_judge']}`",
        f"- **Reranker Model:** `{report['config']['reranker_model']}` "
        f"(logit shift: `{report['config']['reranker_logit_shift']}`)",
        f"- **Abstention Threshold (prob):** `{report['config']['abstention_threshold']}`",
        "",
        "## Overall Retrieval & Abstention Ablation",
        "",
        "| Strategy | Mode | Recall@5 | Recall@10 | MRR | NDCG@5 | Term Hit@5 "
        "| OOS Abs | Abs Prec | Abs Rec | False Abs | Retrieve ms | Rerank ms |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for run in report["runs"]:
        s = run["summary"]
        ab = s["abstention"]
        lat = s["latency_ms"]
        oos_str = f"{ab['oos_tp']}/{ab['oos_total']} ({ab['oos_recall']:.2f})"
        lines.append(
            f"| `{run['strategy']}` | `{run['mode']}` | {_fmt(s['recall_at_5'])} "
            f"| {_fmt(s['recall_at_10'])} | {_fmt(s['mrr'])} | {_fmt(s['ndcg_at_5'])} "
            f"| {_fmt(s['term_hit_rate'])} | {oos_str} | {_fmt(ab['precision'])} "
            f"| {_fmt(ab['recall'])} | {_fmt(ab['false_abstention_rate'])} "
            f"| {lat['retrieve_mean']:.1f} | {lat['rerank_mean']:.1f} |"
        )

    lines.extend(
        [
            "",
            "> **Notes:**",
            "> - `OOS Abs` measures pure pre-LLM retrieval-gate recall on "
            "`out_of_scope_abstention` only (4 queries), separate from "
            "`ambiguous_or_partial` (`qa_030` Flex dollar pricing, which is an "
            "LLM-level honesty check because its billing `[!INCLUDE]` table was stripped).",
            "> - For `hybrid_reranked`, live serving caps output at `rerank_top_n=5`; "
            "in `--skip-judge` eval, `Recall@10` evaluates the top 10 reranked candidates "
            "from the top-20 fused pool.",
        ]
    )

    if report.get("deltas"):
        lines.extend(
            [
                "",
                "## `hybrid_reranked` vs `dense_only` Deltas",
                "",
                "| Strategy | Scope | Δ Recall@5 | Δ MRR | Δ NDCG@5 |",
                "| :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for strat, delta_map in report["deltas"].items():
            for scope, vals in delta_map.items():
                def _sd(v: float | None) -> str:
                    return f"{v:+.4f}" if v is not None else "—"

                lines.append(
                    f"| `{strat}` | `{scope}` | {_sd(vals['recall_at_5'])} "
                    f"| {_sd(vals['mrr'])} | {_sd(vals['ndcg_at_5'])} |"
                )

    lines.extend(["", "## Per-Category Breakdown (by Strategy & Mode)"])
    for run in report["runs"]:
        lines.extend(
            [
                "",
                f"### `{run['strategy']}` / `{run['mode']}`",
                "",
                "| Category | N | Recall@5 | Recall@10 | MRR | NDCG@5 | Term Hit@5 | Abstained |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cat, cm in run["summary"]["categories"].items():
            lines.append(
                f"| `{cat}` | {cm['count']} | {_fmt(cm['recall_at_5'])} "
                f"| {_fmt(cm['recall_at_10'])} | {_fmt(cm['mrr'])} | {_fmt(cm['ndcg_at_5'])} "
                f"| {_fmt(cm['term_hit_rate'])} | {cm['abstained_count']} |"
            )

    if report.get("logit_sweep"):
        sw = report["logit_sweep"]
        lines.extend(
            [
                "",
                "## Logit Sweep Summary (`hybrid_reranked`)",
                "",
                f"- **Min answerable logit:** `{sw['min_answerable_logit']}`",
                f"- **Max `out_of_scope_abstention` logit:** `{sw['max_out_of_scope_logit']}`",
                f"- **Max all `should_abstain=true` logit:** "
                f"`{sw['max_all_should_abstain_logit']}`",
                f"- **Overlap detected (OOS >= answerable):** `{sw['overlap_detected']}`",
                f"- **Suggested midpoint logit:** `{sw['suggested_midpoint_logit']}`",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run retrieval/RAG ablations over golden_qa.json."
    )
    parser.add_argument(
        "--strategies",
        default="recursive_header",
        help="Comma-separated chunking strategies (default: recursive_header).",
    )
    parser.add_argument(
        "--modes",
        default="dense_only,sparse_only,hybrid,hybrid_reranked",
        help="Comma-separated retrieval modes.",
    )
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--logit-sweep",
        action="store_true",
        help="Print full 30-query sorted raw ettin logit + calibrated prob table.",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Skip LLM generation and offline judge (0 LLM calls; retrieval/abstention only).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    golden_items = load_golden_qa(args.golden)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    sqlite_store = SQLiteStore(settings.sqlite_path)
    qdrant_store = QdrantStore(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        embedding_dim=settings.embedding_dim,
    )
    gemini_client = GeminiClient(
        api_key=settings.gemini_api_key,
        sqlite_store=sqlite_store,
        embedding_model=settings.embedding_model,
        embedding_dim=settings.embedding_dim,
        embed_batch_size=settings.embed_batch_size,
        llm_min_interval_sec=settings.llm_min_interval_sec,
    )
    reranker = CrossEncoderReranker(
        model_name=settings.reranker_model,
        logit_shift=settings.effective_reranker_logit_shift,
    )
    if "hybrid_reranked" in modes or args.logit_sweep:
        reranker.load()

    engine = RetrievalEngine(
        qdrant_store=qdrant_store,
        gemini_client=gemini_client,
        reranker=reranker,
        dense_top_k=settings.dense_top_k,
        sparse_top_k=settings.sparse_top_k,
        rrf_k=settings.rrf_k,
        rrf_weight_dense=settings.rrf_weight_dense,
        rrf_weight_sparse=settings.rrf_weight_sparse,
        rerank_top_n=settings.rerank_top_n,
    )

    pipeline: RAGPipeline | None = None
    judge: OfflineJudge | None = None
    if not args.skip_judge:
        synth = GeminiSynthesizer(
            api_key=settings.gemini_api_key,
            primary_model=settings.llm_model,
            thinking_level=settings.llm_thinking_level,
            min_interval_sec=settings.llm_min_interval_sec,
        )
        verifier = NLIVerifier(model_name=settings.nli_model)
        verifier.load()
        pipeline = RAGPipeline(
            retrieval_engine=engine,
            synthesizer=synth,
            verifier=verifier,
            abstention_threshold=settings.abstention_threshold,
        )
        judge = OfflineJudge(
            api_key=settings.gemini_api_key,
            sqlite_store=sqlite_store,
            judge_model=settings.eval_judge_model,
        )

    runs: list[dict[str, Any]] = []
    deltas: dict[str, dict[str, dict[str, float | None]]] = {}
    sweep_data: dict[str, Any] | None = None

    try:
        if args.logit_sweep:
            sweep_data = run_logit_sweep(
                golden_items,
                engine,
                strategy=strategies[0],  # type: ignore[arg-type]
                abstention_threshold=settings.abstention_threshold,
                logit_shift=settings.effective_reranker_logit_shift,
            )
            print_logit_sweep_table(sweep_data)

        for strategy in strategies:
            by_mode: dict[str, dict[str, Any]] = {}
            for mode in modes:
                query_results: list[QueryEvalResult] = []
                for item in golden_items:
                    expected_sources = item.get("expected_sources") or []
                    expected_terms = item.get("expected_terms") or []
                    should_abstain = bool(item.get("should_abstain", False))

                    if args.skip_judge or pipeline is None or judge is None:
                        ret = engine.retrieve(
                            item["question"],
                            mode=mode,  # type: ignore[arg-type]
                            chunking_strategy=strategy,  # type: ignore[arg-type]
                            top_k=10,
                        )
                        hits = ret.hits
                        abstained = False
                        if mode == "hybrid_reranked":
                            abstained, _ = check_abstention(
                                hits,
                                threshold=settings.abstention_threshold,
                                require_rerank_prob=True,
                            )
                        top = hits[0] if hits else None
                        query_results.append(
                            QueryEvalResult(
                                qa_id=item["id"],
                                category=item["category"],
                                should_abstain=should_abstain,
                                abstained=abstained,
                                recall_at_5=(
                                    recall_at_k(hits, expected_sources, 5)
                                    if expected_sources
                                    else None
                                ),
                                recall_at_10=(
                                    recall_at_k(hits, expected_sources, 10)
                                    if expected_sources
                                    else None
                                ),
                                mrr=(
                                    mean_reciprocal_rank(hits, expected_sources)
                                    if expected_sources
                                    else None
                                ),
                                ndcg_at_5=(
                                    ndcg_at_k(hits, expected_sources, 5)
                                    if expected_sources
                                    else None
                                ),
                                term_hit_rate=expected_term_hit_rate(hits, expected_terms, 5),
                                top_source=top.source_file if top else None,
                                top_rerank_logit=top.rerank_logit if top else None,
                                top_rerank_prob=top.rerank_prob if top else None,
                                retrieve_ms=ret.retrieve_ms,
                                rerank_ms=ret.rerank_ms,
                            )
                        )
                    else:
                        t0 = time.perf_counter()
                        ret10 = engine.retrieve(
                            item["question"],
                            mode=mode,  # type: ignore[arg-type]
                            chunking_strategy=strategy,  # type: ignore[arg-type]
                            top_k=10,
                        )
                        resp = pipeline.ask(
                            item["question"],
                            mode=mode,  # type: ignore[arg-type]
                            chunking_strategy=strategy,  # type: ignore[arg-type]
                            top_k=settings.rerank_top_n,
                        )
                        _ = t0
                        correctness = None
                        completeness = None
                        if not resp.abstained and item.get("golden_answer"):
                            verdict = judge.grade(
                                item["question"],
                                item["golden_answer"],
                                resp.answer,
                            )
                            correctness = verdict.answer_correctness
                            completeness = verdict.completeness
                        top = ret10.hits[0] if ret10.hits else None
                        query_results.append(
                            QueryEvalResult(
                                qa_id=item["id"],
                                category=item["category"],
                                should_abstain=should_abstain,
                                abstained=resp.abstained,
                                recall_at_5=(
                                    recall_at_k(ret10.hits, expected_sources, 5)
                                    if expected_sources
                                    else None
                                ),
                                recall_at_10=(
                                    recall_at_k(ret10.hits, expected_sources, 10)
                                    if expected_sources
                                    else None
                                ),
                                mrr=(
                                    mean_reciprocal_rank(ret10.hits, expected_sources)
                                    if expected_sources
                                    else None
                                ),
                                ndcg_at_5=(
                                    ndcg_at_k(ret10.hits, expected_sources, 5)
                                    if expected_sources
                                    else None
                                ),
                                term_hit_rate=expected_term_hit_rate(ret10.hits, expected_terms, 5),
                                top_source=top.source_file if top else None,
                                top_rerank_logit=top.rerank_logit if top else None,
                                top_rerank_prob=top.rerank_prob if top else None,
                                retrieve_ms=resp.latency_ms.retrieve_ms,
                                rerank_ms=resp.latency_ms.rerank_ms,
                                llm_ms=resp.latency_ms.llm_ms,
                                verify_ms=resp.latency_ms.verify_ms,
                                live_faithfulness=compute_live_faithfulness(
                                    resp.claim_verifications
                                ),
                                answer_correctness=correctness,
                                completeness=completeness,
                            )
                        )

                summary = summarize_results(query_results)
                by_mode[mode] = summary
                runs.append(
                    {
                        "strategy": strategy,
                        "mode": mode,
                        "summary": summary,
                        "per_query": [r.__dict__ for r in query_results],
                    }
                )

            if "hybrid_reranked" in by_mode and "dense_only" in by_mode:
                deltas[strategy] = compute_mode_deltas(
                    by_mode["hybrid_reranked"],
                    by_mode["dense_only"],
                )

        report: dict[str, Any] = {
            "generated_at_utc": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat(),
            "golden_qa_count": len(golden_items),
            "skip_judge": bool(args.skip_judge),
            "strategies": strategies,
            "modes": modes,
            "config": {
                "embedding_model": settings.embedding_model,
                "embedding_dim": settings.embedding_dim,
                "reranker_model": settings.reranker_model,
                "reranker_logit_shift": settings.effective_reranker_logit_shift,
                "abstention_threshold": settings.abstention_threshold,
                "rrf_k": settings.rrf_k,
                "rrf_weight_dense": settings.rrf_weight_dense,
                "rrf_weight_sparse": settings.rrf_weight_sparse,
            },
            "runs": runs,
            "deltas": deltas,
            "logit_sweep": sweep_data,
        }

        args.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = args.output_dir / "latest_report.json"
        md_path = args.output_dir / "latest_report.md"
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        md_text = render_report_markdown(report)
        md_path.write_text(md_text, encoding="utf-8")

        print(f"\nReport written: {md_path.as_posix()} and {json_path.as_posix()}")
        print(
            f"Embedding stats: cache_hits={gemini_client.stats.cache_hits}, "
            f"cache_misses={gemini_client.stats.cache_misses}, "
            f"api_calls={gemini_client.stats.api_calls}"
        )
        return 0
    finally:
        sqlite_store.close()


if __name__ == "__main__":
    raise SystemExit(main())
