"""Offline unit tests for retrieval/abstention metrics and cached OfflineJudge."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.db.sqlite_store import SQLiteStore
from src.eval.judge import OfflineJudge
from src.eval.metrics import (
    QueryEvalResult,
    compute_abstention_metrics,
    compute_live_faithfulness,
    compute_mode_deltas,
    expected_term_hit_rate,
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
    summarize_results,
)
from src.models import ClaimVerification, RetrievalHit


def _hit(source: str, text: str = "body") -> RetrievalHit:
    return RetrievalHit(
        chunk_id=f"c-{source}",
        doc_id=f"d-{source}",
        source_file=source,
        doc_title=source,
        section_path=source,
        chunk_index=0,
        chunking_strategy="recursive_header",
        text=text,
        display_text=f"[{source}]\n{text}",
    )


def test_recall_mrr_ndcg_and_term_hits() -> None:
    hits = [
        _hit("distractor.md", "unrelated"),
        _hit("errors-diagnostics/diagnostic-events/azfd0010.md", "AZFD0010 WEBSITE_TIME_ZONE"),
        _hit("functions-scale.md", "Flex Consumption"),
    ]
    expected = ["azfd0010.md", "functions-scale.md"]

    assert math.isclose(recall_at_k(hits, expected, k=1), 0.0)
    assert math.isclose(recall_at_k(hits, expected, k=2), 0.5)
    assert math.isclose(recall_at_k(hits, expected, k=5), 1.0)
    assert math.isclose(mean_reciprocal_rank(hits, expected), 0.5)

    # Ideal DCG for 2 relevant docs in top 5: 1/log2(2) + 1/log2(3)
    # Actual DCG: ranks 2 and 3 -> 1/log2(3) + 1/log2(4)
    idcg = 1.0 + 1.0 / math.log2(3)
    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(4)
    assert math.isclose(ndcg_at_k(hits, expected, k=5), dcg / idcg, rel_tol=1e-9)

    assert math.isclose(expected_term_hit_rate(hits, ["AZFD0010", "MISSING"], k=5), 0.5)
    assert expected_term_hit_rate(hits, [], k=5) is None


def test_abstention_metrics_faithfulness_and_deltas() -> None:
    results = [
        QueryEvalResult(
            "q1", "exact_identifier_lookup", False, False,
            1.0, 1.0, 1.0, 1.0, 1.0, "a.md", 10.0, 0.9,
        ),
        QueryEvalResult(
            "q2", "exact_identifier_lookup", False, True,
            0.5, 0.5, 0.5, 0.5, 0.5, "a.md", 6.0, 0.2,
        ),  # FP
        QueryEvalResult(
            "q3", "out_of_scope_abstention", True, True,
            None, None, None, None, None, "b.md", 5.0, 0.1,
        ),  # TP
        QueryEvalResult(
            "q4", "out_of_scope_abstention", True, False,
            None, None, None, None, None, "b.md", 8.5, 0.6,
        ),  # FN
    ]
    abs_m = compute_abstention_metrics(results)
    assert (abs_m["tp"], abs_m["fp"], abs_m["fn"], abs_m["tn"]) == (1, 1, 1, 1)
    assert math.isclose(abs_m["precision"], 0.5)
    assert math.isclose(abs_m["recall"], 0.5)
    assert math.isclose(abs_m["false_abstention_rate"], 0.5)
    assert (abs_m["oos_tp"], abs_m["oos_total"]) == (1, 2)
    assert math.isclose(abs_m["oos_recall"], 0.5)

    claims = [
        ClaimVerification(claim_text="c1", status="verified"),
        ClaimVerification(claim_text="c2", status="unsupported"),
    ]
    assert math.isclose(compute_live_faithfulness(claims), 0.5)

    hyb = summarize_results(results)
    dense = summarize_results(
        [
            QueryEvalResult(
                "q1", "exact_identifier_lookup", False, False,
                0.5, 0.5, 0.5, 0.5, 0.5, "a.md", None, None,
            ),
            QueryEvalResult(
                "q2", "exact_identifier_lookup", False, False,
                0.0, 0.5, 0.25, 0.0, 0.0, "a.md", None, None,
            ),
        ]
    )
    deltas = compute_mode_deltas(hyb, dense)
    assert math.isclose(deltas["exact_identifier_lookup"]["recall_at_5"], 0.5)


def test_offline_judge_caches_verdict_in_sqlite(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "state.db")
    mock_genai = MagicMock()
    mock_genai.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "answer_correctness": 1,
                "completeness": 0.5,
                "rationale": "Accurate but omits Windows fallback.",
            }
        )
    )

    judge1 = OfflineJudge(
        api_key="fake",
        sqlite_store=store,
        min_interval_sec=0.0,
        genai_client=mock_genai,
    )
    v1 = judge1.grade("What is AZFD0010?", "Golden", "Candidate")
    assert v1.cached is False
    assert v1.answer_correctness == 1.0
    assert v1.completeness == 0.5
    assert judge1.api_calls == 1

    # Second identical call with api_key="" MUST hit eval_cache with 0 API calls
    judge2 = OfflineJudge(api_key="", sqlite_store=store, min_interval_sec=0.0)
    v2 = judge2.grade("What is AZFD0010?", "Golden", "Candidate")
    assert v2.cached is True
    assert v2.answer_correctness == 1.0
    assert v2.completeness == 0.5
    assert judge2.api_calls == 0
    assert judge2.cache_hits == 1
    store.close()
