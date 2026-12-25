"""Deterministic retrieval, abstention, faithfulness, and category evaluation metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.models import ClaimVerification, RetrievalHit


@dataclass
class QueryEvalResult:
    """Single golden QA evaluation record for one (strategy, mode) run."""

    qa_id: str
    category: str
    should_abstain: bool
    abstained: bool
    recall_at_5: float | None
    recall_at_10: float | None
    mrr: float | None
    ndcg_at_5: float | None
    term_hit_rate: float | None
    top_source: str | None
    top_rerank_logit: float | None
    top_rerank_prob: float | None
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    verify_ms: float = 0.0
    live_faithfulness: float | None = None
    answer_correctness: float | None = None
    completeness: float | None = None


def _norm_source(source: str) -> str:
    return source.replace("\\", "/").strip().lower()


def _hit_matches_source(hit: RetrievalHit, expected_set: set[str]) -> bool:
    src = _norm_source(hit.source_file)
    if src in expected_set:
        return True
    basename = src.rsplit("/", 1)[-1]
    return basename in expected_set


def recall_at_k(
    hits: Sequence[RetrievalHit],
    expected_sources: Sequence[str],
    k: int,
) -> float:
    """Fraction of unique expected_sources appearing within top-k hits."""
    if not expected_sources:
        return 0.0
    expected = {_norm_source(s) for s in expected_sources}
    matched: set[str] = set()
    for hit in hits[:k]:
        src = _norm_source(hit.source_file)
        base = src.rsplit("/", 1)[-1]
        if src in expected:
            matched.add(src)
        elif base in expected:
            matched.add(base)
    return len(matched) / len(expected)


def mean_reciprocal_rank(
    hits: Sequence[RetrievalHit],
    expected_sources: Sequence[str],
) -> float:
    """Reciprocal rank (1-indexed) of the first hit matching any expected source."""
    if not expected_sources:
        return 0.0
    expected = {_norm_source(s) for s in expected_sources}
    for rank, hit in enumerate(hits, start=1):
        if _hit_matches_source(hit, expected):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    hits: Sequence[RetrievalHit],
    expected_sources: Sequence[str],
    k: int = 5,
) -> float:
    """Binary-relevance NDCG@k computed against unique expected sources (deduped per source)."""
    if not expected_sources or k <= 0:
        return 0.0
    expected = {_norm_source(s) for s in expected_sources}
    seen_matched: set[str] = set()
    dcg = 0.0
    for rank, hit in enumerate(hits[:k], start=1):
        src = _norm_source(hit.source_file)
        base = src.rsplit("/", 1)[-1]
        key = src if src in expected else (base if base in expected else None)
        if key is not None and key not in seen_matched:
            seen_matched.add(key)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def expected_term_hit_rate(
    hits: Sequence[RetrievalHit],
    expected_terms: Sequence[str],
    k: int = 5,
) -> float | None:
    """Fraction of expected_terms present anywhere in the top-k hit texts."""
    if not expected_terms:
        return None
    combined = "\n".join((h.display_text or h.text) for h in hits[:k]).lower()
    matched = sum(1 for term in expected_terms if term.lower() in combined)
    return matched / len(expected_terms)


def compute_live_faithfulness(claim_verifications: Sequence[ClaimVerification]) -> float | None:
    """Mean verified_claims / total_claims for an answer (None if no claims)."""
    if not claim_verifications:
        return None
    verified = sum(1 for c in claim_verifications if c.status == "verified")
    return verified / len(claim_verifications)


def compute_abstention_metrics(results: Sequence[QueryEvalResult]) -> dict[str, float | int]:
    """Compute Abstention Precision, Recall, and False-Abstention Rate.

    - TP: should_abstain=True and abstained=True
    - FP: should_abstain=False and abstained=True (false abstention on answerable question)
    - FN: should_abstain=True and abstained=False (missed abstention)
    - TN: should_abstain=False and abstained=False
    """
    tp = fp = fn = tn = 0
    for r in results:
        if r.should_abstain and r.abstained:
            tp += 1
        elif not r.should_abstain and r.abstained:
            fp += 1
        elif r.should_abstain and not r.abstained:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    answerable_total = fp + tn
    false_abstention_rate = fp / answerable_total if answerable_total > 0 else 0.0

    # Pure retrieval-gate metric: out_of_scope_abstention only (excludes ambiguous_or_partial)
    oos_items = [r for r in results if r.category == "out_of_scope_abstention"]
    oos_tp = sum(1 for r in oos_items if r.abstained)
    oos_total = len(oos_items)
    oos_recall = oos_tp / oos_total if oos_total > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "false_abstention_rate": round(false_abstention_rate, 4),
        "oos_tp": oos_tp,
        "oos_total": oos_total,
        "oos_recall": round(oos_recall, 4),
    }


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


def summarize_results(results: Sequence[QueryEvalResult]) -> dict[str, Any]:
    """Aggregate overall, abstention, latency, and per-category metrics for one run."""
    answerable = [r for r in results if not r.should_abstain and r.recall_at_5 is not None]
    by_cat: dict[str, list[QueryEvalResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)

    category_breakdown: dict[str, dict[str, Any]] = {}
    for cat, items in sorted(by_cat.items()):
        ret_items = [i for i in items if not i.should_abstain and i.recall_at_5 is not None]
        cat_abs = compute_abstention_metrics(items)
        category_breakdown[cat] = {
            "count": len(items),
            "recall_at_5": _mean_or_none([i.recall_at_5 for i in ret_items]),
            "recall_at_10": _mean_or_none([i.recall_at_10 for i in ret_items]),
            "mrr": _mean_or_none([i.mrr for i in ret_items]),
            "ndcg_at_5": _mean_or_none([i.ndcg_at_5 for i in ret_items]),
            "term_hit_rate": _mean_or_none([i.term_hit_rate for i in ret_items]),
            "abstained_count": sum(1 for i in items if i.abstained),
            "abstention_recall": (
                cat_abs["recall"] if any(i.should_abstain for i in items) else None
            ),
        }

    return {
        "total_queries": len(results),
        "answerable_queries": len(answerable),
        "recall_at_5": _mean_or_none([r.recall_at_5 for r in answerable]),
        "recall_at_10": _mean_or_none([r.recall_at_10 for r in answerable]),
        "mrr": _mean_or_none([r.mrr for r in answerable]),
        "ndcg_at_5": _mean_or_none([r.ndcg_at_5 for r in answerable]),
        "term_hit_rate": _mean_or_none([r.term_hit_rate for r in answerable]),
        "live_faithfulness": _mean_or_none([r.live_faithfulness for r in results]),
        "answer_correctness": _mean_or_none([r.answer_correctness for r in results]),
        "completeness": _mean_or_none([r.completeness for r in results]),
        "abstention": compute_abstention_metrics(results),
        "latency_ms": {
            "retrieve_mean": _mean_or_none([r.retrieve_ms for r in results]) or 0.0,
            "rerank_mean": _mean_or_none([r.rerank_ms for r in results]) or 0.0,
            "llm_mean": _mean_or_none([r.llm_ms for r in results]) or 0.0,
            "verify_mean": _mean_or_none([r.verify_ms for r in results]) or 0.0,
        },
        "categories": category_breakdown,
    }


def compute_mode_deltas(
    hybrid_summary: dict[str, Any],
    dense_summary: dict[str, Any],
    categories: Sequence[str] = ("exact_identifier_lookup", "plan_pivot_disambiguation"),
) -> dict[str, dict[str, float | None]]:
    """Compute hybrid_reranked - dense_only deltas for overall and target categories."""
    def _diff(a: float | None, b: float | None) -> float | None:
        if a is None or b is None:
            return None
        return round(a - b, 4)

    deltas: dict[str, dict[str, float | None]] = {
        "overall": {
            "recall_at_5": _diff(
                hybrid_summary.get("recall_at_5"), dense_summary.get("recall_at_5")
            ),
            "mrr": _diff(hybrid_summary.get("mrr"), dense_summary.get("mrr")),
            "ndcg_at_5": _diff(hybrid_summary.get("ndcg_at_5"), dense_summary.get("ndcg_at_5")),
        }
    }
    for cat in categories:
        hc = (hybrid_summary.get("categories") or {}).get(cat) or {}
        dc = (dense_summary.get("categories") or {}).get(cat) or {}
        deltas[cat] = {
            "recall_at_5": _diff(hc.get("recall_at_5"), dc.get("recall_at_5")),
            "mrr": _diff(hc.get("mrr"), dc.get("mrr")),
            "ndcg_at_5": _diff(hc.get("ndcg_at_5"), dc.get("ndcg_at_5")),
        }
    return deltas
