# Evaluation Report — Hybrid-Search RAG Over Azure Functions Docs

- **Generated (UTC):** `2026-12-25T07:15:22+00:00`
- **Golden QA Count:** `30`
- **Judge Enabled:** `False`
- **Reranker Model:** `cross-encoder/ettin-reranker-32m-v1` (logit shift: `7.58`)
- **Abstention Threshold (prob):** `0.35`

## Overall Retrieval & Abstention Ablation

| Strategy | Mode | Recall@5 | Recall@10 | MRR | NDCG@5 | Term Hit@5 | OOS Abs | Abs Prec | Abs Rec | False Abs | Retrieve ms | Rerank ms |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `recursive_header` | `dense_only` | 0.9467 | 0.9667 | 0.9533 | 0.9111 | 0.9533 | 0/4 (0.00) | 0.0000 | 0.0000 | 0.0000 | 2.9 | 0.0 |
| `recursive_header` | `sparse_only` | 0.8867 | 0.9067 | 0.9000 | 0.8501 | 0.7933 | 0/4 (0.00) | 0.0000 | 0.0000 | 0.0000 | 2.7 | 0.0 |
| `recursive_header` | `hybrid` | 0.9467 | 0.9667 | 0.9333 | 0.8972 | 1.0000 | 0/4 (0.00) | 0.0000 | 0.0000 | 0.0000 | 6.0 | 0.0 |
| `recursive_header` | `hybrid_reranked` | 0.9467 | 0.9467 | 0.9200 | 0.8928 | 0.9333 | 4/4 (1.00) | 1.0000 | 0.8000 | 0.0000 | 11.4 | 795.7 |

> **Notes:**
> - `OOS Abs` measures pure pre-LLM retrieval-gate recall on `out_of_scope_abstention` only (4 queries), separate from `ambiguous_or_partial` (`qa_030` Flex dollar pricing, which is an LLM-level honesty check because its billing `[!INCLUDE]` table was stripped).
> - For `hybrid_reranked`, live serving caps output at `rerank_top_n=5`; in `--skip-judge` eval, `Recall@10` evaluates the top 10 reranked candidates from the top-20 fused pool.

## `hybrid_reranked` vs `dense_only` Deltas

| Strategy | Scope | Δ Recall@5 | Δ MRR | Δ NDCG@5 |
| :--- | :--- | ---: | ---: | ---: |
| `recursive_header` | `overall` | +0.0000 | -0.0333 | -0.0183 |
| `recursive_header` | `exact_identifier_lookup` | +0.0000 | +0.0000 | +0.0000 |
| `recursive_header` | `plan_pivot_disambiguation` | +0.0000 | -0.1667 | -0.1214 |

## Per-Category Breakdown (by Strategy & Mode)

### `recursive_header` / `dense_only`

| Category | N | Recall@5 | Recall@10 | MRR | NDCG@5 | Term Hit@5 | Abstained |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ambiguous_or_partial` | 2 | 1.0000 | 1.0000 | 1.0000 | 0.9197 | 1.0000 | 0 |
| `exact_identifier_lookup` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `multi_hop` | 5 | 0.7333 | 0.8333 | 1.0000 | 0.7455 | 0.8333 | 0 |
| `out_of_scope_abstention` | 4 | — | — | — | — | — | 0 |
| `plan_pivot_disambiguation` | 5 | 1.0000 | 1.0000 | 0.8667 | 0.9000 | 0.9333 | 0 |
| `recent_2026_grounding` | 3 | 1.0000 | 1.0000 | 0.8333 | 0.8770 | 1.0000 | 0 |
| `semantic_paraphrase` | 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |

### `recursive_header` / `sparse_only`

| Category | N | Recall@5 | Recall@10 | MRR | NDCG@5 | Term Hit@5 | Abstained |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ambiguous_or_partial` | 2 | 1.0000 | 1.0000 | 1.0000 | 0.8503 | 1.0000 | 0 |
| `exact_identifier_lookup` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9167 | 0 |
| `multi_hop` | 5 | 0.6333 | 0.7333 | 0.9000 | 0.6528 | 0.7333 | 0 |
| `out_of_scope_abstention` | 4 | — | — | — | — | — | 0 |
| `plan_pivot_disambiguation` | 5 | 1.0000 | 1.0000 | 0.8000 | 0.8278 | 1.0000 | 0 |
| `recent_2026_grounding` | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `semantic_paraphrase` | 5 | 0.8000 | 0.8000 | 0.8000 | 0.8000 | 0.3333 | 0 |

### `recursive_header` / `hybrid`

| Category | N | Recall@5 | Recall@10 | MRR | NDCG@5 | Term Hit@5 | Abstained |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ambiguous_or_partial` | 2 | 1.0000 | 1.0000 | 1.0000 | 0.9197 | 1.0000 | 0 |
| `exact_identifier_lookup` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `multi_hop` | 5 | 0.7333 | 0.8333 | 1.0000 | 0.7496 | 1.0000 | 0 |
| `out_of_scope_abstention` | 4 | — | — | — | — | — | 0 |
| `plan_pivot_disambiguation` | 5 | 1.0000 | 1.0000 | 0.9000 | 0.9262 | 1.0000 | 0 |
| `recent_2026_grounding` | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `semantic_paraphrase` | 5 | 1.0000 | 1.0000 | 0.7667 | 0.8262 | 1.0000 | 0 |

### `recursive_header` / `hybrid_reranked`

| Category | N | Recall@5 | Recall@10 | MRR | NDCG@5 | Term Hit@5 | Abstained |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ambiguous_or_partial` | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `exact_identifier_lookup` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `multi_hop` | 5 | 0.7333 | 0.7333 | 1.0000 | 0.7594 | 1.0000 | 0 |
| `out_of_scope_abstention` | 4 | — | — | — | — | — | 4 |
| `plan_pivot_disambiguation` | 5 | 1.0000 | 1.0000 | 0.7000 | 0.7786 | 0.9333 | 0 |
| `recent_2026_grounding` | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `semantic_paraphrase` | 5 | 1.0000 | 1.0000 | 0.9000 | 0.9262 | 0.7333 | 0 |

## Logit Sweep Summary (`hybrid_reranked`)

- **Min answerable logit:** `7.275`
- **Max `out_of_scope_abstention` logit:** `6.6535`
- **Max all `should_abstain=true` logit:** `8.3771`
- **Overlap detected (OOS >= answerable):** `False`
- **Suggested midpoint logit:** `6.9642`
