# Hybrid-Search RAG Over Azure Functions Docs

Production-style Retrieval-Augmented Generation pipeline over a pinned 24-file subset of Microsoft's Azure Functions docs (`MicrosoftDocs/azure-docs`), plus ad-hoc `.md`, `.txt`, `.html`, and `.pdf` uploads — built for **$0.00** with open-source components and Google AI Studio's Free Tier.

| Term Hit@5 (`hybrid`) | Out-of-Scope Blocked | False Abstentions | End-to-End Test Suite | Infra Cost |
| :---: | :---: | :---: | :---: | :---: |
| **1.0000** | **4 / 4** (0 LLM calls) | **0.0000** | **45 / 45** offline | **$0.00** |

> Built around real production concerns: unified dense + BM25 storage in Qdrant (no index drift), pre-LLM abstention against pretraining leaks, local CPU NLI citation verification, and deterministic confidence scoring.

---

## Benchmark Results (`recursive_header`, 30 Golden Q&As)

Run via `python3 -m src.eval.run_eval --strategies recursive_header --logit-sweep --skip-judge` (`cross-encoder/ettin-reranker-32m-v1`, `logit_shift=7.58`, `ABSTENTION_THRESHOLD=0.35`, see [`data/eval/reports/latest_report.md`](data/eval/reports/latest_report.md)).

| Mode | Recall@5 | MRR | NDCG@5 | Term Hit@5 | OOS Abstention | False Abstention | Latency (Ret / Rerank) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_only` | 0.9467 | **0.9533** | **0.9111** | 0.9533 | 0/4 | 0.0000 | 2.9 ms / — |
| `sparse_only` | 0.8867 | 0.9000 | 0.8501 | 0.7933 | 0/4 | 0.0000 | 2.7 ms / — |
| `hybrid` (RRF) | 0.9467 | 0.9333 | 0.8972 | **1.0000** | 0/4 | 0.0000 | 6.0 ms / — |
| `hybrid_reranked` | 0.9467 | 0.9200 | 0.8928 | 0.9333 | **4/4** | **0.0000** | 11.4 ms / 795.7 ms |

- **Zero logit overlap:** All 4 pretraining-contamination traps (Cosmos DB RU/s, AKS HPA, Azure OpenAI semantic cache, Azure SQL failover groups) scored **4.62–6.65** raw `ettin` logit vs **7.28–12.56** for all 25 answerable queries (midpoint `6.9642` → `prob ≈ 0.35`).
- **Category lift:** `hybrid` outperformed `dense_only` on `recent_2026_grounding` (**MRR 1.0000 vs 0.8333**) and `plan_pivot_disambiguation` (**MRR 0.9000 vs 0.8667**).
- **Eval notes:** `hybrid_reranked` trades a small MRR dip (~0.03) for clean pre-LLM abstention (and caps candidate depth at `top_n=5`). `OOS Abstention` tracks the 4 out-of-scope traps separately from `qa_030` (Flex pricing — an LLM-level honesty check after stripping its `[!INCLUDE]` billing table).

---

## Production Bugs Caught & Fixed

1. **Deduplication false positives (`+145` chunks restored):** Sibling chunks sharing a long `[doc_title > h1]` breadcrumb tripped cosine `> 0.95` and dropped distinct content (including `azfd0010.md`'s resolution steps). Scoping cosine dedup cross-document only (keeping exact `content_hash` everywhere) restored 1,256 Qdrant points (104 real duplicates still skipped) and took `AZFD0010` to **5/5 verified**.
2. **Shifted reranker logits:** `ettin-reranker-32m-v1` emits positive-shifted `Identity()` logits, so plain `sigmoid(z)` saturated at `0.99+` even on Cosmos DB. Calibrating `sigmoid(z - 7.58)` restored **4/4** pre-LLM abstention with **0** false abstentions.
3. **Multi-bullet NLI false contradictions:** Long bulleted chunks let unrelated negative bullets (`Triggers`/`Regions`) contradict valid `Deployments` claims. Markdown-only stripping + header/pivot-preserving bullet windowing + overlap filtering flipped Query B from `contradicted` → **`verified` (`e=0.9799`)**.
4. **Latency & `503` retry stalls:** Moving cold model loading out of stage timers and adding a 30s timeout with capped `503` failover to `gemini-3.5-flash-lite` dropped Query A end-to-end latency from **277s → 5.1s**.

---

## Architecture

```mermaid
flowchart LR
    Docs["Azure Functions Docs<br/>(24 .md) + Uploads"] --> Ingest["DocFX Normalizer<br/>+ Header Chunking & Dedup"]
    Ingest --> Store[("Qdrant (Dense + BM25)<br/>+ SQLite Cache")]
    Q["User Query"] --> Ret["Hybrid Retrieval + RRF<br/>+ ettin-reranker-32m-v1"]
    Store --> Ret
    Ret --> Gate{"Prob >= 0.35?"}
    Gate -- "No" --> Abstain["Structured Abstention<br/>(0 LLM calls)"]
    Gate -- "Yes" --> Gen["Gemini 4 Hydrogen<br/>(fallback: 3.5 Flash-Lite)"]
    Gen --> NLI["Local NLI Verifier<br/>(nli-deberta-v3-small)"]
    NLI --> UI["FastAPI + React Dashboard"]
```

- **Storage & Caching:** Single Qdrant collection (`dense` 768-d L2-normalized cosine + `Qdrant/bm25` with `Modifier.IDF`) and SQLite for metadata, provenance, and embedding/eval caches.
- **Ingestion:** DocFX Markdown normalizer (**0 leaks** across all 24 real files — frontmatter, `[!INCLUDE]`, `:::zone pivot`, tabs, callouts, images, code refs), plus `beautifulsoup4` (`.html`) and `pypdf` (`.pdf`; no AGPL dependencies).
- **Models:** `gemini-embedding-001`, `gemini-4-hydrogen` / `gemini-3.5-flash-lite`, `cross-encoder/ettin-reranker-32m-v1`, `cross-encoder/nli-deberta-v3-small` (CPU).
- **Stack:** Python 3.12 · FastAPI · Qdrant · SQLite · React + Vite + TypeScript + Tailwind CSS · Docker Compose.

---

## Quick Start

```bash
cp .env.example .env                        # Add your free Google AI Studio GEMINI_API_KEY
python3 scripts/fetch_corpus.py             # Fetch pinned 24-file corpus (commit 956e09257edd)
docker compose up -d qdrant
python3 scripts/seed.py --strategy recursive_header   # Idempotent; caches embeddings in data/state.db
docker compose up --build -d                # Launch qdrant + api + frontend
```

- **Dashboard:** `http://localhost:5173` (side-by-side `hybrid_reranked` vs `dense_only`, citation chips, chunk drawer, ingest UI, eval viewer)
- **OpenAPI Docs:** `http://localhost:8000/docs` · **Qdrant:** `http://localhost:6333`

```bash
GEMINI_API_KEY="" pytest -v && ruff check .                                          # 45 zero-quota tests
python3 -m src.eval.run_eval --strategies recursive_header --logit-sweep --skip-judge # Retrieval ablation
```

---

## Attribution & Privacy

- **Corpus:** `MicrosoftDocs/azure-docs` (`articles/azure-functions/`, commit `956e09257edd7e4c36b41555c84acf2f54fdc687`) — documentation prose is **CC-BY-4.0**, code samples are **MIT**. See [`data/NOTICE.md`](data/NOTICE.md) and [`data/corpus_manifest.json`](data/corpus_manifest.json) for full attribution, SHA-256 hashes, and DocFX modification disclosures. Raw docs are gitignored and reproduced via `scripts/fetch_corpus.py`.
- **Privacy & Disclaimer:** Google AI Studio's Free Tier permits data use to improve Google's products — upload public or synthetic files only. Independent portfolio project; not affiliated with or endorsed by Microsoft Corporation.
