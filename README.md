# Hybrid-Search RAG Over Azure Functions Docs ($0 / Open-Source Edition)

A production-grade Retrieval-Augmented Generation (RAG) pipeline over a **pinned 24-file subset of Microsoft's Azure Functions documentation** (`MicrosoftDocs/azure-docs`, `articles/azure-functions/`) plus ad-hoc `.md`, `.txt`, `.html`, and `.pdf` uploads.

- **Budget:** **$0.00 total cost** — Google AI Studio Free Tier for embeddings/generation, Apache-2.0 / MIT / open-source software everywhere else (zero paid SDKs, zero AGPL dependencies).
- **Single source of truth:** Dense (`768`-d L2-normalized cosine) + sparse (`Qdrant/bm25`, `Modifier.IDF`) vectors stored inside a single Qdrant collection, with SQLite managing metadata, provenance, and embedding/eval caches.
- **Grounded & verified:** Pre-LLM reranker abstention gate + inline bracketed citations (`[1]`, `[2]`) verified locally on CPU via `cross-encoder/nli-deberta-v3-small` + deterministic composite confidence scoring.

---

## Measured Benchmark Results (`recursive_header`, 30 Golden Q&As)

Generated via `.venv/bin/python -m src.eval.run_eval --strategies recursive_header --logit-sweep --skip-judge` (`cross-encoder/ettin-reranker-32m-v1`, `logit_shift=7.58`, `ABSTENTION_THRESHOLD=0.35`, see [latest_report.md](data/eval/reports/latest_report.md)):

| Strategy | Mode | Recall@5 | Recall@10 | MRR | NDCG@5 | Term Hit@5 | OOS Abs | Abs Prec | Abs Rec | False Abs | Retrieve ms | Rerank ms |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `recursive_header` | `dense_only` | 0.9467 | 0.9667 | 0.9533 | 0.9111 | 0.9533 | 0/4 (0.00) | 0.0000 | 0.0000 | 0.0000 | 2.9 | 0.0 |
| `recursive_header` | `sparse_only` | 0.8867 | 0.9067 | 0.9000 | 0.8501 | 0.7933 | 0/4 (0.00) | 0.0000 | 0.0000 | 0.0000 | 2.7 | 0.0 |
| `recursive_header` | `hybrid` | 0.9467 | 0.9667 | 0.9333 | 0.8972 | **1.0000** | 0/4 (0.00) | 0.0000 | 0.0000 | 0.0000 | 6.0 | 0.0 |
| `recursive_header` | `hybrid_reranked` | 0.9467 | 0.9467 | 0.9200 | 0.8928 | 0.9333 | **4/4 (1.00)** | **1.0000** | 0.8000 | **0.0000** | 11.4 | 795.7 |

**Key findings from the 30-query logit sweep:**
- **Zero overlap** between all 4 `out_of_scope_abstention` traps (`4.62–6.65` raw `ettin` logit) and all 25 answerable questions (`7.28–12.56`). Midpoint = `6.9642` (`shift=7.58` maps it to `prob≈0.35`).
- `hybrid` hit **1.0000 Term Hit@5** and beat `dense_only` on `recent_2026_grounding` (MRR `1.0000` vs `0.8333`) and `plan_pivot_disambiguation` (MRR `0.9000` vs `0.8667`).
- `hybrid_reranked` blocked **4/4** pretraining-contamination traps (Cosmos DB RU/s, AKS HPA, Azure OpenAI semantic cache, Azure SQL failover groups) with **0.0000 false abstentions** and **0 LLM calls**.

> **Notes:** `OOS Abs` measures pure pre-LLM retrieval-gate recall on `out_of_scope_abstention` only (4 queries), separate from `ambiguous_or_partial` (`qa_030` Flex dollar pricing, an LLM-level honesty check because its billing `[!INCLUDE]` table was stripped).

---

## Architecture

```mermaid
flowchart LR
    U["User / Dashboard (React + Vite + Tailwind)"] -->|"/v1/*"| API["FastAPI Service (lifespan pre-load)"]
    API --> ENG["Retrieval Engine (dense + BM25 + RRF)"]
    ENG --> QD[("Qdrant (dense 768 + bm25)")]
    ENG --> RR["CrossEncoder Reranker (ettin-reranker-32m-v1)"]
    RR -->|"prob below 0.35 (z - 7.58)"| ABS["Structured Abstention (0 LLM calls)"]
    RR -->|"prob 0.35 or higher"| SYN["Gemini Synthesizer (gemini-4-hydrogen)"]
    SYN --> VER["Local NLI Verifier (nli-deberta-v3-small)"]
    VER --> CONF["Deterministic Confidence + Citation Chips"]
    CONF --> U

    FETCH["scripts/fetch_corpus.py"] --> RAW["24 Pinned DocFX .md"]
    RAW --> ING["Normalize -> Chunk -> Dedup"]
    ING --> EMB["gemini-embedding-001 (768-d L2-norm)"]
    EMB --> SQ[("SQLite (manifest + caches)")]
    ING --> QD
```

### Real Bugs Caught & Fixed During Live Testing
1. **In-doc dedup false positives:** Same-document sibling chunks sharing a long `[doc_title > h1]` breadcrumb scored `cosine > 0.95` and dropped **145** distinct chunks (including `azfd0010.md`'s *How to resolve* section). Switching cosine dedup to cross-document only (keeping exact `content_hash` everywhere) restored all 145 chunks (**1,256 Qdrant points**, 104 real duplicates skipped) and brought `AZFD0010` to **5/5 `verified`**.
2. **`ettin-reranker-32m-v1` positive logit shift:** Raw `Identity()` logits sit around `4.6–6.7` (out-of-scope) vs `7.3–12.6` (in-scope), so unshifted `sigmoid(z)` saturated at `0.99+` even on Cosmos DB. Calibrating `sigmoid(z - 7.58)` restored clean **4/4** pre-LLM abstention with **0** false abstentions.
3. **Windowed NLI premise matching:** Long multi-bullet chunks let unrelated negative bullets (`Triggers`/`Regions`) falsely contradict supported claims (`Deployments`). Adding markdown-only stripping + header/pivot-preserving bullet windowing + relative overlap filtering fixed Query B (`contradicted` → **`verified`**, `e=0.9799`).
4. **Latency & `503` stalls:** Moving cold HF model loading out of stage timers and adding a 30s `HttpOptions` timeout + capped `503` retry with fallback to `gemini-3.5-flash-lite` cut Query A end-to-end latency from `277s` → **`5.1s`**.

---

## Quick Start

### 1. Configure Environment
```bash
cp .env.example .env
# Add your Google AI Studio Free Tier key as GEMINI_API_KEY
```

### 2. Fetch the Pinned Corpus & Seed Qdrant
```bash
# Reproduces the exact pinned 24-file MicrosoftDocs/azure-docs subset (commit 956e09257edd)
python3 scripts/fetch_corpus.py

# Start Qdrant (or full stack in step 3)
docker compose up -d qdrant

# Seed with recursive_header (idempotent; caches every embedding in data/state.db)
python3 scripts/seed.py --strategy recursive_header
```

### 3. Run the Full Stack with Docker Compose
```bash
docker compose up --build -d
```
- **Dashboard:** http://localhost:5173 (proxies `/v1` → `api:8000`)
- **API & OpenAPI docs:** http://localhost:8000/docs
- **Qdrant:** http://localhost:6333

### 4. Run Tests, Lint & Evaluation
```bash
# Zero-quota unit tests (45 tests, GEMINI_API_KEY unset)
GEMINI_API_KEY="" pytest -v
ruff check .

# Zero-LLM retrieval ablation & logit sweep (uses cached query embeddings)
python3 -m src.eval.run_eval --strategies recursive_header --logit-sweep --skip-judge
```

### Free-Tier Embedding Quota Estimates (optional additional strategies)
- `recursive_header` (already seeded): **1,256** indexed points, **1,388** cached embeddings.
- `fixed` (`1200/200`): ~**775** chunks (~255K tokens, ~39 batches — fits in 1 day of 1,000/day Free Tier).
- `semantic` (sentence-drop): ~**5,708** sentence embeds + ~**659** chunk embeds ≈ **6,367** total texts (use `EMBEDDING_PROVIDER=local` to avoid multi-day Free Tier pacing).

---

## Corpus Attribution & Licensing

- **Source:** [MicrosoftDocs/azure-docs](https://github.com/MicrosoftDocs/azure-docs) (`articles/azure-functions/`), published on [Microsoft Learn](https://learn.microsoft.com/en-us/azure/azure-functions/), pinned at commit **`956e09257edd7e4c36b41555c84acf2f54fdc687`**.
- **Licenses:** Documentation prose is **CC-BY-4.0**; code samples are **MIT License**. Full auto-generated attribution, SHA-256 manifest, and modification disclosure live in [data/NOTICE.md](data/NOTICE.md) and [data/corpus_manifest.json](data/corpus_manifest.json).
- **Privacy note:** Because Google AI Studio's Free Tier allows data use to improve Google's products, only public docs or synthetic files should ever be uploaded via `/v1/ingest`.
- **Disclaimer:** Independent portfolio project. Not affiliated with, sponsored by, or endorsed by Microsoft Corporation.

---

## Verification Checklist
- [x] $0.00 spend — no OpenAI/Anthropic/Cohere SDKs and no AGPL packages (`PyMuPDF`/`fitz`)
- [x] All unit tests pass with `GEMINI_API_KEY=""` (mocked external calls)
- [x] `data/raw/azure-functions/` is gitignored; `scripts/fetch_corpus.py && scripts/seed.py` reproduces the pinned 24-file corpus
- [x] CC-BY-4.0 / MIT attribution, pinned commit SHA, modification disclosure, and non-endorsement notice in `data/NOTICE.md`, `/v1/health`, `README.md`, and dashboard footer
- [x] DocFX normalization tests cover YAML frontmatter, `[!INCLUDE]`, `:::zone pivot`, `:::image`, `:::code`, tabs, and callouts (0 leaks across all 24 real files)
- [x] Atomic document delete removes points from Qdrant and row from SQLite
- [x] Pre-LLM abstention gate blocks **4/4** out-of-scope traps (`0.0000` false abstentions, `0` LLM calls)
