# SPEC.md — Hybrid-Search RAG Pipeline Over Azure Functions Docs ($0 / Open-Source Edition)

## 1. Project Overview
Build a production-grade Retrieval-Augmented Generation (RAG) system that ingests a **pinned 24-file subset of Microsoft's open-source Azure Functions documentation** (`MicrosoftDocs/azure-docs`, `articles/azure-functions/`) — plus ad-hoc Markdown, TXT, HTML, and PDF uploads — indexes chunks using **both dense semantic embeddings and sparse BM25 vectors** inside a single Qdrant instance, fuses and reranks candidates, generates grounded answers with bracketed inline citations (`[1]`, `[2]`), verifies every citation locally via NLI, and abstains cleanly when evidence is insufficient.

**Budget Mandate:** **$0.00 total cost.** No paid APIs, no credit-card-gated services, no AGPL dependencies. External API calls must stay within Google AI Studio's Free Tier; all reranking, citation verification, storage, parsing, API serving, and UI run locally via open-source software.

**Privacy Rule:** Because Google AI Studio's Free Tier permits data use to improve Google's products, the seed corpus uses public CC-BY-4.0 / MIT documentation only. Any ad-hoc files uploaded via `/v1/ingest` must be synthetic or public — never real confidential or personal data.

---

## 2. Core Architecture Principles (Non-Negotiables)
1. **Strict Layer Separation:** Keep deterministic retrieval math, ML scoring, LLM synthesis, and verification strictly isolated across modules (`ingestion/`, `retrieval/`, `generation/`, `eval/`, `api/`). Do not mix LLM calls inside deterministic scoring or ranking functions.
2. **Single Source of Truth (No Index Drift):** Store BOTH dense and sparse BM25 vectors inside the same Qdrant collection. Do NOT use in-memory `rank_bm25`. Maintain document metadata, content hashes, provenance, and an embedding cache in SQLite.
3. **Zero Wasted Quota:** Cache every embedding in SQLite keyed by `(model, output_dim, task_type, sha256(text))`. Re-indexing or switching RRF weights must not re-embed unchanged text.
4. **Live Verification != Offline Eval:** Use the local CPU NLI cross-encoder for live `/v1/ask` citation verification (zero API cost, low latency). Reserve Gemini LLM-as-judge strictly for offline evaluation in `eval/`.
5. **Pre-Generation Abstention:** Gate the generator LLM behind a calibrated reranker confidence threshold. If the best chunk fails the threshold, return a structured abstention response *without* calling the generator LLM — preventing pretraining-memory leaks on out-of-scope Azure questions.
6. **Self-Contained Breadcrumbs & Pivot Scope:** Prepend `[doc_title > h1 > h2 > h3]` (plus `| pivot: <scope>` when inside a DocFX zone) to every chunk before embedding so chunks retain document and plan context when retrieved in isolation.
7. **Manual Normalization for MRL Embeddings:** `gemini-embedding-001` does NOT automatically L2-normalize outputs when `output_dimensionality < 3072`. Always L2-normalize 768-d vectors in code before storing or computing cosine similarity.
8. **End-to-End Provenance & Attribution:** Preserve `source_repo`, `commit_sha`, `source_url`, `ms_date`, and `license` (`CC-BY-4.0 (docs) / MIT (code samples)`) from `data/corpus_manifest.json` through Qdrant payloads, API responses, and the dashboard footer.

---

## 3. Tech Stack (December 2026)

| Component | Package / Model / Image | License / Tier | Configuration Notes |
| :--- | :--- | :--- | :--- |
| **Runtime** | Python 3.12+ (3.11+ compatible) | PSF | Manage with `uv` or `venv` + `pyproject.toml` |
| **GenAI SDK** | `google-genai` (`>=3.12.0`) | Apache-2.0 | Uses `v1` API and `httpx2` by default; `from google import genai` |
| **Primary LLM** | `gemini-4-hydrogen` | Gemini Free Tier | 1M unified context; set `thinking_level="low"` or `"medium"` (`minimal` is rejected); implicit caching only (no explicit `cachedContents`) |
| **Fallback / Judge LLM** | `gemini-3.5-flash-lite` | Gemini Free Tier | Used automatically on quota fallback and for offline `eval/` judging |
| **Embeddings** | `gemini-embedding-001` | Gemini Free Tier | `output_dimensionality=768`; use `task_type="RETRIEVAL_DOCUMENT"` for chunks and `"RETRIEVAL_QUERY"` for queries; L2-normalize manually; input limit 2,048 tokens |
| **Optional Offline Embed Fallback** | `fastembed` (`>=0.10.0`) | Apache-2.0 | Optional CPU-only fallback behind `EMBEDDING_PROVIDER=local` if Gemini daily quota is exhausted (must use separate Qdrant collection name) |
| **Vector + BM25 DB** | `qdrant/qdrant:latest` (v1.15.3+) & `qdrant-client` (`>=1.20.1`) | Apache-2.0 | Named dense vector (`768`, Cosine) + named sparse vector (`Qdrant/bm25` with `Modifier.IDF`) |
| **Reranker (Local CPU)** | `cross-encoder/ettin-reranker-32m-v1` via `sentence-transformers` (`>=6.3.0`) | Apache-2.0 / Open | 32.8M params. Fallback option via env var: `cross-encoder/ms-marco-MiniLM-L6-v2` (22.7M) |
| **NLI Verifier (Local CPU)** | `cross-encoder/nli-deberta-v3-small` | Open | Label order MUST be `["contradiction", "entailment", "neutral"]` |
| **Document Loaders & Parsing** | `pypdf` (`>=7.4.2`), `beautifulsoup4` (`>=4.15.0`), `pyyaml`, Python stdlib | Permissive / MIT | Safe-load YAML frontmatter via `pyyaml`. **Banned:** `PyMuPDF` / `fitz` (AGPL). |
| **Corpus Fetcher** | `httpx` (or Python stdlib `urllib`) | BSD-3 / PSF | Used by `scripts/fetch_corpus.py` to fetch pinned GitHub files without cloning the monorepo |
| **Metadata & Cache** | `sqlite3` (Python stdlib) | PSF | Stores doc manifest, provenance, ingestion jobs, chunk SHA-256 hashes, embedding cache |
| **API Backend** | `fastapi[standard]` (`>=0.136.0`) | MIT | Async FastAPI + Pydantic v2 + auto OpenAPI docs |
| **Frontend Dashboard** | React + Vite 8 + TypeScript + Tailwind CSS | MIT | Requires Node.js 20.19+ or 22.12+ |
| **Testing** | `pytest`, `pytest-asyncio`, `ruff` | MIT | Unit tests MUST mock Gemini API so CI/local runs burn 0 quota |
| **Containers** | Docker + Docker Compose | Open | Services: `qdrant`, `api`, `frontend` |

---

## 4. Environment Variables (`.env.example`)
```env
GEMINI_API_KEY=your_google_ai_studio_free_key
LLM_MODEL=gemini-4-hydrogen
LLM_THINKING_LEVEL=low
EVAL_JUDGE_MODEL=gemini-3.5-flash-lite
EMBEDDING_PROVIDER=gemini
EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIM=768

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=internal_docs_v1
SQLITE_PATH=./data/state.db

RERANKER_MODEL=cross-encoder/ettin-reranker-32m-v1
NLI_MODEL=cross-encoder/nli-deberta-v3-small

DENSE_TOP_K=20
SPARSE_TOP_K=20
RRF_K=60
RRF_WEIGHT_DENSE=0.6
RRF_WEIGHT_SPARSE=0.4
RERANK_TOP_N=5
ABSTENTION_THRESHOLD=0.35
DEDUP_COSINE_THRESHOLD=0.95

LLM_MIN_INTERVAL_SEC=6.0
EMBED_BATCH_SIZE=20

# Optional: avoids GitHub API rate limits when resolving commit SHA in fetch_corpus.py
# GITHUB_TOKEN=
```
*Note on rate limiting:* Free-tier RPM/RPD limits vary by project and are visible inside Google AI Studio. Enforce a client-side token-bucket / minimum-interval throttle + exponential backoff with jitter on HTTP `429` responses (do not loop endlessly; cap retries at 4 and fall back cleanly).

---

## 5. Repository Structure
```text
.
├── SPEC.md
├── pyproject.toml
├── docker-compose.yml
├── .env.example
├── .gitignore                # Ignores data/raw/, data/processed/, data/licenses/, data/state.db
├── data/
│   ├── corpus_manifest.json  # Committed: pinned commit SHA, file URLs, SHA-256 hashes, ms.date
│   ├── NOTICE.md             # Committed: auto-generated CC-BY-4.0 + MIT attribution notice
│   ├── raw/
│   │   ├── azure-functions/  # Gitignored: fetched via scripts/fetch_corpus.py
│   │   └── uploads/          # Gitignored: ad-hoc files uploaded via POST /v1/ingest
│   ├── processed/            # Gitignored: normalized Markdown/plaintext JSON sidecars
│   ├── licenses/             # Gitignored: fetched upstream LICENSE & LICENSE-CODE copies
│   ├── eval/
│   │   ├── golden_qa.json    # 30-50 hand-curated Q&A test cases tied to pinned docs
│   │   └── reports/          # Generated Markdown + JSON benchmark reports
│   └── state.db              # SQLite manifest + embedding cache (gitignored)
├── src/
│   ├── config.py             # Pydantic Settings loading .env
│   ├── models.py             # Shared Pydantic schemas (NormalizedDoc, Chunk, RetrievalHit, Citation, AskResponse)
│   ├── db/
│   │   ├── sqlite_store.py   # Manifest, provenance, doc hashes, embedding cache
│   │   └── qdrant_store.py   # Collection init, atomic upsert/delete, dense/sparse query helpers
│   ├── clients/
│   │   └── gemini_client.py  # Rate-limited google-genai wrapper + L2 norm + 429 backoff
│   ├── ingestion/
│   │   ├── loaders.py        # DocFX MD, TXT, HTML (bs4), PDF (pypdf) -> NormalizedDoc
│   │   ├── chunkers.py       # fixed, recursive_header (with breadcrumbs/pivots), semantic
│   │   ├── dedup.py          # Cosine > 0.95 near-duplicate filter against existing vectors
│   │   └── pipeline.py       # Orchestrates raw save -> normalize -> chunk -> dedup -> embed -> upsert
│   ├── retrieval/
│   │   ├── dense.py          # Dense top-K search via Qdrant cosine
│   │   ├── sparse.py         # Sparse BM25 top-K search via Qdrant/bm25
│   │   ├── fusion.py         # Pure deterministic weighted Reciprocal Rank Fusion (RRF)
│   │   ├── reranker.py       # Local CrossEncoder + sigmoid logit calibration
│   │   └── engine.py         # Modes: dense_only | sparse_only | hybrid | hybrid_reranked
│   ├── generation/
│   │   ├── prompts.py        # Strict grounded system prompt + numbered chunk formatter
│   │   ├── synthesizer.py    # Calls Gemini with numbered context; returns structured claims
│   │   ├── verifier.py       # Claim parser + local NLI entailment/neutral/contradiction scorer
│   │   ├── confidence.py     # Deterministic composite confidence + abstention gate
│   │   └── pipeline.py       # Full retrieve -> gate -> generate -> verify flow
│   ├── eval/
│   │   ├── metrics.py        # Recall@K, MRR, NDCG@K, Abstention P/R, Live Faithfulness
│   │   ├── judge.py          # Offline LLM-as-judge (rate-limited, cached)
│   │   └── run_eval.py       # Runs ablations: chunkers x retrieval modes -> report.md
│   └── api/
│       ├── main.py           # FastAPI app, lifespan model loading, CORS
│       └── routes.py         # /v1/ask, /v1/ingest, /v1/documents, /v1/health
├── scripts/
│   ├── fetch_corpus.py       # Downloads pinned MicrosoftDocs/azure-docs subset + writes NOTICE.md
│   └── seed.py               # Idempotent loader indexing data/raw/azure-functions/ into Qdrant
├── frontend/                 # React + Vite 8 + TypeScript + Tailwind CSS dashboard
│   ├── Dockerfile
│   └── src/
└── tests/
    ├── test_loaders.py       # Includes DocFX normalization unit tests
    ├── test_chunkers.py
    ├── test_rrf.py
    ├── test_dedup.py
    ├── test_verifier.py
    ├── test_confidence.py
    └── test_api.py
```
*Git hygiene:* Do NOT commit downloaded Microsoft docs verbatim into this repository. Add `data/raw/`, `data/processed/`, `data/licenses/`, and `data/state.db` to `.gitignore`, and commit `scripts/fetch_corpus.py`, `data/corpus_manifest.json`, and `data/NOTICE.md` so reviewers reproduce the exact corpus in one command.

---

## 6. Storage Schemas

### 6.1 Qdrant Collection (`internal_docs_v1`)
```python
client.create_collection(
    collection_name=collection_name,
    vectors_config={
        "dense": models.VectorParams(
            size=768,
            distance=models.Distance.COSINE,
        )
    },
    sparse_vectors_config={
        "bm25": models.SparseVectorParams(
            modifier=models.Modifier.IDF,  # Required for server-side Qdrant/bm25
        )
    },
)
```
*Note:* Use deterministic UUIDv5 point IDs derived from `f"{doc_id}:{chunking_strategy}:{chunk_index}:{content_hash}"`. Upsert each chunk with:
- `"dense"`: L2-normalized `list[float]` (length 768)
- `"bm25"`: `models.Document(text=display_text, model="Qdrant/bm25")`
- **Payload fields:**
  - `doc_id` (str, indexed keyword)
  - `source_file` (str, indexed keyword)
  - `doc_title` (str)
  - `section_path` (str, e.g. `"Azure Functions App Settings > WEBSITE_TIME_ZONE"`)
  - `pivot_scope` (str | null, indexed keyword, e.g. `"consumption-plan"` or `"flex-consumption"`)
  - `page_number` (int | null)
  - `chunk_index` (int)
  - `chunking_strategy` (str: `"fixed"` | `"recursive_header"` | `"semantic"`, indexed keyword)
  - `content_hash` (str, sha256)
  - `char_count` (int)
  - `text` (str, clean chunk body)
  - `display_text` (str, `[section_path]\n{text}` or `[section_path | pivot: {pivot_scope}]\n{text}`)
  - `source_repo` (str | null, e.g. `"MicrosoftDocs/azure-docs"`)
  - `commit_sha` (str | null)
  - `source_url` (str | null, Microsoft Learn canonical URL)
  - `ms_date` (str | null, from YAML frontmatter)
  - `license` (str | null, e.g. `"CC-BY-4.0 (docs) / MIT (code samples)"`)

Create payload keyword indexes on `doc_id`, `chunking_strategy`, `source_file`, and `pivot_scope` so filtering and atomic document deletion (`Filter` on `doc_id`) are fast and deterministic.

### 6.2 SQLite Tables (`data/state.db`)
- `documents`: `doc_id` PK, `source_file`, `mime_type`, `file_sha256`, `raw_path`, `processed_path`, `chunking_strategy`, `chunk_count`, `duplicates_skipped`, `includes_stripped`, `source_repo`, `commit_sha`, `source_url`, `ms_date`, `license`, `ingested_at`.
- `embedding_cache`: `(model, output_dim, task_type, text_sha256)` PK, `vector_blob` (float32 bytes; JSON fallback allowed), `created_at`.
- `eval_cache`: `(judge_model, prompt_sha256)` PK, `response_json`, `created_at`.

---

## 7. Detailed Phase Specifications

### 7.1 Ingestion, DocFX Normalization & Chunking (`src/ingestion/`)
- **Loaders (`loaders.py`) -> `NormalizedDoc`:**
  - `.md` (including **Microsoft Learn / DocFX Markdown**):
    1. **YAML Frontmatter:** Parse leading `--- ... ---` block via `pyyaml` (`yaml.safe_load`) into structured metadata (`title`, `description`, `ms.date`, `ms.service`, `ms.topic`, `zone_pivot_groups`). Strip frontmatter from chunked body text so metadata keys do not pollute BM25 or embeddings.
    2. **Zone Pivots (`:::zone pivot="..."` / `:::zone-end`):** Do NOT silently drop pivot boundaries. Replace `:::zone pivot="<values>"` with an inline scope marker `[Applies to: <values>]` and remove `:::zone-end`. Record active pivot context in chunk metadata (`pivot_scope`) so chunks scoped to Flex Consumption, Python, or legacy Consumption do not blend into generic advice.
    3. **Includes (`[!INCLUDE ...]`):** Strip unresolved include tags and log the count in normalization telemetry (`includes_stripped`). Do NOT leave raw `[!INCLUDE ...]` tokens in indexed text. (Optional future flag `--resolve-includes` may inline non-nested files from `articles/azure-functions/includes/`.)
    4. **Images (`:::image ... :::`):** Strip image directive blocks. Optionally preserve descriptive `alt-text` as `[Diagram: <alt-text>]` only when `alt-text` is non-empty and not purely decorative (e.g., `screenshot`).
    5. **External Code References (`:::code language="..." source="..." :::`):** Replace directive with a clean marker `[Code sample (<language>): <basename>]` rather than leaving raw DocFX markup. Preserve standard fenced code blocks (```...```) verbatim.
    6. **DocFX Tabs (`# [Label](#tab/id)`):** Normalize tab headings into clean plain headings (e.g., `#### Tab: Portal`) and strip `---` tab-end rules only when adjacent to tab boundaries, keeping the heading stack clean for `recursive_header` chunking.
    7. **Alerts / Callouts (`> [!NOTE]`, `> [!IMPORTANT]`, `> [!WARNING]`, `> [!TIP]`, `> [!CAUTION]`):** Rewrite the marker to `NOTE:`, `IMPORTANT:`, etc., while preserving the full callout body (callouts frequently contain retirement dates, hard limits, and migration requirements).
    8. **Relative Links & Tables:** Unwrap relative `.md` hyperlinks to readable link text (e.g., `[host.json](functions-host-json.md)` -> `host.json`), while storing resolved `source_learn_url` (`https://learn.microsoft.com/en-us/azure/azure-functions/<slug>`) in document metadata. Preserve Markdown tables intact.
  - `.txt`: Normalize CRLF/whitespace; infer `title` from filename.
  - `.html`: Parse with `beautifulsoup4`; strip `<script>`, `<style>`, `<nav>`, `<footer>`; preserve heading hierarchy and `<pre>/<code>` blocks.
  - `.pdf`: Parse page-by-page with `pypdf.PdfReader`; record `page_number` (1-indexed); collapse broken single-line wraps while keeping paragraph breaks.
  - **Source Provenance:** Copy `source_repo`, `commit_sha`, `source_url`, `ms_date`, and `license` (`CC-BY-4.0 (docs) / MIT (code samples)`) from `data/corpus_manifest.json` onto every `NormalizedDoc` and chunk payload whenever available.
- **Chunking Strategies** (all attach `[doc_title > heading hierarchy]` — plus `| pivot: <scope>` when inside a DocFX zone — to `display_text` before embedding):
  1. `fixed`: Fixed character window (`chunk_size=1200` chars, `overlap=200` chars). Baseline.
  2. `recursive_header`: Split strictly by Markdown/HTML heading boundaries first, then recursively by paragraph -> sentence -> line (`max_chars=1600`, `overlap=150`). Keep fenced code blocks and Markdown tables intact unless a single block exceeds `max_chars`.
  3. `semantic`: Split into sentences, batch-embed consecutive sentences (cached in SQLite), compute adjacent cosine similarity, and insert a chunk break at drops below the 15th percentile (capped between `min_chars=300` and `max_chars=2000`).
- **Deduplication (`dedup.py`):**
  - Before upserting a chunk, check (a) exact `content_hash` match inside SQLite/Qdrant, and (b) cosine similarity against existing dense vectors in the same `chunking_strategy` namespace. If `max_cos_sim > 0.95`, flag and skip insertion; increment `duplicates_skipped` and log the matched chunk ID. (Real Azure docs repeat boilerplate notes across triggers and hosting guides, making this measurable.)

### 7.2 Hybrid Retrieval & Reranking (`src/retrieval/`)
Run dense and sparse searches as **separate Qdrant `query_points` calls** (not opaque server-only fusion) so the dashboard and eval harness can inspect raw dense rank, raw sparse rank, raw cosine similarity, raw BM25 score, and fused RRF score side by side.
- **Dense search:** Query `"dense"` with L2-normalized `RETRIEVAL_QUERY` embedding, `limit=DENSE_TOP_K` (20), filtered by `chunking_strategy`.
- **Sparse search:** Query `"bm25"` with `models.Document(text=query, model="Qdrant/bm25")`, `limit=SPARSE_TOP_K` (20), filtered by `chunking_strategy`.
- **Weighted RRF (`fusion.py`):**
  $$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{sparse}\}} \frac{w_r}{k + \text{rank}_r(d)}$$
  where $\text{rank}_r(d)$ is **1-indexed** (`1, 2, ...`). Documents absent from a list contribute `0` for that list. Default `k=60`, `w_dense=0.6`, `w_sparse=0.4`. Break ties deterministically by `chunk_id`.
- **Cross-Encoder Reranker (`reranker.py`):**
  - Load `cross-encoder/ettin-reranker-32m-v1` once during FastAPI `lifespan`.
  - Score `(query, hit.display_text)` pairs for the top 20 fused candidates.
  - Convert raw logit $z$ to calibrated probability via $\sigma(z) = \frac{1}{1 + e^{-z}}$.
  - Keep top `RERANK_TOP_N` (5) chunks sorted by descending sigmoid score.
- **Modes supported by `engine.py`:** `dense_only`, `sparse_only`, `hybrid`, `hybrid_reranked` (default).

### 7.3 Generation, Citation Verification & Abstention (`src/generation/`)
- **Abstention Gate (pre-LLM):**
  - If no hits returned OR `top_chunk.rerank_prob < ABSTENTION_THRESHOLD` (initial default `0.35`, tuned against `out_of_scope_abstention` questions in `golden_qa.json`), **DO NOT call Gemini**.
  - Return `abstained=True`, what top candidate files were checked (so the user knows where to look manually), what score was achieved, and a clear explanation.
- **Grounded Prompt (`prompts.py`):**
  - Present top chunks as numbered blocks:
    ```text
    [1] Source: functions-app-settings.md | Section: App settings > WEBSITE_TIME_ZONE | Pivot: consumption-plan | Page: N/A
    <chunk text>
    ```
  - System instruction rules: answer **only** from provided chunks; do not draw on prior knowledge of Azure services absent from the chunks; attach bracketed citations `[1]`, `[2]` directly after every factual sentence/claim; if chunks only partially answer the question or apply only to a specific hosting plan, explicitly state the plan scope and what is missing; never invent app settings, flags, or diagnostic codes.
- **Live Citation Verification (`verifier.py`):**
  - Split the generated answer into sentences/claims (regex-aware so abbreviations, URLs, error codes, and decimal numbers do not cause false splits).
  - Extract bracketed citations (`[1]`, `[1, 2]`, `[1][2]`). Flag any out-of-range citation ID (e.g., `[9]` when only 5 chunks exist) as `invalid_id`.
  - For each `(claim_text_stripped_of_markers, cited_chunk_text)` pair, run `cross-encoder/nli-deberta-v3-small` -> softmax logits -> label index strictly `0=contradiction, 1=entailment, 2=neutral`.
  - Mark claim citation:
    - `verified` if `entailment` is the argmax (or `p_entail >= 0.50`, configurable).
    - `contradicted` if `contradiction` is the argmax.
    - `unsupported` if `neutral` is the argmax (or no citation attached to a factual claim).
  - Aggregate across multiple cited chunks for a single claim: if ANY cited chunk entails it and NONE contradict it -> `verified`; if ANY contradicts it -> `contradicted`.
- **Deterministic Confidence Score (`confidence.py`):**
  - `retrieval_confidence`: weighted average of top-3 `rerank_prob` values (weights `[0.5, 0.3, 0.2]`), normalized to `[0, 1]`.
  - `citation_coverage`: `verified_claims / max(total_factual_claims, 1)`.
  - `contradiction_penalty`: subtract `0.25` per contradicted claim (floor `0.0`).
  - `composite_confidence`: `clamp(0.45 * retrieval_confidence + 0.55 * citation_coverage - contradiction_penalty, 0.0, 1.0)`.
  - Do not ask the LLM to self-report a confidence number.

### 7.4 Evaluation Framework & `golden_qa.json` Categories (`src/eval/`)
- **Golden Dataset (`data/eval/golden_qa.json`):** Minimum 30 starter / 50 target hand-verified Q&A entries grounded strictly in the pinned `corpus_manifest.json` snapshot. Every entry MUST be checked against the fetched text (not LLM memory).
- **Categories:**
  1. `exact_identifier_lookup` (target ~20%): Questions containing exact app setting names, diagnostic/error codes, API paths, SDK packages, or config values where BM25 excels — e.g., `AzureFunctionsWebHost__hostid`, `ENABLE_ORYX_BUILD`, `APPLICATIONINSIGHTS_CONNECTION_STRING`, `AZFD0010`, `AZFW0110`, `Microsoft.App/environments`, `syncfunctiontriggers?api-version=2016-08-01`, `LogsAndContainerScan` vs `EventGrid`, `Azure.Functions.Sdk/1.0.0`, `FUNCTIONS_EXTENSION_VERSION`.
  2. `plan_pivot_disambiguation` (target ~15%): Tests whether DocFX pivot-scope preservation prevents cross-plan hallucinations across Flex Consumption, Legacy Consumption, Elastic Premium, Dedicated, and Container Apps — e.g., `WEBSITE_TIME_ZONE` / `TZ` restrictions, deployment slot availability, NFS vs SMB file shares, in-place plan migration rules, per-function vs app-level scaling.
  3. `semantic_paraphrase` (target ~15%): Conceptual questions worded without exact Azure terminology (e.g., "why did my app stop starting after losing access to its backing storage?" or "how do I stop two apps sharing storage from colliding?") where dense embeddings carry the load.
  4. `multi_hop` (target ~20%): Requires combining 2+ separate Markdown files — e.g., Blob trigger requirements on Flex Consumption (`flex-consumption-plan.md` + `functions-bindings-storage-blob-trigger.md`), or VNet subnet delegation + `AzureWebJobsStorage` connectivity (`flex-consumption-how-to.md` + `functions-networking-options.md` + `functions-deployment-technologies.md`).
  5. `recent_2026_grounding` (target ~10%): Anti-pretraining freshness checks anchored to late-2026 updates inside the pinned corpus — e.g., Linux Consumption retirement status, Flex Consumption worker-only container preview (`properties.functionAppConfig.deployment.storage.type` = `Registry`), .NET 11 isolated worker migration steps, post-quantum TLS key exchange support table.
  6. `out_of_scope_abstention` (target ~15%): **Pretraining-contamination trap.** Questions about *other Azure services or topics absent from the 24-file subset* (e.g., Cosmos DB RU/s autoscale math, AKS HorizontalPodAutoscaler manifests, Azure OpenAI semantic caching policies, Azure SQL failover groups). Gemini already knows these from pretraining, so passing verifies that the pre-LLM reranker abstention gate actually blocks ungrounded answers.
  7. `ambiguous_or_partial` (target ~5%): Underspecified questions or topics only partially covered in the subset (e.g., asking for dollar pricing per million executions, or asking "what is the timeout?" without specifying the hosting plan). Verifies partial-answer honesty and clarifying caveats.
- **Entry Schema:**
  ```json
  {
    "id": "qa_001",
    "category": "exact_identifier_lookup",
    "question": "What does diagnostic event AZFD0010 mean and how do you resolve it?",
    "golden_answer": "AZFD0010 occurs when a Linux Consumption plan function app sets WEBSITE_TIME_ZONE or TZ, which can cause SSL issues and stop metrics. Remove WEBSITE_TIME_ZONE or TZ, or move to Windows or another hosting plan.",
    "expected_sources": ["azfd0010.md"],
    "expected_terms": ["AZFD0010", "WEBSITE_TIME_ZONE", "TZ"],
    "expected_pivot": "consumption-plan",
    "source_ms_date": null,
    "should_abstain": false
  }
  ```
- **Automated Metrics (`metrics.py` — 0 API cost for retrieval):**
  - `Recall@5`, `Recall@10`, `MRR`, `NDCG@5` (by `expected_sources` and optional `expected_terms` match)
  - `Abstention Precision & Recall` (separating `out_of_scope_abstention` true positives from false abstentions on answerable categories)
  - `Live Faithfulness` (mean `verified_claims / total_claims` from local NLI verifier)
  - `Category Breakdown` table showing `hybrid_reranked` vs `dense_only` delta specifically on `exact_identifier_lookup` and `plan_pivot_disambiguation`.
- **Offline Judge (`judge.py` — cached in SQLite `eval_cache`, rate-limited):**
  - Uses `gemini-3.5-flash-lite` to grade `answer_correctness` (0 / 0.5 / 1) and `completeness` (0 / 0.5 / 1) against `golden_answer`. Supports `--skip-judge` for zero-quota retrieval ablations.
- **Ablation Runner (`run_eval.py`):**
  - Matrix: `3 chunking strategies` x `4 retrieval modes` (`dense_only`, `sparse_only`, `hybrid`, `hybrid_reranked`).
  - Writes `data/eval/reports/latest_report.md` and `latest_report.json` with overall + per-category winner tables and latency breakdown (`retrieve_ms`, `rerank_ms`, `llm_ms`, `verify_ms`).

### 7.5 FastAPI Service (`src/api/`)
- `GET /v1/health` -> Qdrant status, SQLite status, loaded local models, active Gemini models, collection point count, and `corpus_attribution` (repo, pinned `commit_sha`, licenses, non-endorsement notice).
- `GET /v1/documents` -> List indexed docs with metadata, `source_url`, `ms_date`, `license`, `chunk_count`, `duplicates_skipped`, `includes_stripped`, `chunking_strategy`.
- `POST /v1/ingest` -> Multipart file upload (`.md`, `.txt`, `.html`, `.pdf`) + optional `chunking_strategy` query param. Stores uploaded files under `data/raw/uploads/`. Returns doc manifest + ingestion telemetry. Reject unsupported MIME types cleanly (`415`) and enforce 10 MB file cap.
- `DELETE /v1/documents/{doc_id}` -> Atomically deletes points from Qdrant (`doc_id` filter) and row from SQLite.
- `POST /v1/ask` -> Request body:
  ```json
  {
    "question": "string",
    "mode": "hybrid_reranked",
    "chunking_strategy": "recursive_header",
    "top_k": 5,
    "dense_weight": 0.6,
    "sparse_weight": 0.4
  }
  ```
  Response body includes: `answer`, `abstained`, `abstention_reason`, `citations` (list with `id`, `source_file`, `source_url`, `ms_date`, `license`, `section_path`, `pivot_scope`, `page_number`, `text`, `dense_rank`, `sparse_rank`, `rrf_score`, `rerank_prob`), `claim_verifications` (claim text, cited IDs, status, NLI probs), `confidence` (`retrieval`, `citation_coverage`, `contradiction_penalty`, `composite`), `latency_ms` breakdown, and `suggested_docs` (when abstained).

### 7.6 Frontend Dashboard (`frontend/`)
- React + Vite 8 + TypeScript + Tailwind CSS (no heavy component frameworks required).
- Views:
  1. **Ask & Compare:** Single question box with a **Side-by-Side Toggle** (`hybrid_reranked` vs `dense_only`), live confidence breakdown bars (`Retrieval`, `Citation Coverage`, `Composite`), inline clickable `[1]` citation chips colored by NLI status (green=`verified`, amber=`unsupported`, red=`contradicted`), expandable retrieved chunk drawer showing Dense Rank / Sparse Rank / RRF / Rerank probability / `pivot_scope` + clickable Microsoft Learn `source_url`, and latency breakdown footer.
  2. **Documents & Ingest:** Upload `.md`/`.txt`/`.html`/`.pdf`, choose chunking strategy, view duplicates skipped and `includes_stripped`, inspect `ms_date` / `source_url`, and delete docs cleanly.
  3. **Eval Report Viewer:** Renders `latest_report.json` tables comparing chunking strategies, retrieval modes, and per-category scores (`exact_identifier_lookup`, `plan_pivot_disambiguation`, `out_of_scope_abstention`).
- **Persistent Footer:** `"Indexed corpus: Microsoft Azure Functions docs (CC-BY-4.0) / code samples (MIT), pinned commit <short-sha>. Not affiliated with Microsoft."`

### 7.7 Seed Corpus — Pinned `MicrosoftDocs/azure-docs` Subset (`articles/azure-functions/`)
Use **24 curated real-world Markdown files** from Microsoft's open-source Azure documentation (`https://github.com/MicrosoftDocs/azure-docs`, path prefix `articles/azure-functions/`). Do NOT generate synthetic filler documents.

#### 1. Curated 24-File Subset
- **Hosting & Scaling (6):**
  - `articles/azure-functions/flex-consumption-plan.md`
  - `articles/azure-functions/flex-consumption-how-to.md`
  - `articles/azure-functions/flex-consumption-os-level-dependencies.md`
  - `articles/azure-functions/functions-scale.md`
  - `articles/azure-functions/event-driven-scaling.md`
  - `articles/azure-functions/functions-concurrency.md`
- **Configuration, Deployment, Networking & Monitoring (6):**
  - `articles/azure-functions/functions-app-settings.md`
  - `articles/azure-functions/functions-host-json.md`
  - `articles/azure-functions/functions-deployment-technologies.md`
  - `articles/azure-functions/functions-networking-options.md`
  - `articles/azure-functions/manage-connections.md`
  - `articles/azure-functions/functions-monitoring.md`
- **Reliability, Versions & Diagnostics (4):**
  - `articles/azure-functions/functions-best-practices.md`
  - `articles/azure-functions/functions-recover-storage-account.md`
  - `articles/azure-functions/functions-versions.md`
  - `articles/azure-functions/errors-diagnostics/diagnostic-events/azfd0010.md`
- **Triggers & Bindings (5):**
  - `articles/azure-functions/functions-triggers-bindings.md`
  - `articles/azure-functions/functions-bindings-storage-blob-trigger.md`
  - `articles/azure-functions/functions-bindings-storage-queue-trigger.md`
  - `articles/azure-functions/functions-bindings-service-bus-trigger.md`
  - `articles/azure-functions/functions-bindings-timer.md`
- **Language Developer References (3):**
  - `articles/azure-functions/functions-reference-python.md`
  - `articles/azure-functions/functions-reference-node.md`
  - `articles/azure-functions/dotnet-isolated-process-guide.md`

*(Optional add-ons if expanding later: `articles/azure-functions/flex-consumption-site-updates.md` and `articles/azure-functions/errors-diagnostics/msbuild-sdk-rules/azfw0110.md`.)*

#### 2. Fetch Script Specification (`scripts/fetch_corpus.py`)
- Pure Python stdlib or `httpx` (already installed via stack deps) — zero paid APIs, no `git clone` of the multi-GB monorepo.
- **Pinning behavior:**
  - If `data/corpus_manifest.json` already exists and `--update-pin` is NOT passed, read `commit_sha` from the manifest and download deterministically from that exact SHA.
  - Otherwise (or with `--pin-commit <40-char-sha>`), resolve the full 40-char commit SHA via `https://api.github.com/repos/MicrosoftDocs/azure-docs/commits/main` (honoring optional `GITHUB_TOKEN` env var if rate-limited, though unauthenticated works for a single call).
- **Download URL pattern:** `https://raw.githubusercontent.com/MicrosoftDocs/azure-docs/{commit_sha}/{repo_path}`.
- **CLI flags:** `--pin-commit <sha>`, `--update-pin`, `--force` (re-download even if SHA-256 matches), `--dry-run`, `--manifest data/corpus_manifest.json`, `--out-dir data/raw/azure-functions`.
- **Resilience:** Send an explicit `User-Agent`, retry transient `5xx`/`429` errors with exponential backoff (max 3 retries), verify HTTP `200`, and fail loudly with a clear list of any missing/moved paths (never silently skip to zero files).
- **Preserve directory subpaths** under `data/raw/azure-functions/` (e.g., `errors-diagnostics/diagnostic-events/azfd0010.md`).
- **License files:** Also download `LICENSE` (CC-BY-4.0) and `LICENSE-CODE` (MIT) at the same pinned `commit_sha` into `data/licenses/`.
- **Manifest output (`data/corpus_manifest.json`):**
  ```json
  {
    "repo": "MicrosoftDocs/azure-docs",
    "branch": "main",
    "commit_sha": "<40-char-sha>",
    "fetched_at_utc": "<ISO-8601>",
    "license_docs": "CC-BY-4.0",
    "license_code": "MIT",
    "files": [
      {
        "repo_path": "articles/azure-functions/functions-app-settings.md",
        "local_path": "data/raw/azure-functions/functions-app-settings.md",
        "raw_url": "[https://raw.githubusercontent.com/MicrosoftDocs/azure-docs/](https://raw.githubusercontent.com/MicrosoftDocs/azure-docs/)<sha>/articles/azure-functions/functions-app-settings.md",
        "source_learn_url": "[https://learn.microsoft.com/en-us/azure/azure-functions/functions-app-settings](https://learn.microsoft.com/en-us/azure/azure-functions/functions-app-settings)",
        "sha256": "<hex>",
        "bytes": 0,
        "title": "<from YAML frontmatter>",
        "ms_date": "<from YAML frontmatter or null>"
      }
    ]
  }
  ```

#### 3. CC-BY-4.0 & MIT Attribution (`data/NOTICE.md`, auto-generated by `fetch_corpus.py`)
Every run of `scripts/fetch_corpus.py` MUST write `data/NOTICE.md` containing all required CC-BY-4.0 elements plus the MIT code notice:
- **Source & Link:** Microsoft Azure Documentation (`https://github.com/MicrosoftDocs/azure-docs`, published on `https://learn.microsoft.com/en-us/azure/azure-functions/`), pinned at commit `<commit_sha>`.
- **Copyright Notice:** Copyright © Microsoft Corporation and contributors (retained from upstream `LICENSE` / `LICENSE-CODE`).
- **Licenses:**
  - Documentation prose: **Creative Commons Attribution 4.0 International (CC-BY-4.0)** — `https://creativecommons.org/licenses/by/4.0/` (upstream `LICENSE`).
  - Code samples: **MIT License** — upstream `LICENSE-CODE`.
  - Third-party notices reference: upstream `ThirdPartyNotices`.
- **Modifications Made (required by CC-BY-4.0 §3(a)(1)(B)):** This project fetches a 24-file subset, strips YAML frontmatter into metadata, normalizes DocFX directives (`[!INCLUDE]`, `:::zone`, `:::image`, `:::code`, tab headings, and alert markers), prepends `[title > section]` breadcrumbs, splits documents into overlapping/semantic chunks, filters near-duplicates (`cosine > 0.95`), and stores vector/BM25 indexes locally for RAG evaluation.
- **Warranty Disclaimer:** Material is provided "as is" without warranties, per CC-BY-4.0 Section 5 and the MIT License.
- **No Endorsement / Trademark Notice:** Independent portfolio project. Not affiliated with, sponsored by, or endorsed by Microsoft Corporation.

### 7.8 Docker Compose (`docker-compose.yml`)
- `qdrant`: `qdrant/qdrant:latest`, port `6333`, persistent volume `qdrant_data:/qdrant/storage`, healthcheck on `/healthz`.
- `api`: Python 3.12-slim image, pre-downloads/caches HuggingFace models in named volume `hf_cache:/root/.cache/huggingface`, mounts `./data` (exposing `corpus_manifest.json`, `NOTICE.md`, `raw/azure-functions/`, and `state.db`), waits for `qdrant` healthcheck, exposes port `8000`.
- `frontend`: Node 22 build stage -> Nginx Alpine static serve on port `5173`, proxies `/v1` to `http://api:8000`.

---

## 8. Antigravity Build Protocol (Execute One Slice at a Time)
Do NOT implement the entire repository in one pass. Execute in 4 gated slices, running `pytest` and verifying actual terminal output after each slice before proceeding:

1. **Slice 1 — Scaffold, Compose & Pinned Azure Functions Corpus:**
   - Create `pyproject.toml` (include `pyyaml`, `httpx`, and stack deps from Section 3 — no paid SDKs, no AGPL packages), `.env.example`, `.gitignore` (ignoring `data/raw/`, `data/processed/`, `data/licenses/`, `data/state.db`), `docker-compose.yml`, directory skeleton, `src/config.py`, and `src/models.py`.
   - Implement `scripts/fetch_corpus.py` per Section 7.7.
   - Run `python scripts/fetch_corpus.py` once to pin the commit SHA, populate `data/raw/azure-functions/` (24 Markdown files), download `data/licenses/LICENSE` and `LICENSE-CODE`, and generate `data/corpus_manifest.json` + `data/NOTICE.md`.
   - Confirm: (a) all 24 files downloaded with valid SHA-256 hashes, (b) `data/NOTICE.md` includes CC-BY-4.0 + MIT + modifications + no-endorsement notice, and (c) `docker compose up -d qdrant` passes `/healthz`. Do NOT implement `ingestion/`, `retrieval/`, or `generation/` yet.
2. **Slice 2 — Storage, DocFX Loaders, Chunkers, Dedup & Seed Script:**
   - Implement `src/db/`, `src/clients/gemini_client.py` (with SQLite cache, L2 normalization, `429` backoff), `src/ingestion/` (including DocFX normalization rules from Section 7.1), `scripts/seed.py` (reading `data/corpus_manifest.json` to preserve provenance metadata), and starter `data/eval/golden_qa.json` (30 Q&As across Section 7.4's 7 categories).
   - Add unit tests with mocked Gemini calls, including `tests/test_loaders.py` covering YAML frontmatter, `[!INCLUDE]`, `:::zone pivot="..."`, `:::image`, `:::code`, tabs, and `> [!NOTE]` callouts.
   - Verify `pytest` passes and Qdrant indexes both `dense` and `bm25` vectors.
3. **Slice 3 — Retrieval, Reranking, Grounded Generation & Verification:**
   - Implement `src/retrieval/` and `src/generation/`.
   - Add strict unit tests for 1-indexed weighted RRF math, sigmoid calibration, L2 normalization, NLI label mapping (`0=contradiction, 1=entailment, 2=neutral`), abstention gating (confirming generator is never called when below threshold), and deterministic confidence scoring.
4. **Slice 4 — Eval Runner, FastAPI & React Dashboard:**
   - Implement `src/eval/`, `src/api/` (including `corpus_attribution` on `/v1/health` and provenance fields on `/v1/ask`), and `frontend/` (with clickable Microsoft Learn links and persistent attribution footer).
   - Run `eval/run_eval.py --skip-judge` first to verify zero-quota retrieval ablations, then one cached full eval pass, generate `latest_report.md` (including `out_of_scope_abstention`), and test the end-to-end Docker Compose stack.

---

## 9. Definition of Done
- [ ] Total spend is **$0.00**; no OpenAI/Anthropic/Cohere SDKs or AGPL packages exist in `pyproject.toml`.
- [ ] All unit tests pass with `GEMINI_API_KEY` unset (mocked external calls).
- [ ] `data/raw/azure-functions/` is gitignored; cloning the repo and running `python scripts/fetch_corpus.py && python scripts/seed.py` reproduces the exact pinned 24-file corpus.
- [ ] `data/NOTICE.md`, `/v1/health`, the README, and the dashboard footer display CC-BY-4.0 / MIT attribution, pinned commit SHA, modification disclosure, and non-endorsement notice.
- [ ] `loaders.py` unit tests confirm clean stripping/normalization of YAML frontmatter, `[!INCLUDE]`, `:::zone pivot="..."`, `:::image`, `:::code`, tabs, and `> [!NOTE]` callouts.
- [ ] Deleting a document removes both dense and sparse records from Qdrant and SQLite atomically.
- [ ] `latest_report.md` demonstrates measured retrieval metrics across all 3 chunking strategies and all 4 retrieval modes (`dense_only` vs `sparse_only` vs `hybrid` vs `hybrid_reranked`), plus an `out_of_scope_abstention` score showing the pre-LLM gate blocks non-Functions Azure questions (e.g., Cosmos DB / AKS) despite Gemini pretraining knowledge.
- [ ] Side-by-side dashboard clearly shows at least 1 exact identifier/diagnostic-code query (e.g., `AZFD0010` or `ENABLE_ORYX_BUILD`) where `hybrid_reranked` beats `dense_only`, 1 flagged/verified citation check, and 1 clean pre-LLM abstention on an unanswerable question.
- [ ] README leads with benchmark numbers from `latest_report.md`, architecture diagram, CC-BY-4.0 / MIT attribution block, and a one-command Docker Compose setup.