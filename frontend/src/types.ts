export type ChunkingStrategy = "fixed" | "recursive_header" | "semantic";
export type RetrievalMode = "dense_only" | "sparse_only" | "hybrid" | "hybrid_reranked";
export type VerificationStatus = "verified" | "unsupported" | "contradicted" | "invalid_id";

export interface CorpusAttribution {
  repo: string | null;
  commit_sha: string | null;
  commit_sha_short: string | null;
  license_docs: string | null;
  license_code: string | null;
  non_endorsement_notice: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  qdrant_ok: boolean;
  sqlite_ok: boolean;
  loaded_models: Record<string, string>;
  active_gemini_models: Record<string, string>;
  collection_name: string;
  collection_point_count: number;
  corpus_attribution: CorpusAttribution;
}

export interface DocumentRecord {
  doc_id: string;
  source_file: string;
  mime_type: string;
  file_sha256: string;
  raw_path: string | null;
  processed_path: string | null;
  chunking_strategy: ChunkingStrategy;
  chunk_count: number;
  duplicates_skipped: number;
  includes_stripped: number;
  source_repo: string | null;
  commit_sha: string | null;
  source_url: string | null;
  ms_date: string | null;
  license: string | null;
  ingested_at: string | null;
}

export interface IngestResponse {
  document: DocumentRecord;
  message: string;
}

export interface Citation {
  id: number;
  chunk_id: string;
  doc_id: string;
  source_file: string;
  doc_title: string;
  section_path: string;
  pivot_scope: string | null;
  page_number: number | null;
  text: string;
  dense_rank: number | null;
  sparse_rank: number | null;
  rrf_score: number | null;
  rerank_logit: number | null;
  rerank_prob: number | null;
  source_repo: string | null;
  commit_sha: string | null;
  source_url: string | null;
  ms_date: string | null;
  license: string | null;
}

export interface NLIProbabilities {
  contradiction: number;
  entailment: number;
  neutral: number;
}

export interface ClaimVerification {
  claim_text: string;
  cited_ids: number[];
  invalid_ids: number[];
  status: VerificationStatus;
  nli_probs: NLIProbabilities | null;
  per_citation_status: Record<string, VerificationStatus>;
}

export interface ConfidenceBreakdown {
  retrieval: number;
  citation_coverage: number;
  contradiction_penalty: number;
  composite: number;
}

export interface LatencyBreakdown {
  retrieve_ms: number;
  rerank_ms: number;
  llm_ms: number;
  verify_ms: number;
  total_ms: number;
}

export interface SuggestedDoc {
  source_file: string;
  section_path: string;
  source_url: string | null;
  rerank_prob: number | null;
}

export interface AskRequest {
  question: string;
  mode: RetrievalMode;
  chunking_strategy: ChunkingStrategy;
  top_k: number;
  dense_weight: number;
  sparse_weight: number;
}

export interface AskResponse {
  answer: string;
  abstained: boolean;
  abstention_reason: string | null;
  citations: Citation[];
  claim_verifications: ClaimVerification[];
  confidence: ConfidenceBreakdown;
  latency_ms: LatencyBreakdown;
  suggested_docs: SuggestedDoc[];
  mode: RetrievalMode;
  chunking_strategy: ChunkingStrategy;
  model_used: string | null;
}

export interface CategoryMetrics {
  count: number;
  recall_at_5: number | null;
  recall_at_10: number | null;
  mrr: number | null;
  ndcg_at_5: number | null;
  term_hit_rate: number | null;
  abstained_count: number;
  abstention_recall: number | null;
}

export interface RunSummary {
  total_queries: number;
  answerable_queries: number;
  recall_at_5: number | null;
  recall_at_10: number | null;
  mrr: number | null;
  ndcg_at_5: number | null;
  term_hit_rate: number | null;
  live_faithfulness: number | null;
  answer_correctness: number | null;
  completeness: number | null;
  abstention: {
    tp: number;
    fp: number;
    fn: number;
    tn: number;
    precision: number;
    recall: number;
    false_abstention_rate: number;
    oos_tp: number;
    oos_total: number;
    oos_recall: number;
  };
  latency_ms: {
    retrieve_mean: number;
    rerank_mean: number;
    llm_mean: number;
    verify_mean: number;
  };
  categories: Record<string, CategoryMetrics>;
}

export interface EvalReport {
  generated_at_utc: string;
  golden_qa_count: number;
  skip_judge: boolean;
  strategies: string[];
  modes: string[];
  config: Record<string, string | number>;
  runs: Array<{
    strategy: string;
    mode: string;
    summary: RunSummary;
  }>;
  deltas: Record<string, Record<string, Record<string, number | null>>>;
  logit_sweep?: {
    strategy: string;
    logit_shift_used: number;
    abstention_threshold_prob: number;
    min_answerable_logit: number | null;
    max_out_of_scope_logit: number | null;
    max_all_should_abstain_logit: number | null;
    overlap_detected: boolean;
    suggested_midpoint_logit: number | null;
    rows: Array<{
      id: string;
      category: string;
      should_abstain: boolean;
      top_logit: number | null;
      top_prob: number | null;
      top_source: string | null;
      top_sparse_score: number | null;
    }>;
  } | null;
}
