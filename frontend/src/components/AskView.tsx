import { useEffect, useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  Search,
  ShieldCheck,
  SplitSquareHorizontal,
} from "lucide-react";
import { IS_DEMO_MODE, askQuestion } from "../api";
import { getDemoSampleQueries, type AskSnapshotEntry } from "../demoEngine";
import GlideSelect, { type GlideSelectOption } from "./GlideSelect";
import TextSwap from "./TextSwap";
import type {
  AskResponse,
  ClaimVerification,
  RetrievalMode,
  VerificationStatus,
} from "../types";

const PLACEHOLDER_PHRASES = [
  "Enter an error code (e.g. AZFD0010)...",
  "Enter an app setting (e.g. ENABLE_ORYX_BUILD)...",
  "Enter an error code, app setting, or Azure Functions question...",
];

const MODE_LABELS: Record<RetrievalMode, string> = {
  hybrid_reranked: "Hybrid + Reranked",
  hybrid: "Hybrid",
  dense_only: "Dense",
  sparse_only: "Sparse",
};

const MODE_OPTIONS: GlideSelectOption<RetrievalMode>[] = [
  { value: "hybrid_reranked", label: "Hybrid + Reranked", tag: "Best" },
  { value: "hybrid", label: "Hybrid", tag: "RRF" },
  { value: "dense_only", label: "Dense", tag: "Vector" },
  { value: "sparse_only", label: "Sparse", tag: "BM25" },
];

function statusChipClass(status: VerificationStatus): string {
  switch (status) {
    case "verified":
      return "chip-verified";
    case "contradicted":
      return "chip-contradicted";
    case "invalid_id":
      return "chip-invalid";
    default:
      return "chip-unsupported";
  }
}

function formatStatusLabel(status: VerificationStatus): string {
  if (status === "invalid_id") return "invalid";
  return status;
}

function buildCitationStatusMap(
  verifications: ClaimVerification[]
): Record<number, VerificationStatus> {
  const rank: Record<VerificationStatus, number> = {
    contradicted: 4,
    invalid_id: 3,
    unsupported: 2,
    verified: 1,
  };
  const out: Record<number, VerificationStatus> = {};
  for (const cv of verifications) {
    for (const cid of cv.cited_ids) {
      const perCit = cv.per_citation_status[String(cid)] ?? cv.status;
      if (!out[cid] || rank[perCit] > rank[out[cid]]) {
        out[cid] = perCit;
      }
    }
    for (const inv of cv.invalid_ids) {
      out[inv] = "invalid_id";
    }
  }
  return out;
}

function ConfidenceBar({
  label,
  value,
  tone = "accent",
}: {
  label: string;
  value: number;
  tone?: "accent" | "verified" | "contradicted";
}) {
  const pct = Math.max(0, Math.min(100, Math.round(value * 100)));
  const fill =
    tone === "verified"
      ? "bg-[var(--verified)]"
      : tone === "contradicted"
        ? "bg-[var(--contradicted)]"
        : "bg-[var(--accent)]";
  return (
    <div>
      <div className="mb-1 flex items-center justify-between">
        <span className="mono-label">{label}</span>
        <span className="font-mono text-xs font-medium text-[var(--ink)]">
          {value.toFixed(2)}
        </span>
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--border-subtle)]">
        <div className={`h-full rounded-full transition-all ${fill}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function AnswerCard({
  title,
  resp,
}: {
  title: string;
  resp: AskResponse;
}) {
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [selectedCitation, setSelectedCitation] = useState<number | null>(null);
  const statusMap = buildCitationStatusMap(resp.claim_verifications);

  const handleCitationClick = (cid: number) => {
    setDrawerOpen(true);
    setSelectedCitation(cid);
    const el = document.getElementById(`chunk-${resp.mode}-${cid}`);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  const renderInlineAnswer = (text: string) => {
    const parts = text.split(/(\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\])/g);
    return parts.map((part, idx) => {
      const m = part.match(/^\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]$/);
      if (!m) return <span key={idx}>{part}</span>;
      const ids = m[1]
        .split(/[,;]/)
        .map((s) => Number(s.trim()))
        .filter((n) => !Number.isNaN(n));
      return (
        <span key={idx} className="inline-flex items-center gap-0.5 align-baseline">
          {ids.map((id) => {
            const st = statusMap[id] ?? "unsupported";
            return (
              <button
                key={`${idx}-${id}`}
                type="button"
                onClick={() => handleCitationClick(id)}
                title={`Jump to source [${id}] (${formatStatusLabel(st)})`}
                className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 font-mono text-[0.6875rem] font-medium transition hover:opacity-80 ${statusChipClass(st)}`}
              >
                [{id}]
              </button>
            );
          })}
        </span>
      );
    });
  };

  return (
    <div className="panel flex flex-col overflow-hidden">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface-subtle)] px-4 py-2.5">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold text-[var(--ink)]">{title}</span>
          {resp.model_used && (
            <span className="rounded bg-[var(--accent-soft)] px-1.5 py-0.5 font-mono text-[0.6875rem] text-[var(--accent)]">
              {resp.model_used}
            </span>
          )}
        </div>
        {resp.abstained ? (
          <span className="chip-unsupported inline-flex items-center gap-1 rounded px-2 py-0.5 font-mono text-[0.6875rem] font-medium">
            <AlertTriangle className="h-3 w-3" />
            Abstained
          </span>
        ) : resp.model_used === "Local BM25" ? (
          <span className="inline-flex items-center rounded border border-[var(--border)] bg-[var(--surface-muted)] px-2 py-0.5 font-mono text-[0.6875rem] font-medium text-[var(--ink-body)]">
            Excerpts Only
          </span>
        ) : (
          <span className="chip-verified inline-flex items-center gap-1 rounded px-2 py-0.5 font-mono text-[0.6875rem] font-medium">
            <ShieldCheck className="h-3 w-3" />
            Grounded
          </span>
        )}
      </div>

      {/* Answer / Abstention body */}
      <div className="space-y-4 p-4">
        {resp.abstained ? (
          <div className="rounded border border-[var(--unsupported-border)] bg-[var(--unsupported-bg)] p-3.5 text-sm text-[var(--unsupported-ink)]">
            <p className="font-medium text-[var(--ink)]">Insufficient evidence in indexed docs</p>
            <p className="mt-1 text-[0.8125rem] leading-relaxed">{resp.abstention_reason}</p>
            {resp.suggested_docs.length > 0 && (
              <div className="mt-3">
                <p className="mono-label mb-1.5 text-[var(--unsupported-ink)]">
                  Closest documents checked
                </p>
                <ul className="space-y-1 font-mono text-xs">
                  {resp.suggested_docs.map((doc, i) => (
                    <li key={i} className="flex items-center justify-between gap-2">
                      <span className="truncate">
                        {doc.source_file}
                        {doc.section_path ? ` — ${doc.section_path}` : ""}
                      </span>
                      {doc.rerank_prob !== null && (
                        <span className="shrink-0 text-[var(--unsupported)]">
                          {Math.round(doc.rerank_prob * 100)}%
                        </span>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        ) : (
          <div className="whitespace-pre-wrap text-[0.875rem] leading-7 text-[var(--ink)]">
            {renderInlineAnswer(resp.answer)}
          </div>
        )}

        {/* Confidence breakdown bars (hidden for honest local BM25 results) */}
        {resp.model_used !== "Local BM25" && (
          <div className="grid grid-cols-2 gap-3 rounded border border-[var(--border)] bg-[var(--surface-subtle)] p-3 sm:grid-cols-4">
            <ConfidenceBar label="Retrieval" value={resp.confidence.retrieval} />
            <ConfidenceBar
              label="Citation Cov"
              value={resp.confidence.citation_coverage}
              tone="verified"
            />
            <ConfidenceBar
              label="Penalty"
              value={resp.confidence.contradiction_penalty}
              tone="contradicted"
            />
            <ConfidenceBar label="Composite" value={resp.confidence.composite} />
          </div>
        )}

        {/* Claim verification list */}
        {resp.claim_verifications.length > 0 && (
          <div className="space-y-1.5">
            <div className="mono-label">
              Claim Checks ({resp.claim_verifications.length})
            </div>
            <div className="divide-y divide-[var(--border-subtle)] rounded border border-[var(--border)]">
              {resp.claim_verifications.map((cv, i) => (
                <div key={i} className="flex items-start justify-between gap-3 px-3 py-2 text-xs">
                  <div className="flex items-start gap-2">
                    <span
                      className={`mt-0.5 shrink-0 rounded px-1.5 py-0.5 font-mono text-[0.625rem] font-semibold uppercase ${statusChipClass(cv.status)}`}
                    >
                      {formatStatusLabel(cv.status)}
                    </span>
                    <span className="leading-relaxed text-[var(--ink)]">{cv.claim_text}</span>
                  </div>
                  {cv.nli_probs && (
                    <span className="shrink-0 font-mono text-[0.6875rem] text-[var(--ink-muted)]">
                      {Math.round(cv.nli_probs.entailment * 100)}%
                    </span>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Expandable Sources Drawer */}
        <div className="rounded border border-[var(--border)]">
          <button
            type="button"
            onClick={() => setDrawerOpen((o) => !o)}
            className="flex w-full items-center justify-between bg-[var(--surface-subtle)] px-3 py-2 text-left"
          >
            <span className="mono-label">Sources ({resp.citations.length})</span>
            {drawerOpen ? (
              <ChevronUp className="h-4 w-4 text-[var(--ink-muted)]" />
            ) : (
              <ChevronDown className="h-4 w-4 text-[var(--ink-muted)]" />
            )}
          </button>
          {drawerOpen && (
            <div className="divide-y divide-[var(--border-subtle)]">
              {resp.citations.map((c) => {
                const isSelected = selectedCitation === c.id;
                return (
                  <div
                    key={c.chunk_id}
                    id={`chunk-${resp.mode}-${c.id}`}
                    className={`p-3 text-xs transition ${isSelected ? "bg-[var(--accent-soft)]" : "bg-[var(--surface)]"
                      }`}
                  >
                    <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="rounded bg-[var(--badge-dark-bg)] px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold text-[var(--badge-dark-ink)]">
                          [{c.id}]
                        </span>
                        <span className="font-mono font-medium text-[var(--ink)]">
                          {c.source_file}
                        </span>
                        {c.pivot_scope && (
                          <span className="rounded border border-[var(--pivot-border)] bg-[var(--pivot-bg)] px-1.5 py-0.5 font-mono text-[0.625rem] text-[var(--accent)]">
                            {c.pivot_scope}
                          </span>
                        )}
                        {c.ms_date && (
                          <span className="font-mono text-[0.625rem] text-[var(--ink-muted)]">
                            {c.ms_date}
                          </span>
                        )}
                      </div>
                      {c.source_url && (
                        <a
                          href={c.source_url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 font-mono text-[0.6875rem] text-[var(--accent)] hover:underline"
                        >
                          Learn <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                    </div>
                    <div className="mb-2 flex flex-wrap gap-2 font-mono text-[0.6875rem] text-[var(--ink-muted)]">
                      {resp.model_used !== "Local BM25" && (
                        <span>Dense #{c.dense_rank ?? "—"}</span>
                      )}
                      <span>BM25 #{c.sparse_rank ?? "—"}</span>
                      {c.rrf_score !== null && <span>RRF {c.rrf_score.toFixed(4)}</span>}
                      {c.rerank_prob !== null && (
                        <span>Score {Math.round(c.rerank_prob * 100)}%</span>
                      )}
                    </div>
                    <p className="mb-1 font-mono text-[0.625rem] text-[var(--ink-muted)]">
                      {c.section_path}
                    </p>
                    <p className="whitespace-pre-wrap leading-relaxed text-[var(--ink-body)]">
                      {c.text}
                    </p>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Latency footer */}
      <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-[var(--border)] bg-[var(--surface-subtle)] px-4 py-2 font-mono text-[0.6875rem] text-[var(--ink-muted)]">
        <span>Retrieve {Math.round(resp.latency_ms.retrieve_ms)} ms</span>
        <span>Rerank {Math.round(resp.latency_ms.rerank_ms)} ms</span>
        <span>Generate {Math.round(resp.latency_ms.llm_ms)} ms</span>
        <span>Verify {Math.round(resp.latency_ms.verify_ms)} ms</span>
        <span className="ml-auto font-semibold text-[var(--ink)]">
          {(resp.latency_ms.total_ms / 1000).toFixed(2)} s
        </span>
      </div>
    </div>
  );
}

export default function AskView() {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_reranked");
  const [compare, setCompare] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [primary, setPrimary] = useState<AskResponse | null>(null);
  const [baseline, setBaseline] = useState<AskResponse | null>(null);
  const [samples, setSamples] = useState<AskSnapshotEntry[]>([]);

  useEffect(() => {
    if (!IS_DEMO_MODE) return;
    getDemoSampleQueries()
      .then(setSamples)
      .catch(() => setSamples([]));
  }, []);

  const runQuery = async (rawQuestion: string) => {
    const trimmed = rawQuestion.trim();
    if (!trimmed) return;
    setLoading(true);
    setError(null);
    setPrimary(null);
    setBaseline(null);

    try {
      if (compare) {
        const [hyb, dense] = await Promise.all([
          askQuestion({
            question: trimmed,
            mode: "hybrid_reranked",
            chunking_strategy: "recursive_header",
            top_k: 5,
            dense_weight: 0.6,
            sparse_weight: 0.4,
          }),
          askQuestion({
            question: trimmed,
            mode: "dense_only",
            chunking_strategy: "recursive_header",
            top_k: 5,
            dense_weight: 1.0,
            sparse_weight: 0.0,
          }),
        ]);
        setPrimary(hyb);
        setBaseline(dense);
      } else {
        const res = await askQuestion({
          question: trimmed,
          mode,
          chunking_strategy: "recursive_header",
          top_k: 5,
          dense_weight: 0.6,
          sparse_weight: 0.4,
        });
        setPrimary(res);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await runQuery(question);
  };

  return (
    <div className="space-y-5">
      <form onSubmit={handleSubmit} className="panel p-4">
        <div className="flex flex-col gap-3 sm:flex-row">
          <div className="relative flex-1">
            {!question && (
              <div
                aria-hidden="true"
                className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 max-w-[calc(100%-1.75rem)] overflow-hidden text-ellipsis whitespace-nowrap text-sm text-[var(--ink-muted)]"
              >
                <TextSwap phrases={PLACEHOLDER_PHRASES} intervalMs={3200} swapDurationMs={150} />
              </div>
            )}
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              aria-label="Enter an error code, app setting, or Azure Functions question"
              className="w-full rounded border border-[var(--input-border)] bg-[var(--surface)] px-3.5 py-2.5 text-sm text-[var(--ink)] outline-none transition focus:border-[var(--accent)] focus:ring-2 focus:ring-[var(--accent)]/20"
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center justify-center gap-2 rounded bg-[var(--accent)] px-5 py-2.5 text-sm font-medium text-[var(--accent-fg)] transition hover:bg-[var(--accent-hover)] disabled:opacity-60"
          >
            <Search className="h-4 w-4" />
            {loading ? "Running..." : "Ask"}
          </button>
        </div>

        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {IS_DEMO_MODE &&
              samples.map((s) => (
                <button
                  key={s.question}
                  type="button"
                  disabled={loading}
                  onClick={() => {
                    setQuestion(s.question);
                    void runQuery(s.question);
                  }}
                  title={s.question}
                  className="rounded-full border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 py-1 text-[0.6875rem] font-medium text-[var(--ink-body)] transition hover:border-[var(--accent)] hover:text-[var(--ink)] disabled:opacity-50"
                >
                  {s.label ?? s.question}
                </button>
              ))}
          </div>
          <div className="ml-auto flex flex-wrap items-center gap-3">
          {!compare && (
            <GlideSelect<RetrievalMode>
              options={MODE_OPTIONS}
              value={mode}
              onChange={(val) => setMode(val)}
              ariaLabel="Retrieval mode"
              showTags
              accentColor="var(--accent)"
              surfaceColor="var(--surface)"
              highlightColor="var(--surface-muted)"
              textColor="var(--ink)"
              size="md"
              radius={12}
              menuWidth={256}
              placement="bottom"
              align="right"
              popDuration={180}
              glideDuration={220}
              rememberPosition
              disabled={false}
            />
          )}
          <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-[var(--ink)]">
            <input
              type="checkbox"
              checked={compare}
              onChange={(e) => setCompare(e.target.checked)}
              className="h-3.5 w-3.5 accent-[var(--accent)]"
            />
            <SplitSquareHorizontal className="h-3.5 w-3.5 text-[var(--accent)]" />
            Compare
          </label>
          </div>
        </div>
      </form>

      {error && (
        <div className="chip-contradicted rounded px-4 py-3 text-sm">{error}</div>
      )}

      {primary && (
        <div
          className={`grid gap-5 ${
            compare && baseline && primary.model_used !== "Local BM25"
              ? "lg:grid-cols-2"
              : "grid-cols-1"
          }`}
        >
          <AnswerCard
            title={
              primary.model_used === "Local BM25"
                ? "Local BM25"
                : compare
                  ? "Hybrid + Reranked"
                  : MODE_LABELS[primary.mode]
            }
            resp={primary}
          />
          {compare && baseline && primary.model_used !== "Local BM25" && (
            <AnswerCard title="Dense" resp={baseline} />
          )}
        </div>
      )}
    </div>
  );
}
