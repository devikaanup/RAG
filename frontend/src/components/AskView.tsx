import { useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  Search,
  ShieldCheck,
  SplitSquareHorizontal,
} from "lucide-react";
import { askQuestion } from "../api";
import type {
  AskResponse,
  ChunkingStrategy,
  ClaimVerification,
  RetrievalMode,
  VerificationStatus,
} from "../types";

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
                title={`Jump to chunk [${id}] (${st})`}
                className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 font-mono text-[11px] font-medium transition hover:opacity-80 ${statusChipClass(st)}`}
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
          <span className="font-mono text-xs font-semibold text-[var(--ink)]">{title}</span>
          <span className="rounded bg-[var(--surface-muted)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
            {resp.chunking_strategy}
          </span>
          {resp.model_used && (
            <span className="rounded bg-[var(--accent-soft)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--accent)]">
              {resp.model_used}
            </span>
          )}
        </div>
        {resp.abstained ? (
          <span className="chip-unsupported inline-flex items-center gap-1 rounded px-2 py-0.5 font-mono text-[11px] font-medium">
            <AlertTriangle className="h-3 w-3" />
            ABSTAINED (0 LLM calls)
          </span>
        ) : (
          <span className="chip-verified inline-flex items-center gap-1 rounded px-2 py-0.5 font-mono text-[11px] font-medium">
            <ShieldCheck className="h-3 w-3" />
            GROUNDED
          </span>
        )}
      </div>

      {/* Answer / Abstention body */}
      <div className="space-y-4 p-4">
        {resp.abstained ? (
          <div className="rounded border border-[var(--unsupported-border)] bg-[var(--unsupported-bg)] p-3.5 text-sm text-[var(--unsupported-ink)]">
            <p className="font-medium text-[var(--ink)]">Pre-LLM abstention gate triggered</p>
            <p className="mt-1 text-[13px] leading-relaxed">{resp.abstention_reason}</p>
            {resp.suggested_docs.length > 0 && (
              <div className="mt-3">
                <p className="mono-label mb-1.5 text-[var(--unsupported-ink)]">
                  Top candidates checked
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
                          p={doc.rerank_prob.toFixed(4)}
                        </span>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        ) : (
          <div className="whitespace-pre-wrap text-[14px] leading-7 text-[var(--ink)]">
            {renderInlineAnswer(resp.answer)}
          </div>
        )}

        {/* Confidence breakdown bars */}
        <div className="grid grid-cols-2 gap-3 rounded border border-[var(--border)] bg-[var(--surface-subtle)] p-3 sm:grid-cols-4">
          <ConfidenceBar label="Retrieval" value={resp.confidence.retrieval} />
          <ConfidenceBar
            label="Citation Cov"
            value={resp.confidence.citation_coverage}
            tone="verified"
          />
          <ConfidenceBar
            label="Contra Penalty"
            value={resp.confidence.contradiction_penalty}
            tone="contradicted"
          />
          <ConfidenceBar label="Composite" value={resp.confidence.composite} />
        </div>

        {/* Claim verification list */}
        {resp.claim_verifications.length > 0 && (
          <div className="space-y-1.5">
            <div className="mono-label">
              NLI Claim Verifications ({resp.claim_verifications.length})
            </div>
            <div className="divide-y divide-[var(--border-subtle)] rounded border border-[var(--border)]">
              {resp.claim_verifications.map((cv, i) => (
                <div key={i} className="flex items-start justify-between gap-3 px-3 py-2 text-xs">
                  <div className="flex items-start gap-2">
                    <span
                      className={`mt-0.5 shrink-0 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${statusChipClass(cv.status)}`}
                    >
                      {cv.status}
                    </span>
                    <span className="leading-relaxed text-[var(--ink)]">{cv.claim_text}</span>
                  </div>
                  {cv.nli_probs && (
                    <span className="shrink-0 font-mono text-[11px] text-[var(--ink-muted)]">
                      e={cv.nli_probs.entailment.toFixed(2)} c=
                      {cv.nli_probs.contradiction.toFixed(2)}
                    </span>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Expandable Retrieved Chunks Drawer */}
        <div className="rounded border border-[var(--border)]">
          <button
            type="button"
            onClick={() => setDrawerOpen((o) => !o)}
            className="flex w-full items-center justify-between bg-[var(--surface-subtle)] px-3 py-2 text-left"
          >
            <span className="mono-label">Retrieved Chunks ({resp.citations.length})</span>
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
                    className={`p-3 text-xs transition ${
                      isSelected ? "bg-[var(--accent-soft)]" : "bg-[var(--surface)]"
                    }`}
                  >
                    <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="rounded bg-[var(--badge-dark-bg)] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--badge-dark-ink)]">
                          [{c.id}]
                        </span>
                        <span className="font-mono font-medium text-[var(--ink)]">
                          {c.source_file}
                        </span>
                        {c.pivot_scope && (
                          <span className="rounded border border-[var(--pivot-border)] bg-[var(--pivot-bg)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--accent)]">
                            pivot: {c.pivot_scope}
                          </span>
                        )}
                        {c.ms_date && (
                          <span className="font-mono text-[10px] text-[var(--ink-muted)]">
                            {c.ms_date}
                          </span>
                        )}
                      </div>
                      {c.source_url && (
                        <a
                          href={c.source_url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 font-mono text-[11px] text-[var(--accent)] hover:underline"
                        >
                          Learn <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                    </div>
                    <div className="mb-2 flex flex-wrap gap-2 font-mono text-[11px] text-[var(--ink-muted)]">
                      <span>d#{c.dense_rank ?? "—"}</span>
                      <span>s#{c.sparse_rank ?? "—"}</span>
                      <span>rrf={c.rrf_score !== null ? c.rrf_score.toFixed(5) : "—"}</span>
                      <span>z={c.rerank_logit !== null ? c.rerank_logit.toFixed(2) : "—"}</span>
                      <span>p={c.rerank_prob !== null ? c.rerank_prob.toFixed(4) : "—"}</span>
                    </div>
                    <p className="mb-1 font-mono text-[10px] text-[var(--ink-muted)]">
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
      <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-[var(--border)] bg-[var(--surface-subtle)] px-4 py-2 font-mono text-[11px] text-[var(--ink-muted)]">
        <span>retrieve {resp.latency_ms.retrieve_ms.toFixed(1)}ms</span>
        <span>rerank {resp.latency_ms.rerank_ms.toFixed(1)}ms</span>
        <span>llm {resp.latency_ms.llm_ms.toFixed(1)}ms</span>
        <span>verify {resp.latency_ms.verify_ms.toFixed(1)}ms</span>
        <span className="ml-auto font-semibold text-[var(--ink)]">
          total {resp.latency_ms.total_ms.toFixed(1)}ms
        </span>
      </div>
    </div>
  );
}

export default function AskView() {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_reranked");
  const [strategy, setStrategy] = useState<ChunkingStrategy>("recursive_header");
  const [compare, setCompare] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [primary, setPrimary] = useState<AskResponse | null>(null);
  const [baseline, setBaseline] = useState<AskResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    setLoading(true);
    setError(null);
    setPrimary(null);
    setBaseline(null);

    try {
      if (compare) {
        const [hyb, dense] = await Promise.all([
          askQuestion({
            question: question.trim(),
            mode: "hybrid_reranked",
            chunking_strategy: strategy,
            top_k: 5,
            dense_weight: 0.6,
            sparse_weight: 0.4,
          }),
          askQuestion({
            question: question.trim(),
            mode: "dense_only",
            chunking_strategy: strategy,
            top_k: 5,
            dense_weight: 1.0,
            sparse_weight: 0.0,
          }),
        ]);
        setPrimary(hyb);
        setBaseline(dense);
      } else {
        const res = await askQuestion({
          question: question.trim(),
          mode,
          chunking_strategy: strategy,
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

  return (
    <div className="space-y-5">
      <form onSubmit={handleSubmit} className="panel p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="mono-label">Query &amp; Retrieval Controls</span>
          <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-[var(--ink)]">
            <input
              type="checkbox"
              checked={compare}
              onChange={(e) => setCompare(e.target.checked)}
              className="h-3.5 w-3.5 accent-[var(--accent)]"
            />
            <SplitSquareHorizontal className="h-3.5 w-3.5 text-[var(--accent)]" />
            Side-by-side (`hybrid_reranked` vs `dense_only`)
          </label>
        </div>

        <div className="flex flex-col gap-3 sm:flex-row">
          <div className="relative flex-1">
            {!question && (
              <p
                aria-hidden="true"
                className="shimmer-text pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 truncate max-w-[calc(100%-1.75rem)]"
                data-text="Tell me about your challenges "
              >
                Tell me about your challenges or upload file
              </p>
            )}
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              aria-label="Tell me about your challenges or upload file"
              className="w-full rounded border border-[var(--input-border)] bg-[var(--surface)] px-3.5 py-2.5 text-sm text-[var(--ink)] outline-none transition focus:border-[var(--accent)] focus:ring-2 focus:ring-[var(--accent)]/20"
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center justify-center gap-2 rounded bg-[var(--accent)] px-5 py-2.5 text-sm font-medium text-white transition hover:bg-[var(--accent-hover)] disabled:opacity-60"
          >
            <Search className="h-4 w-4" />
            {loading ? "Running..." : "Ask"}
          </button>
        </div>

        <div className="mt-3 flex flex-wrap items-center justify-end gap-3">

          <div className="flex items-center gap-2 font-mono text-xs">
            {!compare && (
              <select
                value={mode}
                onChange={(e) => setMode(e.target.value as RetrievalMode)}
                className="rounded border border-[var(--input-border)] bg-[var(--surface)] px-2 py-1 text-[var(--ink)]"
              >
                <option value="hybrid_reranked">hybrid_reranked</option>
                <option value="hybrid">hybrid</option>
                <option value="dense_only">dense_only</option>
                <option value="sparse_only">sparse_only</option>
              </select>
            )}
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as ChunkingStrategy)}
              className="rounded border border-[var(--input-border)] bg-[var(--surface)] px-2 py-1 text-[var(--ink)]"
            >
              <option value="recursive_header">recursive_header</option>
              <option value="fixed">fixed</option>
              <option value="semantic">semantic</option>
            </select>
          </div>
        </div>
      </form>

      {error && (
        <div className="chip-contradicted rounded px-4 py-3 text-sm">{error}</div>
      )}

      {primary && (
        <div className={`grid gap-5 ${compare && baseline ? "lg:grid-cols-2" : "grid-cols-1"}`}>
          <AnswerCard title={compare ? "hybrid_reranked" : primary.mode} resp={primary} />
          {compare && baseline && (
            <AnswerCard title="dense_only (no reranker gate)" resp={baseline} />
          )}
        </div>
      )}
    </div>
  );
}
