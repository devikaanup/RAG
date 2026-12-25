import { useEffect, useState } from "react";
import { fetchLatestEval } from "../api";
import type { EvalReport } from "../types";

function fmt(val: number | null | undefined, digits = 4): string {
  return val === null || val === undefined ? "—" : val.toFixed(digits);
}

function fmtDelta(val: number | null | undefined): string {
  if (val === null || val === undefined) return "—";
  const prefix = val > 0 ? "+" : "";
  return `${prefix}${val.toFixed(4)}`;
}

export default function EvalView() {
  const [report, setReport] = useState<EvalReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedRunIdx, setSelectedRunIdx] = useState(0);

  useEffect(() => {
    fetchLatestEval()
      .then((data) => {
        setReport(data);
        const hybIdx = data.runs.findIndex((r) => r.mode === "hybrid_reranked");
        if (hybIdx >= 0) setSelectedRunIdx(hybIdx);
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  if (error) {
    return (
      <div className="chip-contradicted rounded px-4 py-3 text-sm">
        Could not load eval report: {error}
      </div>
    );
  }
  if (!report) {
    return (
      <div className="panel p-6 text-sm text-[var(--ink-muted)]">
        Loading latest evaluation report...
      </div>
    );
  }

  const activeRun = report.runs[selectedRunIdx] ?? report.runs[0];
  const sweep = report.logit_sweep;

  return (
    <div className="space-y-5">
      {/* Meta header */}
      <div className="panel flex flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3 text-xs text-[var(--ink)]">
        <div>
          <span className="mono-label mr-2">Generated</span>
          <span className="font-mono">{report.generated_at_utc}</span>
        </div>
        <div>
          <span className="mono-label mr-2">Golden QA</span>
          <span className="font-mono font-semibold">{report.golden_qa_count}</span>
        </div>
        <div>
          <span className="mono-label mr-2">Reranker</span>
          <span className="font-mono">
            {String(report.config.reranker_model)} (shift=
            {String(report.config.reranker_logit_shift)})
          </span>
        </div>
        <div>
          <span className="mono-label mr-2">Threshold</span>
          <span className="font-mono">{String(report.config.abstention_threshold)}</span>
        </div>
        <div>
          <span className="mono-label mr-2">Judge</span>
          <span className="font-mono">{report.skip_judge ? "skipped (0 LLM)" : "enabled"}</span>
        </div>
      </div>

      {/* Overall Ablation */}
      <div className="panel overflow-x-auto">
        <div className="border-b border-[var(--border)] bg-[var(--surface-subtle)] px-4 py-2.5">
          <span className="mono-label">Overall Retrieval &amp; Abstention Ablation</span>
        </div>
        <table className="w-full min-w-[880px] text-left text-xs text-[var(--ink-body)]">
          <thead className="border-b border-[var(--border)] bg-[var(--surface-subtle)]">
            <tr>
              <th className="mono-label px-4 py-2">Strategy</th>
              <th className="mono-label px-3 py-2">Mode</th>
              <th className="mono-label px-2.5 py-2 text-right">R@5</th>
              <th className="mono-label px-2.5 py-2 text-right">R@10</th>
              <th className="mono-label px-2.5 py-2 text-right">MRR</th>
              <th className="mono-label px-2.5 py-2 text-right">NDCG@5</th>
              <th className="mono-label px-2.5 py-2 text-right">Term@5</th>
              <th className="mono-label px-2.5 py-2 text-right">OOS Abs</th>
              <th className="mono-label px-2.5 py-2 text-right">Abs P</th>
              <th className="mono-label px-2.5 py-2 text-right">False Abs</th>
              <th className="mono-label px-2.5 py-2 text-right">Ret ms</th>
              <th className="mono-label px-3 py-2 text-right">Rerank ms</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)] font-mono">
            {report.runs.map((run, i) => {
              const s = run.summary;
              const ab = s.abstention;
              const isBestAbs = ab.oos_total > 0 && ab.oos_tp === ab.oos_total;
              return (
                <tr
                  key={`${run.strategy}-${run.mode}`}
                  onClick={() => setSelectedRunIdx(i)}
                  className={`cursor-pointer transition hover:bg-[var(--surface-subtle)] ${
                    i === selectedRunIdx ? "bg-[var(--accent-soft)]" : ""
                  }`}
                >
                  <td className="px-4 py-2.5">{run.strategy}</td>
                  <td className="px-3 py-2.5 font-semibold text-[var(--ink)]">{run.mode}</td>
                  <td className="px-2.5 py-2.5 text-right">{fmt(s.recall_at_5)}</td>
                  <td className="px-2.5 py-2.5 text-right">{fmt(s.recall_at_10)}</td>
                  <td className="px-2.5 py-2.5 text-right">{fmt(s.mrr)}</td>
                  <td className="px-2.5 py-2.5 text-right">{fmt(s.ndcg_at_5)}</td>
                  <td className="px-2.5 py-2.5 text-right">{fmt(s.term_hit_rate)}</td>
                  <td
                    className={`px-2.5 py-2.5 text-right font-semibold ${
                      isBestAbs ? "text-[var(--verified)]" : "text-[var(--ink-muted)]"
                    }`}
                  >
                    {ab.oos_tp}/{ab.oos_total}
                  </td>
                  <td className="px-2.5 py-2.5 text-right">{fmt(ab.precision)}</td>
                  <td className="px-2.5 py-2.5 text-right">{fmt(ab.false_abstention_rate)}</td>
                  <td className="px-2.5 py-2.5 text-right">
                    {s.latency_ms.retrieve_mean.toFixed(1)}
                  </td>
                  <td className="px-3 py-2.5 text-right">
                    {s.latency_ms.rerank_mean.toFixed(1)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Deltas & Logit Separation */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="panel overflow-hidden">
          <div className="border-b border-[var(--border)] bg-[var(--surface-subtle)] px-4 py-2.5">
            <span className="mono-label">hybrid_reranked vs dense_only Deltas</span>
          </div>
          <table className="w-full text-left text-xs text-[var(--ink-body)]">
            <thead className="border-b border-[var(--border)] bg-[var(--surface-subtle)]">
              <tr>
                <th className="mono-label px-4 py-2">Scope</th>
                <th className="mono-label px-3 py-2 text-right">Δ Recall@5</th>
                <th className="mono-label px-3 py-2 text-right">Δ MRR</th>
                <th className="mono-label px-4 py-2 text-right">Δ NDCG@5</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)] font-mono">
              {Object.entries(report.deltas).flatMap(([strat, scopes]) =>
                Object.entries(scopes).map(([scope, vals]) => (
                  <tr key={`${strat}-${scope}`}>
                    <td className="px-4 py-2 text-[var(--ink)]">{scope}</td>
                    <td className="px-3 py-2 text-right">{fmtDelta(vals.recall_at_5)}</td>
                    <td className="px-3 py-2 text-right">{fmtDelta(vals.mrr)}</td>
                    <td className="px-4 py-2 text-right">{fmtDelta(vals.ndcg_at_5)}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {sweep && (
          <div className="panel p-4">
            <div className="mb-3 flex items-center justify-between">
              <span className="mono-label">Ettin Logit Separation (30 Queries)</span>
              <span
                className={`rounded px-2 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                  sweep.overlap_detected ? "chip-contradicted" : "chip-verified"
                }`}
              >
                {sweep.overlap_detected ? "Overlap" : "Zero Overlap"}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-3 text-xs">
              <div className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] p-2.5">
                <div className="mono-label">Max OOS Logit</div>
                <div className="mt-1 font-mono text-base font-semibold text-[var(--contradicted)]">
                  {fmt(sweep.max_out_of_scope_logit)}
                </div>
              </div>
              <div className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] p-2.5">
                <div className="mono-label">Midpoint Gate</div>
                <div className="mt-1 font-mono text-base font-semibold text-[var(--accent)]">
                  {fmt(sweep.suggested_midpoint_logit)}
                </div>
              </div>
              <div className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] p-2.5">
                <div className="mono-label">Min Answerable</div>
                <div className="mt-1 font-mono text-base font-semibold text-[var(--verified)]">
                  {fmt(sweep.min_answerable_logit)}
                </div>
              </div>
            </div>
            <p className="mt-3 text-xs text-[var(--ink-muted)]">
              `shift={sweep.logit_shift_used}` maps midpoint `{fmt(sweep.suggested_midpoint_logit)}`{" "}
              to <span className="font-mono">prob≈{sweep.abstention_threshold_prob}</span>.
            </p>
          </div>
        )}
      </div>

      {/* Per-category breakdown */}
      {activeRun && (
        <div className="panel overflow-x-auto">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface-subtle)] px-4 py-2.5">
            <span className="mono-label">
              Per-Category Breakdown — {activeRun.strategy} / {activeRun.mode}
            </span>
            <div className="flex flex-wrap gap-1">
              {report.runs.map((r, i) => (
                <button
                  key={`${r.strategy}-${r.mode}`}
                  type="button"
                  onClick={() => setSelectedRunIdx(i)}
                  className={`rounded px-2 py-0.5 font-mono text-[11px] ${
                    i === selectedRunIdx
                      ? "bg-[var(--badge-dark-bg)] text-[var(--badge-dark-ink)]"
                      : "bg-[var(--surface)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  {r.mode}
                </button>
              ))}
            </div>
          </div>
          <table className="w-full min-w-[720px] text-left text-xs text-[var(--ink-body)]">
            <thead className="border-b border-[var(--border)] bg-[var(--surface-subtle)]">
              <tr>
                <th className="mono-label px-4 py-2">Category</th>
                <th className="mono-label px-3 py-2 text-right">N</th>
                <th className="mono-label px-3 py-2 text-right">Recall@5</th>
                <th className="mono-label px-3 py-2 text-right">Recall@10</th>
                <th className="mono-label px-3 py-2 text-right">MRR</th>
                <th className="mono-label px-3 py-2 text-right">NDCG@5</th>
                <th className="mono-label px-3 py-2 text-right">Term@5</th>
                <th className="mono-label px-4 py-2 text-right">Abstained</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)] font-mono">
              {Object.entries(activeRun.summary.categories).map(([cat, cm]) => (
                <tr key={cat}>
                  <td className="px-4 py-2 font-medium text-[var(--ink)]">{cat}</td>
                  <td className="px-3 py-2 text-right">{cm.count}</td>
                  <td className="px-3 py-2 text-right">{fmt(cm.recall_at_5)}</td>
                  <td className="px-3 py-2 text-right">{fmt(cm.recall_at_10)}</td>
                  <td className="px-3 py-2 text-right">{fmt(cm.mrr)}</td>
                  <td className="px-3 py-2 text-right">{fmt(cm.ndcg_at_5)}</td>
                  <td className="px-3 py-2 text-right">{fmt(cm.term_hit_rate)}</td>
                  <td className="px-4 py-2 text-right">{cm.abstained_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
