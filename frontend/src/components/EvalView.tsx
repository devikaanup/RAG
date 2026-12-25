import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { fetchLatestEval } from "../api";
import type { EvalReport } from "../types";
import RubberSegment from "./RubberSegment";

const MODE_LABELS: Record<string, string> = {
  dense_only: "Dense",
  sparse_only: "Sparse",
  hybrid: "Hybrid",
  hybrid_reranked: "Hybrid + Reranked",
};

const MODE_PILLS: Record<string, string> = {
  dense_only: "Dense",
  sparse_only: "Sparse",
  hybrid: "Hybrid",
  hybrid_reranked: "Reranked",
};

const CATEGORY_LABELS: Record<string, string> = {
  exact_identifier_lookup: "Exact Lookup",
  plan_pivot_disambiguation: "Plan Pivot",
  semantic_paraphrase: "Semantic",
  multi_hop: "Multi-Hop",
  recent_2026_grounding: "2026 Grounding",
  out_of_scope_abstention: "Out of Scope",
  ambiguous_or_partial: "Ambiguous",
};

function fmtPct(val: number | null | undefined): string {
  return val === null || val === undefined ? "—" : `${(val * 100).toFixed(1)}%`;
}

function fmtNum(val: number | null | undefined): string {
  return val === null || val === undefined ? "—" : val.toFixed(2);
}

function fmtLatency(retrieveMs: number, rerankMs: number): string {
  const total = retrieveMs + rerankMs;
  if (total < 10) return `${total.toFixed(1)} ms`;
  return `${Math.round(total)} ms`;
}

export default function EvalView() {
  const [report, setReport] = useState<EvalReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedRunIdx, setSelectedRunIdx] = useState(0);
  const [hoveredRunIdx, setHoveredRunIdx] = useState<number | null>(null);
  const [hoverBand, setHoverBand] = useState<{ y: number; h: number; visible: boolean }>({
    y: 0,
    h: 0,
    visible: false,
  });
  const [selectedBand, setSelectedBand] = useState<{ y: number; h: number; visible: boolean }>({
    y: 0,
    h: 0,
    visible: false,
  });

  const tableWrapRef = useRef<HTMLDivElement>(null);
  const rowRefs = useRef<Array<HTMLTableRowElement | null>>([]);

  const measureRow = useCallback((idx: number | null) => {
    if (idx === null) return null;
    const wrap = tableWrapRef.current;
    const row = rowRefs.current[idx];
    if (!wrap || !row) return null;
    const wrapRect = wrap.getBoundingClientRect();
    const rowRect = row.getBoundingClientRect();
    return { y: rowRect.top - wrapRect.top, h: rowRect.height };
  }, []);

  useLayoutEffect(() => {
    if (!report) return;
    const sel = measureRow(selectedRunIdx);
    if (sel) {
      setSelectedBand({ y: sel.y, h: sel.h, visible: true });
    }
    if (hoveredRunIdx === null) {
      setHoverBand((prev) => ({ ...prev, visible: false }));
      return;
    }
    const hov = measureRow(hoveredRunIdx);
    if (hov) {
      setHoverBand({ y: hov.y, h: hov.h, visible: true });
    }
  }, [report, selectedRunIdx, hoveredRunIdx, measureRow]);

  useEffect(() => {
    if (!report) return;
    const wrap = tableWrapRef.current;
    if (!wrap || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      const sel = measureRow(selectedRunIdx);
      if (sel) setSelectedBand({ y: sel.y, h: sel.h, visible: true });
      if (hoveredRunIdx !== null) {
        const hov = measureRow(hoveredRunIdx);
        if (hov) setHoverBand({ y: hov.y, h: hov.h, visible: true });
      }
    });
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [report, selectedRunIdx, hoveredRunIdx, measureRow]);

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
        Loading evaluation report...
      </div>
    );
  }

  const activeRun = report.runs[selectedRunIdx] ?? report.runs[0];
  const sweep = report.logit_sweep;
  const rerankerName = String(report.config.reranker_model).replace(/^cross-encoder\//, "");

  return (
    <div className="space-y-5">
      {/* Compact summary line */}
      <div className="panel px-4 py-3 font-mono text-xs text-[var(--ink-body)]">
        {report.golden_qa_count} Q&amp;As · {rerankerName} · gate{" "}
        {String(report.config.abstention_threshold)}
      </div>

      {/* Overall Table */}
      <div className="panel overflow-x-auto">
        <div className="border-b border-[var(--border)] bg-[var(--surface-subtle)] px-4 py-2.5">
          <span className="mono-label">Retrieval &amp; Abstention</span>
        </div>
        <div ref={tableWrapRef} className="relative min-w-[760px]">
          {/* Gliding selected-row highlight */}
          <div
            aria-hidden="true"
            style={{
              backgroundColor: "var(--accent-soft)",
              height: `${selectedBand.h}px`,
              transform: `translateY(${selectedBand.y}px)`,
              opacity: selectedBand.visible ? 1 : 0,
              transitionProperty: "transform, height, opacity",
              transitionDuration: "220ms",
              transitionTimingFunction: "cubic-bezier(0.22, 1, 0.36, 1)",
            }}
            className="pointer-events-none absolute inset-x-0 top-0 z-0 motion-reduce:transition-none"
          />
          {/* Gliding hover highlight pill (matches GlideSelect) */}
          <div
            aria-hidden="true"
            style={{
              backgroundColor: "var(--surface-muted)",
              height: `${hoverBand.h}px`,
              transform: `translateY(${hoverBand.y}px)`,
              opacity: hoverBand.visible && hoveredRunIdx !== selectedRunIdx ? 1 : 0,
              transitionProperty: "transform, height, opacity",
              transitionDuration: "220ms",
              transitionTimingFunction: "cubic-bezier(0.22, 1, 0.36, 1)",
            }}
            className="pointer-events-none absolute inset-x-0 top-0 z-[1] motion-reduce:transition-none"
          />
          <table className="relative z-10 w-full text-left text-xs text-[var(--ink-body)]">
            <thead className="border-b border-[var(--border)] bg-[var(--surface-subtle)]">
              <tr>
                <th className="mono-label px-4 py-2">Mode</th>
                <th className="mono-label px-3 py-2 text-right">Recall@5</th>
                <th className="mono-label px-3 py-2 text-right">MRR</th>
                <th className="mono-label px-3 py-2 text-right">NDCG@5</th>
                <th className="mono-label px-3 py-2 text-right">Term@5</th>
                <th className="mono-label px-3 py-2 text-right">OOS Abs</th>
                <th className="mono-label px-3 py-2 text-right">False Abs</th>
                <th className="mono-label px-4 py-2 text-right">Latency</th>
              </tr>
            </thead>
            <tbody
              className="divide-y divide-[var(--border-subtle)] font-mono"
              onMouseLeave={() => setHoveredRunIdx(null)}
            >
              {report.runs.map((run, i) => {
                const s = run.summary;
                const ab = s.abstention;
                const isBestAbs = ab.oos_total > 0 && ab.oos_tp === ab.oos_total;
                return (
                  <tr
                    key={`${run.strategy}-${run.mode}`}
                    ref={(el) => {
                      rowRefs.current[i] = el;
                    }}
                    onMouseEnter={() => setHoveredRunIdx(i)}
                    onClick={() => setSelectedRunIdx(i)}
                    className="cursor-pointer bg-transparent"
                  >
                    <td className="px-4 py-2.5 font-sans font-semibold text-[var(--ink)]">
                      {MODE_LABELS[run.mode] ?? run.mode}
                    </td>
                    <td className="px-3 py-2.5 text-right">{fmtPct(s.recall_at_5)}</td>
                    <td className="px-3 py-2.5 text-right">{fmtNum(s.mrr)}</td>
                    <td className="px-3 py-2.5 text-right">{fmtNum(s.ndcg_at_5)}</td>
                    <td className="px-3 py-2.5 text-right">{fmtPct(s.term_hit_rate)}</td>
                    <td
                      className={`px-3 py-2.5 text-right font-semibold ${isBestAbs ? "text-[var(--verified)]" : "text-[var(--ink-muted)]"
                        }`}
                    >
                      {ab.oos_tp}/{ab.oos_total}
                    </td>
                    <td className="px-3 py-2.5 text-right">{fmtPct(ab.false_abstention_rate)}</td>
                    <td className="px-4 py-2.5 text-right">
                      {fmtLatency(s.latency_ms.retrieve_mean, s.latency_ms.rerank_mean)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Slim horizontal logit separation strip */}
      {sweep && (
        <div className="panel flex flex-wrap items-center gap-3 px-4 py-2.5 text-xs">
          <span
            className={`rounded px-2 py-0.5 font-mono text-[0.625rem] font-semibold uppercase ${sweep.overlap_detected ? "chip-contradicted" : "chip-verified"
              }`}
          >
            {sweep.overlap_detected ? "Overlap" : "Zero Overlap"}
          </span>
          <span className="font-mono text-[var(--ink-body)]">
            OOS max {fmtNum(sweep.max_out_of_scope_logit)} · In-scope min{" "}
            {fmtNum(sweep.min_answerable_logit)}
          </span>
        </div>
      )}

      {/* Per-category breakdown */}
      {activeRun && (
        <div className="panel overflow-x-auto">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface-subtle)] px-4 py-2.5">
            <span className="mono-label">Per-Category Breakdown</span>
            <RubberSegment
              items={report.runs.map((r) => ({
                value: `${r.strategy}-${r.mode}`,
                label: MODE_PILLS[r.mode] ?? r.mode,
              }))}
              value={activeRun ? `${activeRun.strategy}-${activeRun.mode}` : undefined}
              onChange={(_, idx) => setSelectedRunIdx(idx)}
              ariaLabel="Per-category retrieval mode"
              trackColor="var(--surface-muted)"
              thumbColor="var(--badge-dark-bg)"
              textColor="var(--ink-muted)"
              activeTextColor="var(--badge-dark-ink)"
              size="md"
              radius={13}
              inset={4}
              equalSlots
              stretch={100}
              squash={3}
              speed={1}
              glide={75}
              draggable
              preset="periods"
              disabled={false}
            />
          </div>
          <table className="w-full min-w-[660px] text-left text-xs text-[var(--ink-body)]">
            <thead className="border-b border-[var(--border)] bg-[var(--surface-subtle)]">
              <tr>
                <th className="mono-label px-4 py-2">Category</th>
                <th className="mono-label px-3 py-2 text-right">N</th>
                <th className="mono-label px-3 py-2 text-right">Recall@5</th>
                <th className="mono-label px-3 py-2 text-right">MRR</th>
                <th className="mono-label px-3 py-2 text-right">NDCG@5</th>
                <th className="mono-label px-3 py-2 text-right">Term@5</th>
                <th className="mono-label px-4 py-2 text-right">Abstained</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)] font-mono">
              {Object.entries(activeRun.summary.categories).map(([cat, cm]) => (
                <tr key={cat}>
                  <td className="px-4 py-2 font-sans font-medium text-[var(--ink)]">
                    {CATEGORY_LABELS[cat] ?? cat}
                  </td>
                  <td className="px-3 py-2 text-right">{cm.count}</td>
                  <td className="px-3 py-2 text-right">{fmtPct(cm.recall_at_5)}</td>
                  <td className="px-3 py-2 text-right">{fmtNum(cm.mrr)}</td>
                  <td className="px-3 py-2 text-right">{fmtNum(cm.ndcg_at_5)}</td>
                  <td className="px-3 py-2 text-right">{fmtPct(cm.term_hit_rate)}</td>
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
