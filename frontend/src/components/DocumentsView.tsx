import { useEffect, useState } from "react";
import { ExternalLink, RotateCcw, Trash2, Upload } from "lucide-react";
import { IS_DEMO_MODE, deleteDocument, fetchDocuments, ingestDocument } from "../api";
import { hasSandboxChanges, resetSandbox, subscribeSandbox } from "../demoEngine";
import type { DocumentRecord } from "../types";

export default function DocumentsView() {
  const [docs, setDocs] = useState<DocumentRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [lastIngestMsg, setLastIngestMsg] = useState<string | null>(null);
  const [sandboxDirty, setSandboxDirty] = useState(() =>
    IS_DEMO_MODE ? hasSandboxChanges() : false
  );

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      setDocs(await fetchDocuments());
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
    if (!IS_DEMO_MODE) return;
    return subscribeSandbox(() => {
      setSandboxDirty(hasSandboxChanges());
    });
  }, []);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setUploading(true);
    setError(null);
    setLastIngestMsg(null);
    try {
      const res = await ingestDocument(file, "recursive_header");
      const d = res.document;
      setLastIngestMsg(
        `Ingested ${d.source_file} (${d.chunk_count} chunks, ${d.duplicates_skipped} duplicates skipped).`
      );
      setFile(null);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (doc: DocumentRecord) => {
    if (!window.confirm(`Delete ${doc.source_file}?`)) {
      return;
    }
    setError(null);
    try {
      await deleteDocument(doc.doc_id);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const totals = docs.reduce(
    (acc, d) => ({
      chunks: acc.chunks + d.chunk_count,
      dups: acc.dups + d.duplicates_skipped,
    }),
    { chunks: 0, dups: 0 }
  );

  return (
    <div className="space-y-5">
      {/* Upload panel */}
      <form onSubmit={handleUpload} className="panel p-4">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
          <input
            type="file"
            accept=".md,.markdown,.txt,.html,.htm,.pdf"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="flex-1 rounded border border-[var(--input-border)] bg-[var(--surface)] px-3 py-2 text-xs text-[var(--ink-body)] file:mr-3 file:rounded file:border-0 file:bg-[var(--surface-muted)] file:px-2.5 file:py-1 file:text-xs file:font-medium file:text-[var(--ink)]"
          />
          <button
            type="submit"
            disabled={!file || uploading}
            className="inline-flex items-center justify-center gap-2 rounded bg-[var(--accent)] px-4 py-2 text-xs font-medium text-[var(--accent-fg)] transition hover:bg-[var(--accent-hover)] disabled:opacity-50"
          >
            <Upload className="h-3.5 w-3.5" />
            {uploading ? "Ingesting..." : "Ingest"}
          </button>
          {IS_DEMO_MODE && sandboxDirty && (
            <button
              type="button"
              onClick={() => {
                resetSandbox();
                setLastIngestMsg(null);
                setError(null);
                void load();
              }}
              className="inline-flex items-center justify-center gap-1.5 rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-3 py-2 text-xs font-medium text-[var(--ink-body)] transition hover:border-[var(--accent)] hover:text-[var(--ink)]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
          )}
        </div>
        <p
          title="Public or synthetic data only"
          className="mt-2 font-mono text-[0.6875rem] text-[var(--ink-muted)]"
        >
          .md · .txt · .html · .pdf · 10 MB
        </p>
        {lastIngestMsg && (
          <div className="chip-verified mt-3 rounded px-3 py-2 font-mono text-xs">
            {lastIngestMsg}
          </div>
        )}
      </form>

      {error && <div className="chip-contradicted rounded px-4 py-3 text-sm">{error}</div>}

      {/* KPI strip — 3 cards */}
      <div className="grid grid-cols-3 gap-3">
        <div className="panel px-4 py-3">
          <div className="mono-label">Documents</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[var(--ink)]">
            {docs.length.toLocaleString()}
          </div>
        </div>
        <div className="panel px-4 py-3">
          <div className="mono-label">Chunks</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[var(--ink)]">
            {totals.chunks.toLocaleString()}
          </div>
        </div>
        <div className="panel px-4 py-3">
          <div className="mono-label">Duplicates</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[var(--ink)]">
            {totals.dups.toLocaleString()}
          </div>
        </div>
      </div>

      {/* Table */}
      <div className="panel overflow-x-auto">
        <table className="w-full min-w-[640px] text-left text-xs">
          <thead className="border-b border-[var(--border)] bg-[var(--surface-subtle)]">
            <tr>
              <th className="mono-label px-4 py-2.5">Source File</th>
              <th className="mono-label px-3 py-2.5 text-right">Chunks</th>
              <th className="mono-label px-3 py-2.5 text-right">Dups</th>
              <th className="mono-label px-3 py-2.5">Updated</th>
              <th className="w-12 px-3 py-2.5" />
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)]">
            {loading ? (
              <tr>
                <td colSpan={5} className="px-4 py-6 text-center text-[var(--ink-muted)]">
                  Loading documents...
                </td>
              </tr>
            ) : docs.length === 0 ? (
              <tr>
                <td colSpan={5} className="px-4 py-6 text-center text-[var(--ink-muted)]">
                  No documents indexed yet.
                </td>
              </tr>
            ) : (
              docs.map((d) => (
                <tr key={d.doc_id} className="hover:bg-[var(--surface-subtle)]">
                  <td className="px-4 py-2.5">
                    <div className="flex items-center gap-2">
                      <span className="font-mono font-medium text-[var(--ink)]">
                        {d.source_file}
                      </span>
                      {d.source_url && (
                        <a
                          href={d.source_url}
                          target="_blank"
                          rel="noreferrer"
                          className="text-[var(--accent)] hover:underline"
                          title="Open source documentation"
                        >
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                    </div>
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono font-medium text-[var(--ink)]">
                    {d.chunk_count.toLocaleString()}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-[var(--ink-muted)]">
                    {d.duplicates_skipped.toLocaleString()}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--ink-muted)]">
                    {d.ms_date ?? "—"}
                  </td>
                  <td className="px-3 py-2.5 text-right">
                    <button
                      type="button"
                      onClick={() => handleDelete(d)}
                      aria-label="Delete"
                      title={`Delete ${d.source_file}`}
                      className="inline-flex items-center justify-center rounded p-1.5 text-[var(--ink-muted)] transition hover:bg-[var(--contradicted-bg)] hover:text-[var(--contradicted)]"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
