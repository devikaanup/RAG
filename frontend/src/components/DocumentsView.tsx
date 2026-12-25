import { useEffect, useState } from "react";
import { ExternalLink, Trash2, Upload } from "lucide-react";
import { deleteDocument, fetchDocuments, ingestDocument } from "../api";
import type { ChunkingStrategy, DocumentRecord } from "../types";

export default function DocumentsView() {
  const [docs, setDocs] = useState<DocumentRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [strategy, setStrategy] = useState<ChunkingStrategy>("recursive_header");
  const [uploading, setUploading] = useState(false);
  const [lastIngestMsg, setLastIngestMsg] = useState<string | null>(null);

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
  }, []);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setUploading(true);
    setError(null);
    setLastIngestMsg(null);
    try {
      const res = await ingestDocument(file, strategy);
      const d = res.document;
      setLastIngestMsg(
        `Ingested ${d.source_file}: ${d.chunk_count} chunks, ${d.duplicates_skipped} duplicates skipped, ${d.includes_stripped} includes stripped.`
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
    if (!window.confirm(`Delete ${doc.source_file} (${doc.doc_id}) from Qdrant and SQLite?`)) {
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
      incl: acc.incl + d.includes_stripped,
    }),
    { chunks: 0, dups: 0, incl: 0 }
  );

  return (
    <div className="space-y-5">
      {/* Upload panel */}
      <form onSubmit={handleUpload} className="panel p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="mono-label">Ad-Hoc Upload (POST /v1/ingest)</span>
          <span className="font-mono text-[11px] text-[var(--ink-muted)]">
            .md / .txt / .html / .pdf · max 10 MB · public or synthetic data only
          </span>
        </div>
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
          <input
            type="file"
            accept=".md,.markdown,.txt,.html,.htm,.pdf"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="flex-1 rounded border border-[var(--input-border)] bg-[var(--surface)] px-3 py-2 text-xs text-[var(--ink-body)] file:mr-3 file:rounded file:border-0 file:bg-[var(--surface-muted)] file:px-2.5 file:py-1 file:text-xs file:font-medium file:text-[var(--ink)]"
          />
          <select
            value={strategy}
            onChange={(e) => setStrategy(e.target.value as ChunkingStrategy)}
            className="rounded border border-[var(--input-border)] bg-[var(--surface)] px-3 py-2 font-mono text-xs text-[var(--ink)]"
          >
            <option value="recursive_header">recursive_header</option>
            <option value="fixed">fixed</option>
            <option value="semantic">semantic</option>
          </select>
          <button
            type="submit"
            disabled={!file || uploading}
            className="inline-flex items-center justify-center gap-2 rounded bg-[var(--accent)] px-4 py-2 text-xs font-medium text-white transition hover:bg-[var(--accent-hover)] disabled:opacity-50"
          >
            <Upload className="h-3.5 w-3.5" />
            {uploading ? "Ingesting..." : "Ingest"}
          </button>
        </div>
        {lastIngestMsg && (
          <div className="chip-verified mt-3 rounded px-3 py-2 font-mono text-xs">
            {lastIngestMsg}
          </div>
        )}
      </form>

      {error && (
        <div className="chip-contradicted rounded px-4 py-3 text-sm">{error}</div>
      )}

      {/* Summary strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="panel px-4 py-3">
          <div className="mono-label">Documents</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[var(--ink)]">
            {docs.length}
          </div>
        </div>
        <div className="panel px-4 py-3">
          <div className="mono-label">Indexed Chunks</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[var(--ink)]">
            {totals.chunks}
          </div>
        </div>
        <div className="panel px-4 py-3">
          <div className="mono-label">Duplicates Skipped</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[var(--ink)]">
            {totals.dups}
          </div>
        </div>
        <div className="panel px-4 py-3">
          <div className="mono-label">Includes Stripped</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[var(--ink)]">
            {totals.incl}
          </div>
        </div>
      </div>

      {/* Table */}
      <div className="panel overflow-x-auto">
        <table className="w-full min-w-[780px] text-left text-xs">
          <thead className="border-b border-[var(--border)] bg-[var(--surface-subtle)]">
            <tr>
              <th className="mono-label px-4 py-2.5">Source File</th>
              <th className="mono-label px-3 py-2.5">Strategy</th>
              <th className="mono-label px-3 py-2.5 text-right">Chunks</th>
              <th className="mono-label px-3 py-2.5 text-right">Dups</th>
              <th className="mono-label px-3 py-2.5 text-right">Incl</th>
              <th className="mono-label px-3 py-2.5">ms.date</th>
              <th className="mono-label px-3 py-2.5 text-right">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)]">
            {loading ? (
              <tr>
                <td colSpan={7} className="px-4 py-6 text-center text-[var(--ink-muted)]">
                  Loading indexed documents...
                </td>
              </tr>
            ) : docs.length === 0 ? (
              <tr>
                <td colSpan={7} className="px-4 py-6 text-center text-[var(--ink-muted)]">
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
                          title="Open Microsoft Learn source"
                        >
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                    </div>
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--ink-muted)]">
                    {d.chunking_strategy}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono font-medium text-[var(--ink)]">
                    {d.chunk_count}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-[var(--ink-muted)]">
                    {d.duplicates_skipped}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-[var(--ink-muted)]">
                    {d.includes_stripped}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-[var(--ink-muted)]">
                    {d.ms_date ?? "—"}
                  </td>
                  <td className="px-3 py-2.5 text-right">
                    <button
                      type="button"
                      onClick={() => handleDelete(d)}
                      className="chip-contradicted inline-flex items-center gap-1 rounded px-2 py-1 font-mono text-[11px] hover:opacity-80"
                    >
                      <Trash2 className="h-3 w-3" />
                      Delete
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
