import type {
  AskRequest,
  AskResponse,
  ChunkingStrategy,
  DocumentRecord,
  EvalReport,
  HealthResponse,
  IngestResponse,
} from "./types";

async function parseJsonOrThrow<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const body = await resp.json();
      if (body?.detail) {
        detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // keep status text
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  return parseJsonOrThrow<HealthResponse>(await fetch("/v1/health"));
}

export async function fetchDocuments(strategy?: ChunkingStrategy): Promise<DocumentRecord[]> {
  const qs = strategy ? `?chunking_strategy=${encodeURIComponent(strategy)}` : "";
  return parseJsonOrThrow<DocumentRecord[]>(await fetch(`/v1/documents${qs}`));
}

export async function ingestDocument(
  file: File,
  chunkingStrategy: ChunkingStrategy
): Promise<IngestResponse> {
  const form = new FormData();
  form.append("file", file);
  const url = `/v1/ingest?chunking_strategy=${encodeURIComponent(chunkingStrategy)}`;
  return parseJsonOrThrow<IngestResponse>(await fetch(url, { method: "POST", body: form }));
}

export async function deleteDocument(docId: string): Promise<{ doc_id: string; deleted: boolean }> {
  return parseJsonOrThrow(
    await fetch(`/v1/documents/${encodeURIComponent(docId)}`, { method: "DELETE" })
  );
}

export async function askQuestion(payload: AskRequest): Promise<AskResponse> {
  return parseJsonOrThrow<AskResponse>(
    await fetch("/v1/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function fetchLatestEval(): Promise<EvalReport> {
  return parseJsonOrThrow<EvalReport>(await fetch("/v1/eval/latest"));
}
