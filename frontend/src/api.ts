import {
  API_BASE_URL,
  IS_DEMO_MODE,
  demoAskQuestion,
  demoDeleteDocument,
  demoFetchDocuments,
  demoFetchEval,
  demoFetchHealth,
  demoIngestDocument,
} from "./demoEngine";
import type {
  AskRequest,
  AskResponse,
  ChunkingStrategy,
  DocumentRecord,
  EvalReport,
  HealthResponse,
  IngestResponse,
} from "./types";

export { IS_DEMO_MODE, API_BASE_URL } from "./demoEngine";

function apiUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}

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
  if (IS_DEMO_MODE) return demoFetchHealth();
  return parseJsonOrThrow<HealthResponse>(await fetch(apiUrl("/v1/health")));
}

export async function fetchDocuments(strategy?: ChunkingStrategy): Promise<DocumentRecord[]> {
  if (IS_DEMO_MODE) return demoFetchDocuments();
  const qs = strategy ? `?chunking_strategy=${encodeURIComponent(strategy)}` : "";
  return parseJsonOrThrow<DocumentRecord[]>(await fetch(apiUrl(`/v1/documents${qs}`)));
}

export async function ingestDocument(
  file: File,
  chunkingStrategy: ChunkingStrategy
): Promise<IngestResponse> {
  if (IS_DEMO_MODE) return demoIngestDocument(file, chunkingStrategy);
  const form = new FormData();
  form.append("file", file);
  const url = apiUrl(`/v1/ingest?chunking_strategy=${encodeURIComponent(chunkingStrategy)}`);
  return parseJsonOrThrow<IngestResponse>(await fetch(url, { method: "POST", body: form }));
}

export async function deleteDocument(docId: string): Promise<{ doc_id: string; deleted: boolean }> {
  if (IS_DEMO_MODE) return demoDeleteDocument(docId);
  return parseJsonOrThrow(
    await fetch(apiUrl(`/v1/documents/${encodeURIComponent(docId)}`), { method: "DELETE" })
  );
}

export async function askQuestion(payload: AskRequest): Promise<AskResponse> {
  if (IS_DEMO_MODE) return demoAskQuestion(payload);
  return parseJsonOrThrow<AskResponse>(
    await fetch(apiUrl("/v1/ask"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function fetchLatestEval(): Promise<EvalReport> {
  if (IS_DEMO_MODE) return demoFetchEval();
  return parseJsonOrThrow<EvalReport>(await fetch(apiUrl("/v1/eval/latest")));
}
