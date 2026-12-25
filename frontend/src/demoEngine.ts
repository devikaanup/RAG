import type {
  AskRequest,
  AskResponse,
  ChunkingStrategy,
  Citation,
  DocumentRecord,
  EvalReport,
  HealthResponse,
  IngestResponse,
  RetrievalMode,
} from "./types";

export const IS_DEMO_MODE = import.meta.env.VITE_DEMO_MODE === "true";
export const API_BASE_URL = String(import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

const SANDBOX_STORAGE_KEY = "rag-demo-sandbox-v1";
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const CHUNK_MAX_CHARS = 1600;
const BM25_K1 = 1.5;
const BM25_B = 0.75;

export interface DemoChunk {
  doc_id: string;
  source_file: string;
  section_path: string;
  pivot_scope: string | null;
  source_learn_url: string | null;
  ms_date: string | null;
  license: string | null;
  text: string;
}

export interface AskSnapshotEntry {
  question: string;
  label?: string;
  category?: string;
  responses: Partial<Record<RetrievalMode, AskResponse>>;
}

interface AskSnapshotsFile {
  generated_at_utc?: string;
  entries: AskSnapshotEntry[];
}

interface SandboxDelta {
  deletedDocIds: string[];
  addedDocs: DocumentRecord[];
  addedChunks: DemoChunk[];
}

let cachedHealth: HealthResponse | null = null;
let cachedDocs: DocumentRecord[] | null = null;
let cachedEval: EvalReport | null = null;
let cachedSnapshots: AskSnapshotEntry[] | null = null;
let cachedChunks: DemoChunk[] | null = null;

let sandboxDelta: SandboxDelta = loadDelta();
const listeners = new Set<() => void>();

function loadDelta(): SandboxDelta {
  try {
    const raw = window.localStorage.getItem(SANDBOX_STORAGE_KEY);
    if (!raw) return { deletedDocIds: [], addedDocs: [], addedChunks: [] };
    const parsed = JSON.parse(raw) as Partial<SandboxDelta>;
    return {
      deletedDocIds: Array.isArray(parsed.deletedDocIds) ? parsed.deletedDocIds : [],
      addedDocs: Array.isArray(parsed.addedDocs) ? parsed.addedDocs : [],
      addedChunks: Array.isArray(parsed.addedChunks) ? parsed.addedChunks : [],
    };
  } catch {
    return { deletedDocIds: [], addedDocs: [], addedChunks: [] };
  }
}

function saveDelta(next: SandboxDelta): void {
  sandboxDelta = next;
  try {
    if (
      next.deletedDocIds.length === 0 &&
      next.addedDocs.length === 0 &&
      next.addedChunks.length === 0
    ) {
      window.localStorage.removeItem(SANDBOX_STORAGE_KEY);
    } else {
      window.localStorage.setItem(SANDBOX_STORAGE_KEY, JSON.stringify(next));
    }
  } catch {
    // ignore storage quota errors
  }
  for (const fn of listeners) fn();
}

export function subscribeSandbox(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function hasSandboxChanges(): boolean {
  return (
    sandboxDelta.deletedDocIds.length > 0 ||
    sandboxDelta.addedDocs.length > 0 ||
    sandboxDelta.addedChunks.length > 0
  );
}

export function resetSandbox(): void {
  saveDelta({ deletedDocIds: [], addedDocs: [], addedChunks: [] });
}

async function fetchDemoJson<T>(path: string): Promise<T> {
  const resp = await fetch(path);
  if (!resp.ok) {
    throw new Error(`Failed to load demo snapshot ${path} (${resp.status})`);
  }
  return (await resp.json()) as T;
}

function normalizeQuery(q: string): string {
  return q.trim().replace(/\s+/g, " ").toLowerCase();
}

async function loadSnapshots(): Promise<AskSnapshotEntry[]> {
  if (!cachedSnapshots) {
    const file = await fetchDemoJson<AskSnapshotsFile>("/demo/ask_snapshots.json");
    cachedSnapshots = file.entries ?? [];
  }
  return cachedSnapshots;
}

async function loadBaseDocs(): Promise<DocumentRecord[]> {
  if (!cachedDocs) {
    cachedDocs = await fetchDemoJson<DocumentRecord[]>("/demo/documents.json");
  }
  return cachedDocs;
}

async function loadBaseChunks(): Promise<DemoChunk[]> {
  if (!cachedChunks) {
    cachedChunks = await fetchDemoJson<DemoChunk[]>("/demo/chunks_index.json");
  }
  return cachedChunks;
}

function getActiveChunks(baseChunks: DemoChunk[]): DemoChunk[] {
  const deleted = new Set(sandboxDelta.deletedDocIds);
  return [...baseChunks.filter((c) => !deleted.has(c.doc_id)), ...sandboxDelta.addedChunks];
}

export async function getDemoSampleQueries(): Promise<AskSnapshotEntry[]> {
  return loadSnapshots();
}

export async function demoFetchHealth(): Promise<HealthResponse> {
  if (!cachedHealth) {
    cachedHealth = await fetchDemoJson<HealthResponse>("/demo/health.json");
  }
  return cachedHealth;
}

export async function demoFetchEval(): Promise<EvalReport> {
  if (!cachedEval) {
    cachedEval = await fetchDemoJson<EvalReport>("/demo/eval_latest.json");
  }
  return cachedEval;
}

export async function demoFetchDocuments(): Promise<DocumentRecord[]> {
  const base = await loadBaseDocs();
  const deleted = new Set(sandboxDelta.deletedDocIds);
  return [...base.filter((d) => !deleted.has(d.doc_id)), ...sandboxDelta.addedDocs];
}

export function tokenizeForBM25(text: string): string[] {
  const matches = text.toLowerCase().match(/[a-z0-9]+(?:_[a-z0-9]+)*/g);
  return matches ?? [];
}

export interface BM25Hit {
  chunk: DemoChunk;
  index: number;
  score: number;
}

export function runBM25(
  chunks: DemoChunk[],
  query: string,
  topK = 5,
  k1 = BM25_K1,
  b = BM25_B
): BM25Hit[] {
  const qTokens = Array.from(new Set(tokenizeForBM25(query)));
  if (qTokens.length === 0 || chunks.length === 0) return [];

  const docTokenCounts: Array<Map<string, number>> = [];
  const docLengths: number[] = [];
  const df = new Map<string, number>();

  for (let i = 0; i < chunks.length; i++) {
    const c = chunks[i];
    const combined = `${c.source_file} ${c.section_path} ${c.pivot_scope ?? ""} ${c.text}`;
    const tokens = tokenizeForBM25(combined);
    docLengths.push(tokens.length);
    const counts = new Map<string, number>();
    for (const tok of tokens) {
      counts.set(tok, (counts.get(tok) ?? 0) + 1);
    }
    docTokenCounts.push(counts);
    for (const qt of qTokens) {
      if (counts.has(qt)) {
        df.set(qt, (df.get(qt) ?? 0) + 1);
      }
    }
  }

  const N = chunks.length;
  const avgdl = docLengths.reduce((acc, l) => acc + l, 0) / Math.max(N, 1);

  const scored: BM25Hit[] = [];
  for (let i = 0; i < N; i++) {
    const counts = docTokenCounts[i];
    const dl = docLengths[i];
    let score = 0;
    for (const qt of qTokens) {
      const tf = counts.get(qt) ?? 0;
      if (tf === 0) continue;
      const docFreq = df.get(qt) ?? 0;
      const idf = Math.log(1 + (N - docFreq + 0.5) / (docFreq + 0.5));
      const norm = tf + k1 * (1 - b + b * (dl / Math.max(avgdl, 1)));
      score += idf * ((tf * (k1 + 1)) / norm);
    }
    if (score > 0) {
      scored.push({ chunk: chunks[i], index: i, score });
    }
  }

  scored.sort((a, bHit) => {
    if (bHit.score !== a.score) return bHit.score - a.score;
    return `${a.chunk.doc_id}:${a.index}`.localeCompare(`${bHit.chunk.doc_id}:${bHit.index}`);
  });

  return scored.slice(0, topK);
}

export async function demoAskQuestion(payload: AskRequest): Promise<AskResponse> {
  const norm = normalizeQuery(payload.question);
  const snapshots = await loadSnapshots();
  const matched = snapshots.find((s) => normalizeQuery(s.question) === norm);

  if (matched) {
    const exact = matched.responses[payload.mode] ?? matched.responses.hybrid_reranked;
    if (exact) {
      return structuredClone(exact);
    }
  }

  // Custom query -> lazy-load chunks_index.json and run real client-side BM25.
  const t0 = performance.now();
  const baseChunks = await loadBaseChunks();
  const activeChunks = getActiveChunks(baseChunks);
  const hits = runBM25(activeChunks, payload.question, payload.top_k || 5);
  const retrieveMs = Math.max(0.1, performance.now() - t0);

  if (hits.length === 0) {
    return {
      answer: "",
      abstained: true,
      abstention_reason:
        "No indexed chunks matched your query terms using local BM25. Live embeddings, reranking, and synthesis are not enabled in this browser sandbox.",
      citations: [],
      claim_verifications: [],
      confidence: {
        retrieval: 0,
        citation_coverage: 0,
        contradiction_penalty: 0,
        composite: 0,
      },
      latency_ms: {
        retrieve_ms: retrieveMs,
        rerank_ms: 0,
        llm_ms: 0,
        verify_ms: 0,
        total_ms: retrieveMs,
      },
      suggested_docs: [],
      mode: "sparse_only",
      chunking_strategy: "recursive_header",
      model_used: "Local BM25",
    };
  }

  const citations: Citation[] = hits.map((h, i) => ({
    id: i + 1,
    chunk_id: `${h.chunk.doc_id}:${h.index}`,
    doc_id: h.chunk.doc_id,
    source_file: h.chunk.source_file,
    doc_title: h.chunk.source_file,
    section_path: h.chunk.section_path,
    pivot_scope: h.chunk.pivot_scope,
    page_number: null,
    text: h.chunk.text,
    dense_rank: null,
    sparse_rank: i + 1,
    rrf_score: null,
    rerank_logit: null,
    rerank_prob: null,
    source_repo: null,
    commit_sha: null,
    source_url: h.chunk.source_learn_url,
    ms_date: h.chunk.ms_date,
    license: h.chunk.license,
  }));

  const refs = citations.map((c) => `[${c.id}] ${c.source_file}`).join(", ");
  return {
    answer: `Matched ${citations.length} excerpt${citations.length === 1 ? "" : "s"} via local BM25 (${refs}). Live answer synthesis, cross-encoder reranking, and NLI claim verification run only against the live API — inspect the ranked excerpts below.`,
    abstained: false,
    abstention_reason: null,
    citations,
    claim_verifications: [],
    confidence: {
      retrieval: 0,
      citation_coverage: 0,
      contradiction_penalty: 0,
      composite: 0,
    },
    latency_ms: {
      retrieve_ms: retrieveMs,
      rerank_ms: 0,
      llm_ms: 0,
      verify_ms: 0,
      total_ms: retrieveMs,
    },
    suggested_docs: [],
    mode: "sparse_only",
    chunking_strategy: "recursive_header",
    model_used: "Local BM25",
  };
}

async function sha256Hex(text: string): Promise<string> {
  const bytes = new TextEncoder().encode(text);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function stripFrontmatter(md: string): string {
  return md.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n/, "");
}

function htmlToMarkdownLikeText(html: string): string {
  const doc = new DOMParser().parseFromString(html, "text/html");
  for (const el of Array.from(doc.querySelectorAll("script, style, noscript"))) {
    el.remove();
  }
  const lines: string[] = [];
  const walk = (node: Node) => {
    if (node.nodeType === Node.TEXT_NODE) {
      const t = (node.textContent ?? "").replace(/\s+/g, " ");
      if (t.trim()) lines.push(t.trim());
      return;
    }
    if (node.nodeType !== Node.ELEMENT_NODE) return;
    const el = node as Element;
    const tag = el.tagName.toLowerCase();
    if (/^h[1-6]$/.test(tag)) {
      const level = Number(tag[1]);
      const txt = (el.textContent ?? "").replace(/\s+/g, " ").trim();
      if (txt) lines.push(`${"#".repeat(level)} ${txt}`);
      return;
    }
    if (tag === "pre") {
      const txt = (el.textContent ?? "").trim();
      if (txt) lines.push(`\`\`\`\n${txt}\n\`\`\``);
      return;
    }
    if (tag === "p" || tag === "li" || tag === "tr") {
      const txt = (el.textContent ?? "").replace(/\s+/g, " ").trim();
      if (txt) lines.push(txt);
      return;
    }
    for (const child of Array.from(el.childNodes)) walk(child);
  };
  walk(doc.body ?? doc);
  return lines.join("\n\n");
}

function chunkByHeaders(
  sourceFile: string,
  rawText: string,
  maxChars = CHUNK_MAX_CHARS
): Array<{ section_path: string; text: string }> {
  const lines = rawText.replace(/\r\n/g, "\n").split("\n");
  const sections: Array<{ section_path: string; text: string }> = [];
  const headingStack: string[] = [];
  let buf: string[] = [];
  let inCode = false;

  const flushSection = () => {
    const joined = buf.join("\n").trim();
    buf = [];
    if (!joined) return;
    const path = headingStack.length ? headingStack.join(" > ") : sourceFile;
    if (joined.length <= maxChars) {
      sections.push({ section_path: path, text: joined });
      return;
    }
    // Split oversized sections on paragraph boundaries while keeping blocks sane.
    const paras = joined.split(/\n{2,}/);
    let cur = "";
    for (const p of paras) {
      if (cur && cur.length + p.length + 2 > maxChars) {
        sections.push({ section_path: path, text: cur.trim() });
        cur = p;
      } else {
        cur = cur ? `${cur}\n\n${p}` : p;
      }
    }
    if (cur.trim()) {
      sections.push({ section_path: path, text: cur.trim() });
    }
  };

  for (const line of lines) {
    if (line.trim().startsWith("```")) {
      inCode = !inCode;
      buf.push(line);
      continue;
    }
    const hMatch = !inCode ? line.match(/^(#{1,4})\s+(.+?)\s*$/) : null;
    if (hMatch) {
      flushSection();
      const level = hMatch[1].length;
      const title = hMatch[2].trim();
      headingStack.length = Math.max(0, level - 1);
      headingStack[level - 1] = title;
      continue;
    }
    buf.push(line);
  }
  flushSection();

  if (sections.length === 0 && rawText.trim()) {
    sections.push({ section_path: sourceFile, text: rawText.trim().slice(0, maxChars) });
  }
  return sections;
}

export async function demoIngestDocument(
  file: File,
  chunkingStrategy: ChunkingStrategy
): Promise<IngestResponse> {
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error("File exceeds the 10 MB limit.");
  }

  const lower = file.name.toLowerCase();
  if (lower.endsWith(".pdf")) {
    throw new Error(
      "PDF parsing requires the live backend. Upload .md, .txt, or .html in sandbox mode."
    );
  }
  if (
    !lower.endsWith(".md") &&
    !lower.endsWith(".markdown") &&
    !lower.endsWith(".txt") &&
    !lower.endsWith(".html") &&
    !lower.endsWith(".htm")
  ) {
    throw new Error("Unsupported file type. Upload .md, .txt, or .html.");
  }

  const rawContent = await file.text();
  const normalized =
    lower.endsWith(".html") || lower.endsWith(".htm")
      ? htmlToMarkdownLikeText(rawContent)
      : lower.endsWith(".md") || lower.endsWith(".markdown")
        ? stripFrontmatter(rawContent)
        : rawContent;

  const baseChunks = await loadBaseChunks();
  const activeChunks = getActiveChunks(baseChunks);

  const existingHashes = new Set<string>();
  for (const c of activeChunks) {
    existingHashes.add(await sha256Hex(c.text.trim()));
  }

  const fileSha = await sha256Hex(rawContent);
  const docId = `sandbox_${fileSha.slice(0, 12)}`;
  const rawChunks = chunkByHeaders(file.name, normalized);

  const accepted: DemoChunk[] = [];
  let duplicatesSkipped = 0;
  for (const rc of rawChunks) {
    const ch = await sha256Hex(rc.text.trim());
    if (existingHashes.has(ch)) {
      duplicatesSkipped++;
      continue;
    }
    existingHashes.add(ch);
    accepted.push({
      doc_id: docId,
      source_file: file.name,
      section_path: rc.section_path,
      pivot_scope: null,
      source_learn_url: null,
      ms_date: new Date().toISOString().slice(0, 10),
      license: "Sandbox upload",
      text: rc.text,
    });
  }

  const doc: DocumentRecord = {
    doc_id: docId,
    source_file: file.name,
    mime_type: file.type || (lower.endsWith(".html") ? "text/html" : "text/plain"),
    file_sha256: fileSha,
    raw_path: null,
    processed_path: null,
    chunking_strategy: chunkingStrategy,
    chunk_count: accepted.length,
    duplicates_skipped: duplicatesSkipped,
    includes_stripped: 0,
    source_repo: null,
    commit_sha: null,
    source_url: null,
    ms_date: new Date().toISOString().slice(0, 10),
    license: "Sandbox upload",
    ingested_at: new Date().toISOString(),
  };

  // Replace previous sandbox doc with the same docId if re-uploaded.
  const nextDelta: SandboxDelta = {
    deletedDocIds: sandboxDelta.deletedDocIds.filter((id) => id !== docId),
    addedDocs: [...sandboxDelta.addedDocs.filter((d) => d.doc_id !== docId), doc],
    addedChunks: [...sandboxDelta.addedChunks.filter((c) => c.doc_id !== docId), ...accepted],
  };
  saveDelta(nextDelta);

  return {
    document: doc,
    message: `Indexed ${accepted.length} chunk(s) locally in browser sandbox.`,
  };
}

export async function demoDeleteDocument(
  docId: string
): Promise<{ doc_id: string; deleted: boolean }> {
  await loadBaseChunks();
  const isAdded = sandboxDelta.addedDocs.some((d) => d.doc_id === docId);
  if (isAdded) {
    saveDelta({
      deletedDocIds: sandboxDelta.deletedDocIds,
      addedDocs: sandboxDelta.addedDocs.filter((d) => d.doc_id !== docId),
      addedChunks: sandboxDelta.addedChunks.filter((c) => c.doc_id !== docId),
    });
    return { doc_id: docId, deleted: true };
  }

  const baseDocs = await loadBaseDocs();
  if (!baseDocs.some((d) => d.doc_id === docId)) {
    throw new Error("Document not found.");
  }

  saveDelta({
    deletedDocIds: Array.from(new Set([...sandboxDelta.deletedDocIds, docId])),
    addedDocs: sandboxDelta.addedDocs,
    addedChunks: sandboxDelta.addedChunks,
  });
  return { doc_id: docId, deleted: true };
}
