"""Capture sanitized static demo snapshots into frontend/public/demo/.

Reads live API responses from http://localhost:8000 (fallback :5173) and scrolls
Qdrant `recursive_header` payloads (no vectors) for client-side BM25 search.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import get_settings  # noqa: E402
from src.db.qdrant_store import QdrantStore  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "frontend" / "public" / "demo"

SAMPLE_QUERIES: list[dict[str, str]] = [
    {
        "label": "AZFD0010 error",
        "category": "exact_identifier_lookup",
        "question": "What does diagnostic event AZFD0010 mean and how do you fix it?",
    },
    {
        "label": "Deployment slots",
        "category": "plan_pivot_disambiguation",
        "question": "Can I use deployment slots on Flex Consumption?",
    },
    {
        "label": "Out of scope",
        "category": "out_of_scope_abstention",
        "question": "How do I calculate Cosmos DB RU/s autoscale throughput?",
    },
    {
        "label": "External URL deploy",
        "category": "multi_hop",
        "question": (
            "If you deploy a code package by external URL and update it on a "
            "Consumption or Elastic Premium app, what manual steps are required "
            "so the runtime sees the change?"
        ),
    },
]

SECRET_AND_PATH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("macos_user_path", re.compile(r"/Users/[^\s\"']+")),
    # Allow Azure App Service's documented /home/site/... path while blocking local user dirs.
    ("linux_home_path", re.compile(r"/home/(?!site(?:/|\b))[^\s\"']+")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[^\s\"']+")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_\-]{20,}")),
    ("gemini_key_env", re.compile(r"GEMINI_API_KEY\s*=\s*\S+")),
    ("github_token_env", re.compile(r"GITHUB_TOKEN\s*=\s*\S+")),
    ("github_pat", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
]


def _pick_api_base(client: httpx.Client) -> str:
    for base in ("http://localhost:8000", "http://localhost:5173"):
        try:
            r = client.get(f"{base}/v1/health", timeout=5.0)
            if r.status_code == 200:
                return base
        except httpx.HTTPError:
            continue
    raise RuntimeError("Neither http://localhost:8000 nor http://localhost:5173 responded 200.")


def _sanitize_documents(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for d in docs:
        item = dict(d)
        item["raw_path"] = None
        item["processed_path"] = None
        cleaned.append(item)
    return cleaned


def _scan_for_leaks(name: str, data: Any) -> list[str]:
    hits: list[str] = []
    serialized = json.dumps(data, ensure_ascii=False)
    for label, pattern in SECRET_AND_PATH_PATTERNS:
        m = pattern.search(serialized)
        if m:
            hits.append(f"{name}: matched {label} ({m.group(0)[:48]})")
    return hits


def _export_chunks_index() -> list[dict[str, Any]]:
    from qdrant_client import models

    settings = get_settings()
    store = QdrantStore(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        embedding_dim=settings.embedding_dim,
    )
    scroll_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="chunking_strategy",
                match=models.MatchValue(value="recursive_header"),
            )
        ]
    )

    chunks: list[dict[str, Any]] = []
    offset: Any = None
    while True:
        points, next_offset = store.client.scroll(
            collection_name=store.collection_name,
            scroll_filter=scroll_filter,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for pt in points:
            p = pt.payload or {}
            chunks.append(
                {
                    "doc_id": p.get("doc_id"),
                    "source_file": p.get("source_file"),
                    "section_path": p.get("section_path") or "",
                    "pivot_scope": p.get("pivot_scope"),
                    "source_learn_url": p.get("source_url"),
                    "ms_date": p.get("ms_date"),
                    "license": p.get("license"),
                    "text": p.get("text") or "",
                }
            )
        if next_offset is None:
            break
        offset = next_offset

    chunks.sort(
        key=lambda c: (
            str(c.get("source_file") or ""),
            str(c.get("section_path") or ""),
            str(c.get("text") or "")[:64],
        )
    )
    return chunks


def _write_json(path: Path, payload: Any) -> tuple[int, int]:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.write_bytes(raw)
    gz = gzip.compress(raw, compresslevel=9)
    return len(raw), len(gz)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    leaks: list[str] = []

    with httpx.Client(timeout=90.0) as client:
        base = _pick_api_base(client)
        print(f"Capturing snapshots from {base} ...")

        health = client.get(f"{base}/v1/health").raise_for_status().json()
        documents = _sanitize_documents(
            client.get(f"{base}/v1/documents").raise_for_status().json()
        )
        eval_latest = client.get(f"{base}/v1/eval/latest").raise_for_status().json()

        entries: list[dict[str, Any]] = []
        for q_spec in SAMPLE_QUERIES:
            q_text = q_spec["question"]
            responses: dict[str, Any] = {}
            for mode, dw, sw in (
                ("hybrid_reranked", 0.6, 0.4),
                ("dense_only", 1.0, 0.0),
            ):
                last_exc: Exception | None = None
                resp_json: dict[str, Any] | None = None
                for attempt in range(1, 4):
                    try:
                        r = client.post(
                            f"{base}/v1/ask",
                            json={
                                "question": q_text,
                                "mode": mode,
                                "chunking_strategy": "recursive_header",
                                "top_k": 5,
                                "dense_weight": dw,
                                "sparse_weight": sw,
                            },
                            timeout=120.0,
                        )
                        if r.status_code >= 500 and attempt < 3:
                            print(
                                f"    retrying [{mode}] {q_spec['label']} "
                                f"(HTTP {r.status_code}, attempt {attempt}/3)..."
                            )
                            time.sleep(3 * attempt)
                            continue
                        r.raise_for_status()
                        resp_json = r.json()
                        break
                    except httpx.HTTPError as exc:
                        last_exc = exc
                        if attempt < 3:
                            print(
                                f"    retrying [{mode}] {q_spec['label']} "
                                f"({exc.__class__.__name__}, attempt {attempt}/3)..."
                            )
                            time.sleep(3 * attempt)
                            continue
                        raise
                if resp_json is None:
                    raise RuntimeError(f"Failed [{mode}] {q_spec['label']}: {last_exc}")
                responses[mode] = resp_json
                top_src = (
                    resp_json["citations"][0]["source_file"]
                    if resp_json.get("citations")
                    else None
                )
                print(
                    f"  [{mode}] {q_spec['label']}: abstained={resp_json['abstained']} "
                    f"model={resp_json['model_used']} "
                    f"composite={resp_json['confidence']['composite']:.3f} "
                    f"top={top_src} "
                    f"total_ms={resp_json['latency_ms']['total_ms']:.1f}"
                )
            entries.append(
                {
                    "label": q_spec["label"],
                    "category": q_spec["category"],
                    "question": q_text,
                    "responses": responses,
                }
            )

        ask_snapshots = {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "entries": entries,
        }

    chunks_index = _export_chunks_index()
    print(f"Exported {len(chunks_index)} recursive_header chunks from Qdrant (no vectors).")

    files = {
        "health.json": health,
        "documents.json": documents,
        "eval_latest.json": eval_latest,
        "ask_snapshots.json": ask_snapshots,
        "chunks_index.json": chunks_index,
    }

    for fname, data in files.items():
        leaks.extend(_scan_for_leaks(fname, data))

    if leaks:
        print("SANITIZATION FAILED:")
        for leak in leaks:
            print("  -", leak)
        sys.exit(1)

    print("\nSnapshot sizes (raw / gzip):")
    for fname, data in files.items():
        raw_b, gz_b = _write_json(OUTPUT_DIR / fname, data)
        print(f"  {fname:20s} {raw_b/1024:8.1f} KB raw | {gz_b/1024:7.1f} KB gzip")
    print("Sanitization check: 0 secrets or local paths found.")


if __name__ == "__main__":
    main()
