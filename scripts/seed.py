#!/usr/bin/env python3
"""Idempotent corpus seeder indexing data/raw/azure-functions/ into Qdrant + SQLite."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure repo root is importable when invoked as `python scripts/seed.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clients.gemini_client import GeminiClient  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.db.qdrant_store import QdrantStore  # noqa: E402
from src.db.sqlite_store import SQLiteStore  # noqa: E402
from src.ingestion.loaders import build_manifest_index, load_corpus_manifest  # noqa: E402
from src.ingestion.pipeline import ingest_file  # noqa: E402
from src.models import ChunkingStrategy  # noqa: E402

ALL_STRATEGIES: tuple[ChunkingStrategy, ...] = ("fixed", "recursive_header", "semantic")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Index the pinned Azure Functions Markdown corpus into Qdrant & SQLite."
    )
    parser.add_argument(
        "--strategy",
        choices=[*ALL_STRATEGIES, "all"],
        default="recursive_header",
        help="Chunking strategy to index (default: recursive_header).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Override path to corpus_manifest.json.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of files to index (for smoke tests).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    args = parse_args(argv)
    settings = get_settings()

    manifest_path = args.manifest or settings.corpus_manifest_path
    manifest = load_corpus_manifest(manifest_path)
    if not manifest or not manifest.get("files"):
        print(
            f"ERROR: No files found in {manifest_path}. Run scripts/fetch_corpus.py first.",
            file=sys.stderr,
        )
        return 1

    manifest_index = build_manifest_index(manifest)
    files = list(manifest["files"])
    if args.limit is not None:
        files = files[: args.limit]

    strategies: tuple[ChunkingStrategy, ...] = (
        ALL_STRATEGIES if args.strategy == "all" else (args.strategy,)
    )

    sqlite_store = SQLiteStore(settings.sqlite_path)
    qdrant_store = QdrantStore(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        embedding_dim=settings.embedding_dim,
    )
    gemini_client = GeminiClient(
        api_key=settings.gemini_api_key,
        sqlite_store=sqlite_store,
        embedding_model=settings.embedding_model,
        embedding_dim=settings.embedding_dim,
        embed_batch_size=settings.embed_batch_size,
        llm_min_interval_sec=settings.llm_min_interval_sec,
    )

    qdrant_store.ensure_collection()
    print(
        f"Seeding {len(files)} files from {manifest_path} "
        f"(commit {manifest.get('commit_sha', 'unknown')[:12]}) "
        f"into collection '{settings.qdrant_collection}'"
    )
    print(f"Strategies: {', '.join(strategies)}")

    try:
        for strategy in strategies:
            print(f"\n=== Strategy: {strategy} ===")
            print(f"{'Source File':<58} {'Chunks':>6} {'Dups':>6} {'Incl':>6}")
            print("-" * 80)
            total_chunks = 0
            total_dups = 0
            total_incl = 0

            for entry in files:
                local_path = Path(entry["local_path"])
                if not local_path.exists():
                    print(
                        f"ERROR: Missing raw file {local_path}. Run scripts/fetch_corpus.py.",
                        file=sys.stderr,
                    )
                    return 1
                repo_path = entry["repo_path"]
                rel_source = repo_path.removeprefix("articles/azure-functions/")
                enriched = manifest_index.get(repo_path) or manifest_index.get(
                    local_path.as_posix()
                )

                record = ingest_file(
                    file_path=local_path,
                    sqlite_store=sqlite_store,
                    qdrant_store=qdrant_store,
                    gemini_client=gemini_client,
                    chunking_strategy=strategy,
                    source_file=rel_source,
                    manifest_entry=enriched,
                    processed_dir=settings.processed_dir,
                    dedup_cosine_threshold=settings.dedup_cosine_threshold,
                )
                total_chunks += record.chunk_count
                total_dups += record.duplicates_skipped
                total_incl += record.includes_stripped
                print(
                    f"{rel_source:<58} {record.chunk_count:>6} "
                    f"{record.duplicates_skipped:>6} {record.includes_stripped:>6}",
                    flush=True,
                )

            print("-" * 80)
            print(
                f"{'TOTAL (' + strategy + ')':<58} {total_chunks:>6} "
                f"{total_dups:>6} {total_incl:>6}"
            )
            cnt = qdrant_store.count_points(chunking_strategy=strategy)
            print(f"Qdrant points ({strategy}): {cnt}")

        print(f"\nTotal Qdrant points (all strategies): {qdrant_store.count_points()}")
        print(
            f"Embedding stats: cache_hits={gemini_client.stats.cache_hits}, "
            f"cache_misses={gemini_client.stats.cache_misses}, "
            f"api_calls={gemini_client.stats.api_calls}, "
            f"embedded_texts={gemini_client.stats.embedded_texts}, "
            f"sqlite_cache_rows={sqlite_store.count_cached_embeddings()}"
        )
        return 0
    finally:
        sqlite_store.close()


if __name__ == "__main__":
    raise SystemExit(main())
