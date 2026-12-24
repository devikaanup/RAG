#!/usr/bin/env python3
"""Fetch the pinned 24-file MicrosoftDocs/azure-docs Azure Functions subset.

Writes:
- data/raw/azure-functions/<subpath>.md  (gitignored)
- data/licenses/LICENSE & LICENSE-CODE   (gitignored)
- data/corpus_manifest.json              (committed)
- data/NOTICE.md                         (committed, CC-BY-4.0 + MIT attribution)

Uses pure httpx with zero paid APIs and never clones the multi-GB monorepo.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

REPO = "MicrosoftDocs/azure-docs"
BRANCH = "main"
PATH_PREFIX = "articles/azure-functions/"
LICENSE_DOCS = "CC-BY-4.0"
LICENSE_CODE = "MIT"
USER_AGENT = "azure-functions-rag-corpus-fetcher/1.0 (CC-BY-4.0 attribution; +https://github.com/MicrosoftDocs/azure-docs)"

# Curated 24-file subset from SPEC.md Section 7.7.1
CURATED_FILES: tuple[str, ...] = (
    # Hosting & Scaling (6)
    "articles/azure-functions/flex-consumption-plan.md",
    "articles/azure-functions/flex-consumption-how-to.md",
    "articles/azure-functions/flex-consumption-os-level-dependencies.md",
    "articles/azure-functions/functions-scale.md",
    "articles/azure-functions/event-driven-scaling.md",
    "articles/azure-functions/functions-concurrency.md",
    # Configuration, Deployment, Networking & Monitoring (6)
    "articles/azure-functions/functions-app-settings.md",
    "articles/azure-functions/functions-host-json.md",
    "articles/azure-functions/functions-deployment-technologies.md",
    "articles/azure-functions/functions-networking-options.md",
    "articles/azure-functions/manage-connections.md",
    "articles/azure-functions/functions-monitoring.md",
    # Reliability, Versions & Diagnostics (4)
    "articles/azure-functions/functions-best-practices.md",
    "articles/azure-functions/functions-recover-storage-account.md",
    "articles/azure-functions/functions-versions.md",
    "articles/azure-functions/errors-diagnostics/diagnostic-events/azfd0010.md",
    # Triggers & Bindings (5)
    "articles/azure-functions/functions-triggers-bindings.md",
    "articles/azure-functions/functions-bindings-storage-blob-trigger.md",
    "articles/azure-functions/functions-bindings-storage-queue-trigger.md",
    "articles/azure-functions/functions-bindings-service-bus-trigger.md",
    "articles/azure-functions/functions-bindings-timer.md",
    # Language Developer References (3)
    "articles/azure-functions/functions-reference-python.md",
    "articles/azure-functions/functions-reference-node.md",
    "articles/azure-functions/dotnet-isolated-process-guide.md",
)

LICENSE_FILES: tuple[tuple[str, str], ...] = (
    ("LICENSE", "LICENSE"),
    ("LICENSE-CODE", "LICENSE-CODE"),
)

_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_FRONTMATTER_RE = re.compile(r"\A\ufeff?---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_frontmatter(raw_bytes: bytes) -> tuple[str | None, str | None]:
    """Extract (title, ms_date) from leading YAML frontmatter."""
    text = raw_bytes.decode("utf-8", errors="replace")
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return None, None
    try:
        meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return None, None
    if not isinstance(meta, dict):
        return None, None

    raw_title = meta.get("title")
    title = str(raw_title).strip() if raw_title is not None else None

    raw_date = meta.get("ms.date")
    if isinstance(raw_date, (dt.date, dt.datetime)):
        ms_date: str | None = raw_date.isoformat()
    elif raw_date is not None:
        ms_date = str(raw_date).strip() or None
    else:
        ms_date = None

    return title, ms_date


def derive_learn_url(repo_path: str) -> str:
    """Map articles/azure-functions/<slug>.md to canonical Microsoft Learn URL."""
    rel = repo_path.removeprefix(PATH_PREFIX)
    if rel.endswith(".md"):
        rel = rel[:-3]
    return f"https://learn.microsoft.com/en-us/azure/azure-functions/{rel}"


def build_raw_url(commit_sha: str, repo_path: str) -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{commit_sha}/{repo_path}"


def request_with_retry(
    client: httpx.Client,
    url: str,
    headers: dict[str, str] | None = None,
    max_retries: int = 3,
) -> httpx.Response:
    """GET URL with exponential backoff on 429, 5xx, and transient transport errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.get(url, headers=headers)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                backoff = 2**attempt
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    backoff = max(backoff, int(retry_after))
                print(
                    f"  [retry {attempt + 1}/{max_retries}] HTTP {resp.status_code} for {url}; "
                    f"sleeping {backoff}s",
                    file=sys.stderr,
                )
                time.sleep(backoff)
                continue
            return resp
        except httpx.RequestError as exc:
            last_exc = exc
            if attempt < max_retries:
                backoff = 2**attempt
                print(
                    f"  [retry {attempt + 1}/{max_retries}] {exc} for {url}; sleeping {backoff}s",
                    file=sys.stderr,
                )
                time.sleep(backoff)
                continue
            raise
    if last_exc:
        raise last_exc
    raise RuntimeError(f"Unexpected retry termination for {url}")


def resolve_commit_sha(
    client: httpx.Client,
    manifest_path: Path,
    pin_commit: str | None,
    update_pin: bool,
) -> tuple[str, str]:
    """Return (commit_sha, source_description)."""
    if pin_commit is not None:
        if not _SHA_RE.match(pin_commit):
            raise ValueError(f"--pin-commit must be a 40-char hex SHA, got: {pin_commit!r}")
        return pin_commit.lower(), "cli --pin-commit"

    if manifest_path.exists() and not update_pin:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        sha = existing.get("commit_sha")
        if not isinstance(sha, str) or not _SHA_RE.match(sha):
            raise ValueError(
                f"Existing manifest {manifest_path} has invalid commit_sha: {sha!r}. "
                "Pass --update-pin or --pin-commit."
            )
        return sha.lower(), f"existing manifest ({manifest_path})"

    api_url = f"https://api.github.com/repos/{REPO}/commits/{BRANCH}"
    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    resp = request_with_retry(client, api_url, headers=headers)
    if resp.status_code != 200:
        raise RuntimeError(
            f"Failed to resolve latest commit SHA from {api_url}: HTTP {resp.status_code} "
            f"{resp.text[:300]}"
        )
    data = resp.json()
    sha = data.get("sha")
    if not isinstance(sha, str) or not _SHA_RE.match(sha):
        raise RuntimeError(f"GitHub API returned unexpected SHA payload: {sha!r}")
    return sha.lower(), f"GitHub API ({REPO}@{BRANCH})"


def load_existing_file_map(manifest_path: Path, commit_sha: str) -> dict[str, dict[str, Any]]:
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if data.get("commit_sha", "").lower() != commit_sha.lower():
        return {}
    return {
        entry["repo_path"]: entry
        for entry in data.get("files", [])
        if isinstance(entry, dict) and "repo_path" in entry
    }


def render_notice_md(manifest: dict[str, Any]) -> str:
    commit_sha = manifest["commit_sha"]
    fetched_at = manifest["fetched_at_utc"]
    files = manifest["files"]

    rows = [
        "| Repo Path | Title | `ms.date` | Bytes | SHA-256 (prefix) |",
        "| :--- | :--- | :--- | ---: | :--- |",
    ]
    for f in files:
        title = (f.get("title") or "—").replace("|", "\\|")
        ms_date = f.get("ms_date") or "—"
        rows.append(
            f"| [`{f['repo_path']}`]({f['source_learn_url']}) | {title} | {ms_date} "
            f"| {f['bytes']} | `{f['sha256'][:12]}` |"
        )
    table = "\n".join(rows)

    return f"""# Third-Party Notices & Corpus Attribution

This file is auto-generated by `scripts/fetch_corpus.py`.

## Source & Pinned Revision
- **Repository:** [{REPO}](https://github.com/{REPO})
- **Published Documentation:** [Azure Functions documentation on Microsoft Learn](https://learn.microsoft.com/en-us/azure/azure-functions/)
- **Branch:** `{manifest['branch']}`
- **Pinned Commit SHA:** `{commit_sha}`
- **Fetched At (UTC):** `{fetched_at}`
- **File Count:** {len(files)} Markdown files under `{PATH_PREFIX}`

## Copyright Notice
Copyright © Microsoft Corporation and contributors. Upstream license files are downloaded alongside
the corpus into `data/licenses/LICENSE` and `data/licenses/LICENSE-CODE` (gitignored).

## Licenses
- **Documentation prose:** Creative Commons Attribution 4.0 International (**CC-BY-4.0**) —
  [https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/)
  (upstream `LICENSE`: https://raw.githubusercontent.com/{REPO}/{commit_sha}/LICENSE)
- **Code samples:** **MIT License**
  (upstream `LICENSE-CODE`: https://raw.githubusercontent.com/{REPO}/{commit_sha}/LICENSE-CODE)
- **Third-party notices:** See upstream
  [`ThirdPartyNotices`](https://raw.githubusercontent.com/{REPO}/{commit_sha}/ThirdPartyNotices)
  in `{REPO}`.

## Modifications Made (CC-BY-4.0 §3(a)(1)(B))
This project fetches a pinned 24-file subset of `{REPO}`, strips YAML frontmatter into structured
metadata, normalizes DocFX directives (`[!INCLUDE]`, `:::zone`, `:::image`, `:::code`, tab headings,
and alert markers), prepends `[title > section]` breadcrumbs (and `| pivot: <scope>` markers inside
DocFX zones), splits documents into overlapping or semantic chunks, filters near-duplicates
(`cosine > 0.95`), and stores dense vector and sparse BM25 indexes locally for RAG evaluation.

## Warranty Disclaimer
This material is provided **"as is"**, without warranty of any kind, express or implied,
in accordance with Section 5 of CC-BY-4.0 and the MIT License.

## No Endorsement / Trademark Notice
Independent portfolio project. Not affiliated with, sponsored by, or endorsed by Microsoft
Corporation. Azure and Microsoft Learn are trademarks of the Microsoft group of companies.

## Pinned Corpus Files
{table}
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the pinned 24-file MicrosoftDocs/azure-docs Azure Functions subset."
    )
    parser.add_argument(
        "--pin-commit",
        default=None,
        help="Pin to a specific 40-char commit SHA.",
    )
    parser.add_argument(
        "--update-pin",
        action="store_true",
        help="Ignore existing manifest commit SHA and resolve latest main commit.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if local SHA-256 matches the manifest.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve commit SHA and print planned downloads without writing files.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/corpus_manifest.json"),
        help="Path to write/read corpus_manifest.json (default: data/corpus_manifest.json).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw/azure-functions"),
        help="Directory for fetched Markdown files (default: data/raw/azure-functions).",
    )
    parser.add_argument(
        "--licenses-dir",
        type=Path,
        default=Path("data/licenses"),
        help="Directory for fetched LICENSE and LICENSE-CODE (default: data/licenses).",
    )
    parser.add_argument(
        "--notice",
        type=Path,
        default=Path("data/NOTICE.md"),
        help="Path to generated NOTICE.md (default: data/NOTICE.md).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.pin_commit and args.update_pin:
        print("Error: --pin-commit and --update-pin are mutually exclusive.", file=sys.stderr)
        return 2

    timeout = httpx.Timeout(30.0, connect=15.0)
    with httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
        follow_redirects=True,
    ) as client:
        commit_sha, sha_source = resolve_commit_sha(
            client, args.manifest, args.pin_commit, args.update_pin
        )
        print(f"Pinned commit: {commit_sha} (from {sha_source})")
        print(f"Target corpus files: {len(CURATED_FILES)}")

        if args.dry_run:
            for repo_path in CURATED_FILES:
                rel = repo_path.removeprefix(PATH_PREFIX)
                print(f"  [dry-run] {build_raw_url(commit_sha, repo_path)} -> {args.out_dir / rel}")
            for repo_file, local_name in LICENSE_FILES:
                print(
                    f"  [dry-run] {build_raw_url(commit_sha, repo_file)} "
                    f"-> {args.licenses_dir / local_name}"
                )
            return 0

        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.licenses_dir.mkdir(parents=True, exist_ok=True)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.notice.parent.mkdir(parents=True, exist_ok=True)

        existing_map = load_existing_file_map(args.manifest, commit_sha)
        failures: list[str] = []
        manifest_files: list[dict[str, Any]] = []
        downloaded_count = 0
        reused_count = 0

        # Fetch curated Markdown files
        for idx, repo_path in enumerate(CURATED_FILES, start=1):
            rel_subpath = repo_path.removeprefix(PATH_PREFIX)
            local_path = args.out_dir / rel_subpath
            raw_url = build_raw_url(commit_sha, repo_path)
            learn_url = derive_learn_url(repo_path)

            existing = existing_map.get(repo_path)
            if (
                not args.force
                and existing is not None
                and local_path.exists()
                and sha256_bytes(local_path.read_bytes()) == existing.get("sha256")
            ):
                content = local_path.read_bytes()
                digest = existing["sha256"]
                title = existing.get("title")
                ms_date = existing.get("ms_date")
                if title is None and ms_date is None:
                    title, ms_date = parse_frontmatter(content)
                reused_count += 1
                print(f"  [{idx:02d}/{len(CURATED_FILES)}] OK (cached) {rel_subpath}")
            else:
                resp = request_with_retry(client, raw_url)
                if resp.status_code != 200:
                    failures.append(f"{repo_path} (HTTP {resp.status_code}: {raw_url})")
                    print(
                        f"  [{idx:02d}/{len(CURATED_FILES)}] FAIL HTTP {resp.status_code} "
                        f"{rel_subpath}",
                        file=sys.stderr,
                    )
                    continue
                content = resp.content
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_bytes(content)
                digest = sha256_bytes(content)
                title, ms_date = parse_frontmatter(content)
                downloaded_count += 1
                print(
                    f"  [{idx:02d}/{len(CURATED_FILES)}] OK ({len(content):>6} bytes) "
                    f"{rel_subpath}"
                )

            manifest_files.append(
                {
                    "repo_path": repo_path,
                    "local_path": local_path.as_posix(),
                    "raw_url": raw_url,
                    "source_learn_url": learn_url,
                    "sha256": digest,
                    "bytes": len(content),
                    "title": title,
                    "ms_date": ms_date,
                }
            )

        # Fetch upstream LICENSE and LICENSE-CODE
        for repo_file, local_name in LICENSE_FILES:
            raw_url = build_raw_url(commit_sha, repo_file)
            dest = args.licenses_dir / local_name
            resp = request_with_retry(client, raw_url)
            if resp.status_code != 200:
                failures.append(f"{repo_file} (HTTP {resp.status_code}: {raw_url})")
                print(f"  [license] FAIL HTTP {resp.status_code} {repo_file}", file=sys.stderr)
                continue
            dest.write_bytes(resp.content)
            print(f"  [license] OK ({len(resp.content):>6} bytes) {dest.as_posix()}")

        if failures:
            print("\nERROR: One or more files failed to download:", file=sys.stderr)
            for item in failures:
                print(f"  - {item}", file=sys.stderr)
            return 1

        manifest = {
            "repo": REPO,
            "branch": BRANCH,
            "commit_sha": commit_sha,
            "fetched_at_utc": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat(),
            "license_docs": LICENSE_DOCS,
            "license_code": LICENSE_CODE,
            "files": manifest_files,
        }
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        args.notice.write_text(render_notice_md(manifest), encoding="utf-8")

        print(
            f"\nDone: {len(manifest_files)}/{len(CURATED_FILES)} files "
            f"({downloaded_count} downloaded, {reused_count} cached)."
        )
        print(f"Manifest written: {args.manifest.as_posix()}")
        print(f"Notice written:   {args.notice.as_posix()}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
