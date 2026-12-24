"""Document loaders with full DocFX Markdown normalization (SPEC.md Section 7.1)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

import yaml
from bs4 import BeautifulSoup, Tag
from pypdf import PdfReader

from src.models import DEFAULT_LICENSE, NormalizedDoc, NormalizedSection

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".md", ".markdown", ".txt", ".html", ".htm", ".pdf"}
)

_FRONTMATTER_RE = re.compile(r"\A\ufeff?---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_INCLUDE_RE = re.compile(r"\[!INCLUDE\s*\[[^\]]*\]\([^)]*\)\s*\]", re.IGNORECASE)
_IMAGE_BLOCK_RE = re.compile(r":::\s*image\b(.*?):::", re.IGNORECASE | re.DOTALL)
_IMAGE_ALT_RE = re.compile(r'alt-text\s*=\s*"([^"]*)"', re.IGNORECASE)
_IMAGE_ALT_SINGLE_RE = re.compile(r"alt-text\s*=\s*'([^']*)'", re.IGNORECASE)
_CODE_DIRECTIVE_RE = re.compile(r":::\s*code\b(.*?):::", re.IGNORECASE | re.DOTALL)
_ATTR_RE = re.compile(r'([a-zA-Z0-9_-]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')')
_ZONE_OPEN_RE = re.compile(r"^\s*:::\s*zone(?:\s+(.*?))?\s*$", re.IGNORECASE)
_ZONE_END_RE = re.compile(r"^\s*:::\s*zone-end\s*$", re.IGNORECASE)
_TAB_HEADING_RE = re.compile(r"^\s*(#{1,6})\s*\[([^\]]+)\]\(#tab/[^)]+\)\s*$")
_ALERT_START_RE = re.compile(
    r"^\s*>\s*\[!(NOTE|IMPORTANT|WARNING|TIP|CAUTION)\]\s*$",
    re.IGNORECASE,
)
_ALERT_INLINE_RE = re.compile(
    r"^\s*>\s*\[!(NOTE|IMPORTANT|WARNING|TIP|CAUTION)\]\s+(.+)$",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_REL_MD_LINK_RE = re.compile(
    r"(?<!\!)\[([^\]]+)\]\((?!https?://|mailto:|#)([^)]*?\.mdx?(?:#[^)]*)?)\)",
    re.IGNORECASE,
)
_TAB_RULE_RE = re.compile(r"^\s*(?:---|\*\s*\*\s*\*)\s*$")
_DECORATIVE_ALT_WORDS = frozenset({"screenshot", "image", "icon", "logo", "diagram", "graphic", ""})

_MIME_OVERRIDES = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".html": "text/html",
    ".htm": "text/html",
    ".pdf": "application/pdf",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_doc_id(source_file: str) -> str:
    """Deterministic document ID derived from normalized source_file path."""
    return hashlib.sha256(source_file.encode("utf-8")).hexdigest()[:16]


def load_corpus_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load corpus_manifest.json if present."""
    path = Path(manifest_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_manifest_index(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index manifest file entries by local_path, repo_path, relative subpath, and filename."""
    index: dict[str, dict[str, Any]] = {}
    repo = manifest.get("repo")
    commit_sha = manifest.get("commit_sha")
    lic_docs = manifest.get("license_docs", "CC-BY-4.0")
    lic_code = manifest.get("license_code", "MIT")
    combined_license = f"{lic_docs} (docs) / {lic_code} (code samples)"

    for entry in manifest.get("files", []):
        if not isinstance(entry, dict):
            continue
        enriched = {
            **entry,
            "source_repo": repo,
            "commit_sha": commit_sha,
            "source_url": entry.get("source_learn_url"),
            "license": combined_license,
        }
        for key in ("local_path", "repo_path"):
            val = entry.get(key)
            if isinstance(val, str):
                norm = val.replace("\\", "/")
                index[norm] = enriched
                if norm.startswith("articles/azure-functions/"):
                    index[norm.removeprefix("articles/azure-functions/")] = enriched
                if norm.startswith("data/raw/azure-functions/"):
                    index[norm.removeprefix("data/raw/azure-functions/")] = enriched
        if isinstance(entry.get("repo_path"), str):
            index.setdefault(Path(entry["repo_path"]).name, enriched)
    return index


def _mask_fenced_blocks(text: str) -> tuple[str, list[str]]:
    """Temporarily replace fenced code blocks with unique placeholders."""
    blocks: list[str] = []
    out_lines: list[str] = []
    in_fence = False
    fence_marker = ""
    current: list[str] = []

    for line in text.splitlines(keepends=True):
        m = _FENCE_RE.match(line)
        if not in_fence and m:
            in_fence = True
            fence_marker = m.group(1)[0] * len(m.group(1))
            current = [line]
        elif in_fence:
            current.append(line)
            stripped = line.lstrip()
            if stripped.startswith(fence_marker) and stripped.strip(fence_marker[0]).strip() == "":
                token = f"\x00CODEBLOCK_{len(blocks)}\x00"
                blocks.append("".join(current).rstrip("\r\n"))
                out_lines.append(token + "\n")
                in_fence = False
                fence_marker = ""
                current = []
        else:
            out_lines.append(line)

    if in_fence and current:
        token = f"\x00CODEBLOCK_{len(blocks)}\x00"
        blocks.append("".join(current).rstrip("\r\n"))
        out_lines.append(token + "\n")

    return "".join(out_lines), blocks


def _restore_fenced_blocks(text: str, blocks: list[str]) -> str:
    for idx, block in enumerate(blocks):
        text = text.replace(f"\x00CODEBLOCK_{idx}\x00", block)
    return text


def _parse_attrs(attr_str: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for match in _ATTR_RE.finditer(attr_str):
        key = match.group(1).lower()
        val = match.group(2) if match.group(2) is not None else (match.group(3) or "")
        attrs[key] = val.strip()
    return attrs


def _replace_image_block(match: re.Match[str]) -> str:
    attrs_raw = match.group(1)
    m_alt = _IMAGE_ALT_RE.search(attrs_raw) or _IMAGE_ALT_SINGLE_RE.search(attrs_raw)
    if not m_alt:
        return ""
    alt = re.sub(r"\s+", " ", m_alt.group(1)).strip()
    if alt.lower() in _DECORATIVE_ALT_WORDS:
        return ""
    return f"[Diagram: {alt}]"


def _replace_code_directive(match: re.Match[str]) -> str:
    attrs = _parse_attrs(match.group(1))
    lang = attrs.get("language", "text")
    source = attrs.get("source", "")
    basename = Path(source.replace("\\", "/")).name if source else "sample"
    return f"[Code sample ({lang}): {basename}]"


def _parse_yaml_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text
    body = raw_text[match.end() :]
    try:
        parsed = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return {}, body
    if not isinstance(parsed, dict):
        return {}, body

    # Normalize date objects to ISO strings
    meta: dict[str, Any] = {}
    for key, val in parsed.items():
        if isinstance(val, (dt.date, dt.datetime)):
            meta[str(key)] = val.isoformat()
        else:
            meta[str(key)] = val
    return meta, body


def _normalize_alerts(lines: list[str]) -> list[str]:
    """Rewrite DocFX > [!NOTE] / [!WARNING] etc. alerts while keeping their full body."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m_start = _ALERT_START_RE.match(line)
        m_inline = _ALERT_INLINE_RE.match(line)
        if m_start:
            kind = m_start.group(1).upper()
            body_lines: list[str] = []
            i += 1
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                stripped = re.sub(r"^\s*>\s?", "", lines[i]).rstrip()
                if stripped or body_lines:
                    body_lines.append(stripped)
                i += 1
            if body_lines:
                out.append(f"{kind}: {body_lines[0]}")
                out.extend(body_lines[1:])
            else:
                out.append(f"{kind}:")
            out.append("")
            continue
        if m_inline:
            kind = m_inline.group(1).upper()
            first = m_inline.group(2).strip()
            out.append(f"{kind}: {first}")
            i += 1
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                stripped = re.sub(r"^\s*>\s?", "", lines[i]).rstrip()
                if stripped:
                    out.append(stripped)
                i += 1
            out.append("")
            continue
        out.append(line)
        i += 1
    return out


def _clean_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_docfx_markdown(
    raw_text: str,
    fallback_title: str,
) -> tuple[dict[str, Any], str, list[NormalizedSection], int]:
    """Normalize Microsoft Learn / DocFX Markdown into clean text + pivot-aware sections.

    Returns (frontmatter_meta, normalized_body, sections, includes_stripped).
    """
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    meta, body = _parse_yaml_frontmatter(text)
    doc_title = str(meta.get("title") or fallback_title).strip() or fallback_title

    # Protect fenced code blocks from directive/heading/link rewriting
    masked_body, code_blocks = _mask_fenced_blocks(body)

    # Strip HTML comments outside code blocks (e.g. <!-- markdownlint-disable -->)
    masked_body = re.sub(r"<!--.*?-->", "", masked_body, flags=re.DOTALL)

    # Strip unresolved [!INCLUDE ...] tags and count them
    masked_body, includes_stripped = _INCLUDE_RE.subn("", masked_body)

    # Strip :::image ... ::: directive blocks (keeping meaningful alt-text as [Diagram: ...])
    masked_body = _IMAGE_BLOCK_RE.sub(_replace_image_block, masked_body)

    # Convert :::code ... ::: external code references
    masked_body = _CODE_DIRECTIVE_RE.sub(_replace_code_directive, masked_body)

    # Unwrap relative .md links to plain readable link text
    masked_body = _REL_MD_LINK_RE.sub(r"\1", masked_body)

    raw_lines = masked_body.split("\n")
    alert_lines = _normalize_alerts(raw_lines)

    # Line-by-line pass: tabs, zone pivots, and heading stack -> NormalizedSection list
    processed_lines: list[str] = []
    sections: list[NormalizedSection] = []
    heading_stack: list[tuple[int, str]] = []
    pivot_stack: list[str] = []
    in_tab_group = False
    current_lines: list[str] = []

    def _current_heading_path() -> str:
        parts = [doc_title]
        for _, h_text in heading_stack:
            if h_text and h_text.lower() != doc_title.lower() and h_text != parts[-1]:
                parts.append(h_text)
        return " > ".join(parts)

    def _current_pivot() -> str | None:
        return ", ".join(pivot_stack) if pivot_stack else None

    def _flush_section() -> None:
        nonlocal current_lines
        joined = _restore_fenced_blocks("\n".join(current_lines), code_blocks)
        cleaned = _clean_whitespace(joined)
        if cleaned:
            sections.append(
                NormalizedSection(
                    heading_path=_current_heading_path(),
                    pivot_scope=_current_pivot(),
                    page_number=None,
                    text=cleaned,
                )
            )
        current_lines = []

    for line in alert_lines:
        # Zone end (MUST check before _ZONE_OPEN_RE)
        if _ZONE_END_RE.match(line):
            _flush_section()
            if pivot_stack:
                pivot_stack.pop()
            continue

        # Zone open
        m_zone_open = _ZONE_OPEN_RE.match(line)
        if m_zone_open:
            _flush_section()
            attrs = _parse_attrs(m_zone_open.group(1) or "")
            pivot_val = attrs.get("pivot")
            if pivot_val:
                pivot_stack.append(pivot_val)
                marker = f"[Applies to: {pivot_val}]"
                processed_lines.append(marker)
                current_lines.append(marker)
            else:
                # Marker for non-pivot zone (e.g. target="chromeless")
                pivot_stack.append("")
            continue

        # DocFX tab heading: # [Portal](#tab/portal)
        m_tab = _TAB_HEADING_RE.match(line)
        if m_tab:
            _flush_section()
            in_tab_group = True
            label = m_tab.group(2).strip()
            tab_text = f"Tab: {label}"
            heading_stack = [(l_lvl, l_txt) for l_lvl, l_txt in heading_stack if l_lvl < 4]
            heading_stack.append((4, tab_text))
            norm_heading = f"#### {tab_text}"
            processed_lines.append(norm_heading)
            continue

        # Strip --- rule when closing a tab block
        if in_tab_group and _TAB_RULE_RE.match(line):
            in_tab_group = False
            continue

        # Standard Markdown heading
        m_heading = _HEADING_RE.match(line)
        if m_heading:
            level = len(m_heading.group(1))
            title_text = m_heading.group(2).strip()
            _flush_section()
            if level <= 3:
                in_tab_group = False
            heading_stack = [(l_lvl, l_txt) for l_lvl, l_txt in heading_stack if l_lvl < level]
            heading_stack.append((level, title_text))
            processed_lines.append(f"{m_heading.group(1)} {title_text}")
            continue

        processed_lines.append(line)
        current_lines.append(line)

    _flush_section()

    # Drop empty pivot sentinel strings
    for sec in sections:
        if sec.pivot_scope is not None:
            cleaned_pivots = [p.strip() for p in sec.pivot_scope.split(",") if p.strip()]
            sec.pivot_scope = ", ".join(cleaned_pivots) if cleaned_pivots else None

    full_body = _restore_fenced_blocks("\n".join(processed_lines), code_blocks)
    full_body = _clean_whitespace(full_body)
    return meta, full_body, sections, includes_stripped


def _resolve_provenance(
    path: Path,
    manifest_entry: dict[str, Any] | None,
    meta: dict[str, Any],
) -> dict[str, str | None]:
    source_repo = None
    commit_sha = None
    source_url = None
    ms_date = meta.get("ms.date")
    if isinstance(ms_date, (dt.date, dt.datetime)):
        ms_date = ms_date.isoformat()
    elif ms_date is not None:
        ms_date = str(ms_date).strip() or None
    lic = None

    if manifest_entry:
        source_repo = manifest_entry.get("source_repo") or manifest_entry.get("repo")
        commit_sha = manifest_entry.get("commit_sha")
        source_url = manifest_entry.get("source_url") or manifest_entry.get("source_learn_url")
        ms_date = ms_date or manifest_entry.get("ms_date")
        lic = manifest_entry.get("license") or DEFAULT_LICENSE

    return {
        "source_repo": source_repo,
        "commit_sha": commit_sha,
        "source_url": source_url,
        "ms_date": ms_date,
        "license": lic,
    }


def _load_markdown(
    path: Path,
    raw_bytes: bytes,
    source_file: str,
    manifest_entry: dict[str, Any] | None,
) -> NormalizedDoc:
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    fallback_title = path.stem.replace("-", " ").replace("_", " ").title()
    meta, body, sections, includes_stripped = normalize_docfx_markdown(raw_text, fallback_title)
    title = str(meta.get("title") or (manifest_entry or {}).get("title") or fallback_title).strip()
    prov = _resolve_provenance(path, manifest_entry, meta)
    return NormalizedDoc(
        doc_id=make_doc_id(source_file),
        source_file=source_file,
        mime_type=_MIME_OVERRIDES[path.suffix.lower()],
        file_sha256=sha256_bytes(raw_bytes),
        title=title,
        description=str(meta["description"]).strip() if meta.get("description") else None,
        zone_pivot_groups=(
            str(meta["zone_pivot_groups"]).strip() if meta.get("zone_pivot_groups") else None
        ),
        text=body,
        sections=sections,
        includes_stripped=includes_stripped,
        frontmatter=meta,
        raw_path=path.as_posix(),
        **prov,
    )


def _load_txt(
    path: Path,
    raw_bytes: bytes,
    source_file: str,
    manifest_entry: dict[str, Any] | None,
) -> NormalizedDoc:
    text = _clean_whitespace(raw_bytes.decode("utf-8", errors="replace"))
    title = path.stem.replace("-", " ").replace("_", " ").strip() or path.name
    prov = _resolve_provenance(path, manifest_entry, {})
    return NormalizedDoc(
        doc_id=make_doc_id(source_file),
        source_file=source_file,
        mime_type="text/plain",
        file_sha256=sha256_bytes(raw_bytes),
        title=title,
        text=text,
        sections=[NormalizedSection(heading_path=title, text=text)] if text else [],
        raw_path=path.as_posix(),
        **prov,
    )


def _load_html(
    path: Path,
    raw_bytes: bytes,
    source_file: str,
    manifest_entry: dict[str, Any] | None,
) -> NormalizedDoc:
    soup = BeautifulSoup(raw_bytes.decode("utf-8", errors="replace"), "html.parser")
    for tag in soup.find_all(["script", "style", "nav", "footer"]):
        tag.decompose()

    title_tag = soup.find("title")
    title = (
        title_tag.get_text(" ", strip=True)
        if title_tag
        else path.stem.replace("-", " ").replace("_", " ").title()
    )
    root = soup.find("main") or soup.find("article") or soup.body or soup

    heading_stack: list[tuple[int, str]] = []
    sections: list[NormalizedSection] = []
    current_parts: list[str] = []
    all_parts: list[str] = []

    def _heading_path() -> str:
        parts = [title]
        for _, h_text in heading_stack:
            if h_text.lower() != title.lower() and h_text != parts[-1]:
                parts.append(h_text)
        return " > ".join(parts)

    def _flush() -> None:
        nonlocal current_parts
        joined = _clean_whitespace("\n\n".join(p for p in current_parts if p.strip()))
        if joined:
            sections.append(NormalizedSection(heading_path=_heading_path(), text=joined))
        current_parts = []

    for elem in root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "pre", "li", "table"]):
        if not isinstance(elem, Tag):
            continue
        if elem.find_parent(["pre", "table"]) is not None:
            continue
        name = elem.name.lower()
        if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            _flush()
            lvl = int(name[1])
            h_txt = elem.get_text(" ", strip=True)
            if h_txt:
                heading_stack = [(l_lvl, l_txt) for l_lvl, l_txt in heading_stack if l_lvl < lvl]
                heading_stack.append((lvl, h_txt))
                all_parts.append(f"{'#' * lvl} {h_txt}")
        elif name == "pre":
            code_tag = elem.find("code")
            lang = ""
            if code_tag and code_tag.get("class"):
                for cls in code_tag.get("class", []):
                    if cls.startswith("language-"):
                        lang = cls.removeprefix("language-")
                        break
            code_text = elem.get_text().rstrip("\n")
            block = f"```{lang}\n{code_text}\n```"
            current_parts.append(block)
            all_parts.append(block)
        elif name == "table":
            rows: list[str] = []
            for tr in elem.find_all("tr"):
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if cells:
                    rows.append("| " + " | ".join(cells) + " |")
            if rows:
                table_md = "\n".join(rows)
                current_parts.append(table_md)
                all_parts.append(table_md)
        elif name == "li":
            txt = elem.get_text(" ", strip=True)
            if txt:
                bullet = f"- {txt}"
                current_parts.append(bullet)
                all_parts.append(bullet)
        else:
            txt = elem.get_text(" ", strip=True)
            if txt:
                current_parts.append(txt)
                all_parts.append(txt)

    _flush()
    full_text = _clean_whitespace("\n\n".join(all_parts))
    prov = _resolve_provenance(path, manifest_entry, {})
    return NormalizedDoc(
        doc_id=make_doc_id(source_file),
        source_file=source_file,
        mime_type="text/html",
        file_sha256=sha256_bytes(raw_bytes),
        title=title,
        text=full_text,
        sections=sections,
        raw_path=path.as_posix(),
        **prov,
    )


def _collapse_pdf_wraps(page_text: str) -> str:
    """Collapse broken single-line wraps while keeping paragraph breaks."""
    text = page_text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = re.split(r"\n{2,}", text)
    cleaned_paras: list[str] = []
    for para in paragraphs:
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        if not lines:
            continue
        merged = lines[0]
        for nxt in lines[1:]:
            if merged.endswith("-") and nxt and nxt[0].islower():
                merged = merged[:-1] + nxt
            else:
                merged = f"{merged} {nxt}"
        cleaned_paras.append(merged)
    return "\n\n".join(cleaned_paras).strip()


def _load_pdf(
    path: Path,
    raw_bytes: bytes,
    source_file: str,
    manifest_entry: dict[str, Any] | None,
) -> NormalizedDoc:
    reader = PdfReader(str(path))
    meta_title = None
    if reader.metadata and getattr(reader.metadata, "title", None):
        meta_title = str(reader.metadata.title).strip() or None
    title = meta_title or path.stem.replace("-", " ").replace("_", " ").title()

    sections: list[NormalizedSection] = []
    page_texts: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        cleaned = _collapse_pdf_wraps(extracted)
        if cleaned:
            sections.append(
                NormalizedSection(
                    heading_path=f"{title} > Page {idx}",
                    page_number=idx,
                    text=cleaned,
                )
            )
            page_texts.append(cleaned)

    prov = _resolve_provenance(path, manifest_entry, {})
    return NormalizedDoc(
        doc_id=make_doc_id(source_file),
        source_file=source_file,
        mime_type="application/pdf",
        file_sha256=sha256_bytes(raw_bytes),
        title=title,
        text=_clean_whitespace("\n\n".join(page_texts)),
        sections=sections,
        raw_path=path.as_posix(),
        **prov,
    )


def guess_mime_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[ext]
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def load_document(
    path: str | Path,
    source_file: str | None = None,
    manifest_entry: dict[str, Any] | None = None,
) -> NormalizedDoc:
    """Load a supported document (.md, .txt, .html, .pdf) into a NormalizedDoc."""
    file_path = Path(path)
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension {ext!r}. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    raw_bytes = file_path.read_bytes()
    resolved_source = (source_file or file_path.name).replace("\\", "/")

    if ext in {".md", ".markdown"}:
        return _load_markdown(file_path, raw_bytes, resolved_source, manifest_entry)
    if ext == ".txt":
        return _load_txt(file_path, raw_bytes, resolved_source, manifest_entry)
    if ext in {".html", ".htm"}:
        return _load_html(file_path, raw_bytes, resolved_source, manifest_entry)
    if ext == ".pdf":
        return _load_pdf(file_path, raw_bytes, resolved_source, manifest_entry)
    raise ValueError(f"Unhandled extension: {ext!r}")
