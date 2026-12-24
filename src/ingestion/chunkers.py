"""Chunking strategies: fixed, recursive_header, and semantic (SPEC.md Section 7.1)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence

import numpy as np

from src.db.qdrant_store import make_point_id
from src.models import Chunk, ChunkingStrategy, NormalizedDoc, NormalizedSection

EmbedFn = Callable[[Sequence[str]], list[list[float]]]

_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])"
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def format_display_text(
    section_path: str,
    text: str,
    pivot_scope: str | None = None,
) -> str:
    """Prepend [doc_title > heading hierarchy] (plus | pivot: <scope> when inside a zone)."""
    clean_section = section_path.strip()
    if pivot_scope and pivot_scope.strip():
        header = f"[{clean_section} | pivot: {pivot_scope.strip()}]"
    else:
        header = f"[{clean_section}]"
    return f"{header}\n{text.strip()}"


def _make_chunk(
    doc: NormalizedDoc,
    strategy: ChunkingStrategy,
    index: int,
    text: str,
    section_path: str,
    pivot_scope: str | None = None,
    page_number: int | None = None,
) -> Chunk:
    body = text.strip()
    c_hash = sha256_text(body)
    point_id = make_point_id(
        doc_id=doc.doc_id,
        chunking_strategy=strategy,
        chunk_index=index,
        content_hash=c_hash,
    )
    display_text = format_display_text(section_path, body, pivot_scope=pivot_scope)
    return Chunk(
        chunk_id=point_id,
        doc_id=doc.doc_id,
        source_file=doc.source_file,
        doc_title=doc.title,
        section_path=section_path,
        pivot_scope=pivot_scope,
        page_number=page_number,
        chunk_index=index,
        chunking_strategy=strategy,
        content_hash=c_hash,
        char_count=len(body),
        text=body,
        display_text=display_text,
        source_repo=doc.source_repo,
        commit_sha=doc.commit_sha,
        source_url=doc.source_url,
        ms_date=doc.ms_date,
        license=doc.license,
    )


def _ensure_sections(doc: NormalizedDoc) -> list[NormalizedSection]:
    if doc.sections:
        return doc.sections
    if doc.text.strip():
        return [NormalizedSection(heading_path=doc.title, text=doc.text.strip())]
    return []


def split_into_sentences(text: str) -> list[str]:
    """Regex-aware sentence splitter avoiding splits on abbreviations/decimals/URLs."""
    text = text.strip()
    if not text:
        return []
    parts: list[str] = []
    for para in re.split(r"\n{2,}", text):
        para = para.strip()
        if not para:
            continue
        if para.startswith("```") or _is_table_block(para):
            parts.append(para)
            continue
        sents = _SENTENCE_SPLIT_RE.split(para)
        for s in sents:
            s = s.strip()
            if s:
                parts.append(s)
    return parts


def _is_table_block(block: str) -> bool:
    lines = [ln for ln in block.splitlines() if ln.strip()]
    return len(lines) >= 2 and all(_TABLE_LINE_RE.match(ln) for ln in lines)


def _split_atomic_blocks(section_text: str) -> list[tuple[str, bool]]:
    """Split section text into (block_text, is_atomic) keeping code fences and tables intact."""
    lines = section_text.splitlines()
    blocks: list[tuple[str, bool]] = []
    buf: list[str] = []
    i = 0

    def _flush_buf() -> None:
        nonlocal buf
        joined = "\n".join(buf).strip()
        if joined:
            blocks.append((joined, False))
        buf = []

    while i < len(lines):
        line = lines[i]

        # Fenced code block
        m_fence = _FENCE_RE.match(line)
        if m_fence:
            _flush_buf()
            fence_char = m_fence.group(1)[0]
            fence_len = len(m_fence.group(1))
            fence_lines = [line]
            i += 1
            while i < len(lines):
                fence_lines.append(lines[i])
                stripped = lines[i].lstrip()
                if stripped.startswith(fence_char * fence_len) and (
                    stripped.strip(fence_char).strip() == ""
                ):
                    i += 1
                    break
                i += 1
            blocks.append(("\n".join(fence_lines).strip(), True))
            continue

        # Markdown table block
        if _TABLE_LINE_RE.match(line):
            _flush_buf()
            table_lines = [line]
            i += 1
            while i < len(lines) and _TABLE_LINE_RE.match(lines[i]):
                table_lines.append(lines[i])
                i += 1
            blocks.append(("\n".join(table_lines).strip(), True))
            continue

        # Blank line separates paragraphs
        if not line.strip():
            _flush_buf()
            i += 1
            continue

        buf.append(line)
        i += 1

    _flush_buf()
    return blocks


def _hard_split(text: str, max_chars: int, overlap: int) -> list[str]:
    """Fallback recursive split by sentence -> line -> hard char window."""
    if len(text) <= max_chars:
        return [text]

    # Try sentence boundaries
    sentences = _SENTENCE_SPLIT_RE.split(text)
    if len(sentences) > 1:
        pieces = _pack_units(sentences, sep=" ", max_chars=max_chars, overlap=overlap)
        if all(len(p) <= max_chars for p in pieces):
            return pieces

    # Try line boundaries
    lines = text.splitlines()
    if len(lines) > 1:
        pieces = _pack_units(lines, sep="\n", max_chars=max_chars, overlap=overlap)
        if all(len(p) <= max_chars for p in pieces):
            return pieces

    # Hard window fallback
    step = max(1, max_chars - overlap)
    out: list[str] = []
    for start in range(0, len(text), step):
        slice_txt = text[start : start + max_chars].strip()
        if slice_txt:
            out.append(slice_txt)
        if start + max_chars >= len(text):
            break
    return out


def _pack_units(units: list[str], sep: str, max_chars: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for unit in units:
        u = unit.strip()
        if not u:
            continue
        candidate = f"{current}{sep}{u}" if current else u
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:].lstrip() if overlap > 0 else ""
                if tail and len(tail) + len(sep) + len(u) <= max_chars:
                    current = f"{tail}{sep}{u}"
                else:
                    current = u
            else:
                chunks.append(u[:max_chars])
                current = u[max(1, max_chars - overlap) :] if len(u) > max_chars else ""
    if current:
        chunks.append(current)
    return chunks


def chunk_fixed(
    doc: NormalizedDoc,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[Chunk]:
    """Fixed character window baseline (1200 chars, 200 overlap)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    sections = _ensure_sections(doc)
    if not sections:
        return []

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    # Chunk within each section if multi-page PDF so page numbers stay accurate;
    # otherwise slide across full normalized doc text while preserving active breadcrumb/pivot.
    is_paginated = any(s.page_number is not None for s in sections)
    if is_paginated:
        idx = 0
        for sec in sections:
            text = sec.text.strip()
            for start in range(0, len(text), step):
                window = text[start : start + chunk_size].strip()
                if window:
                    chunks.append(
                        _make_chunk(
                            doc,
                            "fixed",
                            idx,
                            window,
                            section_path=sec.heading_path or doc.title,
                            pivot_scope=sec.pivot_scope,
                            page_number=sec.page_number,
                        )
                    )
                    idx += 1
                if start + chunk_size >= len(text):
                    break
        return chunks

    # Build concatenated body with span offsets to map each window to its primary section/pivot
    spans: list[tuple[int, int, NormalizedSection]] = []
    parts: list[str] = []
    cursor = 0
    for sec in sections:
        body = sec.text.strip()
        if not body:
            continue
        start = cursor
        end = start + len(body)
        spans.append((start, end, sec))
        parts.append(body)
        cursor = end + 2  # "\n\n"
    full_text = "\n\n".join(parts)

    idx = 0
    for start in range(0, len(full_text), step):
        window = full_text[start : start + chunk_size].strip()
        if not window:
            continue
        # Attribute to section covering the start of the window
        matched = spans[0][2]
        for s_start, s_end, sec in spans:
            if s_start <= start < s_end:
                matched = sec
                break
            if s_start <= start:
                matched = sec
        chunks.append(
            _make_chunk(
                doc,
                "fixed",
                idx,
                window,
                section_path=matched.heading_path or doc.title,
                pivot_scope=matched.pivot_scope,
                page_number=matched.page_number,
            )
        )
        idx += 1
        if start + chunk_size >= len(full_text):
            break
    return chunks


def chunk_recursive_header(
    doc: NormalizedDoc,
    max_chars: int = 1600,
    overlap: int = 150,
) -> list[Chunk]:
    """Split strictly by heading/pivot boundaries, keeping code blocks & tables intact."""
    sections = _ensure_sections(doc)
    if not sections:
        return []

    chunks: list[Chunk] = []
    idx = 0
    for sec in sections:
        blocks = _split_atomic_blocks(sec.text)
        if not blocks:
            continue

        current_text = ""
        current_has_atomic = False

        def _emit(txt: str, target_sec: NormalizedSection = sec) -> None:
            nonlocal idx
            cleaned = txt.strip()
            if cleaned:
                chunks.append(
                    _make_chunk(
                        doc,
                        "recursive_header",
                        idx,
                        cleaned,
                        section_path=target_sec.heading_path or doc.title,
                        pivot_scope=target_sec.pivot_scope,
                        page_number=target_sec.page_number,
                    )
                )
                idx += 1

        for block_text, is_atomic in blocks:
            # Oversized single block: keep intact if <= max_chars, else split recursively
            if len(block_text) > max_chars:
                if current_text:
                    _emit(current_text)
                    current_text = ""
                    current_has_atomic = False
                for piece in _hard_split(block_text, max_chars=max_chars, overlap=overlap):
                    _emit(piece)
                continue

            candidate = f"{current_text}\n\n{block_text}" if current_text else block_text
            if len(candidate) <= max_chars:
                current_text = candidate
                current_has_atomic = current_has_atomic or is_atomic
            else:
                if current_text:
                    _emit(current_text)
                    # Carry light prose overlap only when previous chunk wasn't an atomic block
                    if not current_has_atomic and overlap > 0:
                        tail = current_text[-overlap:].lstrip()
                        if tail and len(tail) + 2 + len(block_text) <= max_chars:
                            current_text = f"{tail}\n\n{block_text}"
                            current_has_atomic = is_atomic
                            continue
                current_text = block_text
                current_has_atomic = is_atomic

        if current_text:
            _emit(current_text)

    return chunks


def _adjacent_cosine_similarities(vectors: Sequence[Sequence[float]]) -> list[float]:
    sims: list[float] = []
    for a, b in zip(vectors[:-1], vectors[1:], strict=True):
        va = np.asarray(a, dtype=np.float64)
        vb = np.asarray(b, dtype=np.float64)
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na == 0.0 or nb == 0.0:
            sims.append(0.0)
        else:
            sims.append(float(np.dot(va, vb) / (na * nb)))
    return sims


def chunk_semantic(
    doc: NormalizedDoc,
    embed_fn: EmbedFn,
    min_chars: int = 300,
    max_chars: int = 2000,
    drop_percentile: float = 15.0,
) -> list[Chunk]:
    """Embed consecutive sentences and break at cosine drops below the 15th percentile."""
    sections = _ensure_sections(doc)
    if not sections:
        return []

    # Collect (sentence_text, section) tuples across the document so embedding happens in 1 batch
    sent_items: list[tuple[str, NormalizedSection]] = []
    for sec in sections:
        for sent in split_into_sentences(sec.text):
            sent_items.append((sent, sec))

    if not sent_items:
        return []

    texts = [s for s, _ in sent_items]
    embeddings = embed_fn(texts)
    if len(embeddings) != len(texts):
        raise ValueError(
            f"embed_fn returned {len(embeddings)} vectors for {len(texts)} sentences"
        )

    sims = _adjacent_cosine_similarities(embeddings)
    threshold = float(np.percentile(sims, drop_percentile)) if sims else 0.0

    chunks: list[Chunk] = []
    idx = 0
    buf: list[str] = [sent_items[0][0]]
    buf_len = len(sent_items[0][0])
    active_sec = sent_items[0][1]

    def _emit_buf() -> None:
        nonlocal idx, buf, buf_len
        body = "\n\n".join(buf).strip()
        if body:
            chunks.append(
                _make_chunk(
                    doc,
                    "semantic",
                    idx,
                    body,
                    section_path=active_sec.heading_path or doc.title,
                    pivot_scope=active_sec.pivot_scope,
                    page_number=active_sec.page_number,
                )
            )
            idx += 1
        buf = []
        buf_len = 0

    for i in range(1, len(sent_items)):
        sent_text, sec = sent_items[i]
        sim = sims[i - 1]
        pivot_changed = sec.pivot_scope != active_sec.pivot_scope
        page_changed = sec.page_number != active_sec.page_number
        exceeds_max = buf_len + 2 + len(sent_text) > max_chars
        semantic_drop = sim < threshold and buf_len >= min_chars

        if exceeds_max or pivot_changed or page_changed or semantic_drop:
            _emit_buf()
            active_sec = sec
            if len(sent_text) > max_chars:
                for piece in _hard_split(sent_text, max_chars=max_chars, overlap=150):
                    chunks.append(
                        _make_chunk(
                            doc,
                            "semantic",
                            idx,
                            piece,
                            section_path=active_sec.heading_path or doc.title,
                            pivot_scope=active_sec.pivot_scope,
                            page_number=active_sec.page_number,
                        )
                    )
                    idx += 1
                continue
            buf = [sent_text]
            buf_len = len(sent_text)
        else:
            buf.append(sent_text)
            buf_len += 2 + len(sent_text)

    if buf:
        _emit_buf()

    return chunks


def chunk_document(
    doc: NormalizedDoc,
    strategy: ChunkingStrategy = "recursive_header",
    embed_fn: EmbedFn | None = None,
) -> list[Chunk]:
    """Dispatch chunking to the requested strategy."""
    if strategy == "fixed":
        return chunk_fixed(doc)
    if strategy == "recursive_header":
        return chunk_recursive_header(doc)
    if strategy == "semantic":
        if embed_fn is None:
            raise ValueError("Semantic chunking requires an embed_fn callback.")
        return chunk_semantic(doc, embed_fn=embed_fn)
    raise ValueError(f"Unknown chunking strategy: {strategy!r}")
