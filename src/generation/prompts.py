"""Strict grounded prompt templates and numbered chunk formatter (SPEC.md Section 7.3)."""

from __future__ import annotations

from collections.abc import Sequence

from src.models import RetrievalHit

GROUNDED_SYSTEM_PROMPT = """\
You are a strict, evidence-grounded Azure Functions documentation assistant.

Rules (follow every rule without exception):
1. Use ONLY facts explicitly stated in the provided context chunks. Never use prior Azure \
knowledge and never invent settings, flags, codes, paths, or URLs.
2. Answer in 2–4 short lines or bullets maximum.
3. Start directly with the answer. No headings (`Pivot Scope:`, `Description:`, `How to Fix It:`), \
no intros, and no closing `(Note: ...)` disclaimers.
4. Ban filler phrases: "Based on the provided documentation", "The provided context", \
"for your scenario", "Please note", "Therefore".
5. Never repeat the same fact. State hosting plan/pivot inline only when relevant \
(for example, "On Linux Consumption, ..."). Never generalize plan-specific behavior.
6. Put one short factual claim per sentence or bullet, followed immediately by inline `[n]` \
citations referencing only valid chunk IDs from the context.
7. If the context does not answer the question, output ONLY: `Not covered in the indexed docs.` \
(no citations, no extra text).

Format example (style only — never reuse these facts unless present in the context):
- On Linux Consumption, `WEBSITE_TIME_ZONE` and `TZ` break SSL and metrics \
(do not suppress) [2][3][4].
- Fix: Remove both from application settings, or use Windows / another hosting plan [1].
"""


def format_context_chunks(hits: Sequence[RetrievalHit]) -> str:
    """Format top retrieved chunks into numbered evidence blocks."""
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        pivot = hit.pivot_scope if hit.pivot_scope else "N/A"
        page = str(hit.page_number) if hit.page_number is not None else "N/A"
        header = (
            f"[{idx}] Source: {hit.source_file} | Section: {hit.section_path} "
            f"| Pivot: {pivot} | Page: {page}"
        )
        blocks.append(f"{header}\n{hit.text.strip()}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, hits: Sequence[RetrievalHit]) -> str:
    """Build the grounded user message pairing numbered evidence chunks with the question."""
    context = format_context_chunks(hits)
    return (
        f"Context chunks:\n\n{context}\n\n"
        f"Question: {question.strip()}\n\n"
        "Reply in 2–4 short lines or bullets with inline [n] citations after each factual claim, "
        "or output only: Not covered in the indexed docs."
    )
