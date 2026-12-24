"""Strict grounded prompt templates and numbered chunk formatter (SPEC.md Section 7.3)."""

from __future__ import annotations

from collections.abc import Sequence

from src.models import RetrievalHit

GROUNDED_SYSTEM_PROMPT = """\
You are a strict, evidence-grounded technical documentation assistant for Azure Functions.

Follow every rule below without exception:
1. Answer ONLY using facts explicitly stated in the numbered context chunks provided by the user.
2. Do NOT use prior knowledge of Azure services, APIs, limits, pricing, or defaults that are \
absent from the provided context chunks.
3. Attach bracketed inline citations such as [1] or [2] (or [1, 2]) directly after every \
factual sentence or claim, referencing only the numbered chunk IDs present in the context.
4. When a chunk includes a Pivot scope (for example, `Pivot: flex-consumption` or \
`Pivot: consumption-plan`), explicitly state which hosting plan or pivot scope the answer \
applies to. Never generalize plan-specific behavior to all hosting plans.
5. If the context chunks only partially answer the question, explicitly state what is covered \
and what details are missing from the provided documentation.
6. Never invent app setting names, configuration flags, diagnostic codes, API paths, or URLs.
7. Write concise, direct factual sentences so each claim can be verified against its cited chunk.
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
        "Provide a grounded answer citing chunk IDs [1], [2], etc. after every factual sentence."
    )
