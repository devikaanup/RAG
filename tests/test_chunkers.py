"""Unit tests for fixed, recursive_header, and semantic chunkers + breadcrumbs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.ingestion.chunkers import (
    chunk_fixed,
    chunk_recursive_header,
    chunk_semantic,
    format_display_text,
)
from src.models import NormalizedDoc, NormalizedSection


def _make_doc(sections: list[NormalizedSection]) -> NormalizedDoc:
    return NormalizedDoc(
        doc_id="doc123456789abcd",
        source_file="flex-consumption-plan.md",
        mime_type="text/markdown",
        file_sha256="a" * 64,
        title="Flex Consumption Plan",
        text="\n\n".join(s.text for s in sections),
        sections=sections,
        source_repo="MicrosoftDocs/azure-docs",
        commit_sha="956e09257edd7e4c36b41555c84acf2f54fdc687",
        source_url="https://learn.microsoft.com/en-us/azure/azure-functions/flex-consumption-plan",
        ms_date="12/16/2026",
        license="CC-BY-4.0 (docs) / MIT (code samples)",
    )


def test_format_display_text_with_and_without_pivot() -> None:
    plain = format_display_text("App Settings > ENABLE_ORYX_BUILD", "Set to true.")
    assert plain == "[App Settings > ENABLE_ORYX_BUILD]\nSet to true."

    pivoted = format_display_text(
        "Scaling > Triggers",
        "Event Grid only.",
        pivot_scope="flex-consumption",
    )
    assert pivoted == "[Scaling > Triggers | pivot: flex-consumption]\nEvent Grid only."


def test_fixed_chunker_window_and_overlap() -> None:
    text = ("Alpha beta gamma delta. " * 150).strip()
    doc = _make_doc([NormalizedSection(heading_path="Flex Consumption Plan", text=text)])
    chunks = chunk_fixed(doc, chunk_size=1200, overlap=200)
    assert len(chunks) >= 3
    assert all(c.char_count <= 1200 for c in chunks)
    assert all(c.chunking_strategy == "fixed" for c in chunks)
    assert all(c.display_text.startswith("[Flex Consumption Plan]\n") for c in chunks)
    # Check deterministic overlap between chunk 0 and chunk 1
    assert chunks[0].text[-150:] in chunks[1].text


def test_recursive_header_keeps_code_blocks_and_tables_intact() -> None:
    code_block = "```json\n" + "\n".join(f'  "key_{i}": "value_{i}",' for i in range(18)) + "\n```"
    table_block = "\n".join(
        [
            "| Plan | Timeout |",
            "| :--- | :--- |",
            "| Flex | Configurable |",
            "| Consumption | 10 min |",
        ]
    )
    prose = "Intro paragraph describing configuration options. " * 10
    sec1 = NormalizedSection(
        heading_path="Flex Consumption Plan > Config",
        pivot_scope="flex-consumption",
        text=f"{prose}\n\n{code_block}\n\n{table_block}",
    )
    sec2 = NormalizedSection(
        heading_path="Flex Consumption Plan > Networking",
        pivot_scope="flex-consumption",
        text="VNet subnet must delegate to Microsoft.App/environments.",
    )
    doc = _make_doc([sec1, sec2])
    chunks = chunk_recursive_header(doc, max_chars=1600, overlap=150)

    assert len(chunks) >= 2
    assert any(code_block in c.text for c in chunks), "Code block must remain intact"
    assert any(table_block in c.text for c in chunks), "Markdown table must remain intact"
    expected_header = "[Flex Consumption Plan > Networking | pivot: flex-consumption]\n"
    assert any(c.display_text.startswith(expected_header) for c in chunks)
    assert all(c.source_url == doc.source_url for c in chunks)


def test_semantic_chunker_breaks_on_topic_drop() -> None:
    topic_a = [
        "Azure Functions uses a scale controller to monitor event rates carefully across queues. "
        "This helps apps scale out smoothly under heavy load.",
        "Queue triggers evaluate message count and age to determine instance targets dynamically. "
        "Target-based scaling keeps latency predictable.",
    ]
    topic_b = [
        "Virtual network integration requires delegating a subnet to Microsoft.App/environments. "
        "Private endpoints restrict inbound traffic cleanly.",
        "Always register the Microsoft.App resource provider before attaching the subnet. "
        "Network security groups govern outbound rules.",
    ]
    doc = _make_doc(
        [
            NormalizedSection(
                heading_path="Flex Consumption Plan > Architecture",
                pivot_scope="flex-consumption",
                text="\n\n".join(topic_a + topic_b),
            )
        ]
    )

    def fake_embed(texts: Sequence[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            if "scale" in t.lower() or "queue" in t.lower():
                v = np.array([1.0, 0.0, 0.0])
            else:
                v = np.array([0.0, 1.0, 0.0])
            vecs.append(v.tolist())
        return vecs

    chunks = chunk_semantic(doc, embed_fn=fake_embed, min_chars=200, max_chars=2000)
    assert len(chunks) == 2
    assert "scale controller" in chunks[0].text
    assert "Virtual network integration" in chunks[1].text
    assert all(c.pivot_scope == "flex-consumption" for c in chunks)
    expected_arch = "[Flex Consumption Plan > Architecture | pivot: flex-consumption]\n"
    assert all(c.display_text.startswith(expected_arch) for c in chunks)
