"""Unit tests for DocFX Markdown, TXT, HTML, and PDF loaders (SPEC.md Section 7.1)."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfWriter

from src.ingestion.loaders import (
    build_manifest_index,
    load_document,
    normalize_docfx_markdown,
)


def test_docfx_frontmatter_stripped_and_metadata_extracted() -> None:
    raw = """---
title: "App settings reference"
description: "Reference for Azure Functions settings."
ms.date: 09/15/2026
ms.service: azure-functions
zone_pivot_groups: hosting-plans
---

# App settings reference

Body text about ENABLE_ORYX_BUILD.
"""
    meta, body, sections, includes_stripped = normalize_docfx_markdown(raw, "Fallback")
    assert meta["title"] == "App settings reference"
    assert meta["ms.date"] == "09/15/2026"
    assert meta["zone_pivot_groups"] == "hosting-plans"
    assert "ms.service" not in body
    assert "zone_pivot_groups" not in body
    assert "ENABLE_ORYX_BUILD" in body
    assert includes_stripped == 0
    assert len(sections) == 1


def test_docfx_includes_stripped_and_counted() -> None:
    raw = """---
title: Test Doc
---
# Intro

[!INCLUDE [billing](../../includes/billing-table.md)]

Real content stays here.

[!include [note](../includes/note.md)]
"""
    _, body, _, includes_stripped = normalize_docfx_markdown(raw, "Fallback")
    assert includes_stripped == 2
    assert "[!INCLUDE" not in body
    assert "[!include" not in body
    assert "Real content stays here." in body


def test_docfx_zone_pivots_preserved_with_scope_and_marker() -> None:
    raw = """---
title: Scaling
---
# Overview

Generic text.

:::zone pivot="flex-consumption"
Flex uses per-function scaling.
:::zone-end

:::zone pivot="consumption-plan"
Legacy Consumption plan note.
:::zone-end

After zone text.
"""
    _, body, sections, _ = normalize_docfx_markdown(raw, "Fallback")
    assert ":::zone" not in body
    assert ":::zone-end" not in body
    assert "[Applies to: flex-consumption]" in body
    assert "[Applies to: consumption-plan]" in body

    flex_sections = [s for s in sections if s.pivot_scope == "flex-consumption"]
    cons_sections = [s for s in sections if s.pivot_scope == "consumption-plan"]
    generic_sections = [s for s in sections if s.pivot_scope is None]

    assert len(flex_sections) == 1
    assert "per-function scaling" in flex_sections[0].text
    assert len(cons_sections) == 1
    assert "Legacy Consumption" in cons_sections[0].text
    assert any("After zone text." in s.text for s in generic_sections)


def test_docfx_images_and_code_directives() -> None:
    raw = """---
title: Directives
---
# Examples

:::image type="content" source="./media/arch.png"
    alt-text="Event-driven scale controller diagram":::

:::image type="content" source="./media/ui.png" alt-text="screenshot":::

:::code language="csharp" source="~/samples/BlobTrigger.cs":::

```bash
# Not a heading, and :::zone should stay untouched
az functionapp list
```
"""
    _, body, _, _ = normalize_docfx_markdown(raw, "Fallback")
    assert ":::image" not in body
    assert ":::code" not in body
    assert "[Diagram: Event-driven scale controller diagram]" in body
    assert "[Diagram: screenshot]" not in body
    assert "[Code sample (csharp): BlobTrigger.cs]" in body
    assert "# Not a heading, and :::zone should stay untouched" in body
    assert "az functionapp list" in body


def test_docfx_tabs_alerts_links_and_tables() -> None:
    raw = """---
title: Setup
---
# Setup Guide

See [host.json](functions-host-json.md#functiontimeout) and [Microsoft Learn](https://learn.microsoft.com/en-us/azure/).

# [Portal](#tab/portal)

Portal steps here.

---

# [Azure CLI](#tab/cli)

CLI steps here.

---

> [!IMPORTANT]
> Linux Consumption is retired.
> Migrate to Flex Consumption.

> [!WARNING] Do not mix v3 and v4 models.

| Setting | Default |
| :--- | :--- |
| FUNCTIONS_EXTENSION_VERSION | ~4 |
"""
    _, body, sections, _ = normalize_docfx_markdown(raw, "Fallback")
    assert "#tab/portal" not in body
    assert "#### Tab: Portal" in body
    assert "#### Tab: Azure CLI" in body
    assert "\n---\n" not in body

    assert "[!IMPORTANT]" not in body
    assert "IMPORTANT: Linux Consumption is retired." in body
    assert "Migrate to Flex Consumption." in body
    assert "WARNING: Do not mix v3 and v4 models." in body

    # Relative .md link unwrapped; external URL preserved
    assert "(functions-host-json.md#functiontimeout)" not in body
    assert "See host.json and [Microsoft Learn](https://learn.microsoft.com/en-us/azure/)." in body

    # Table preserved intact
    assert "| Setting | Default |" in body
    assert "| FUNCTIONS_EXTENSION_VERSION | ~4 |" in body
    assert any("Tab: Portal" in s.heading_path for s in sections)


def test_loader_attaches_manifest_provenance(tmp_path: Path) -> None:
    md_file = tmp_path / "azfd0010.md"
    md_file.write_text(
        "---\ntitle: AZFD0010\nms.date: 12/05/2023\n---\n# AZFD0010\nDetails.\n",
        encoding="utf-8",
    )
    rel_md = "errors-diagnostics/diagnostic-events/azfd0010.md"
    learn_url = (
        "https://learn.microsoft.com/en-us/azure/azure-functions/"
        "errors-diagnostics/diagnostic-events/azfd0010"
    )
    manifest = {
        "repo": "MicrosoftDocs/azure-docs",
        "commit_sha": "956e09257edd7e4c36b41555c84acf2f54fdc687",
        "license_docs": "CC-BY-4.0",
        "license_code": "MIT",
        "files": [
            {
                "repo_path": f"articles/azure-functions/{rel_md}",
                "local_path": f"data/raw/azure-functions/{rel_md}",
                "source_learn_url": learn_url,
                "ms_date": "12/05/2023",
            }
        ],
    }
    index = build_manifest_index(manifest)
    entry = index["azfd0010.md"]
    doc = load_document(
        md_file,
        source_file="errors-diagnostics/diagnostic-events/azfd0010.md",
        manifest_entry=entry,
    )
    assert doc.source_repo == "MicrosoftDocs/azure-docs"
    assert doc.commit_sha == "956e09257edd7e4c36b41555c84acf2f54fdc687"
    assert doc.source_url == entry["source_learn_url"]
    assert doc.ms_date == "12/05/2023"
    assert doc.license == "CC-BY-4.0 (docs) / MIT (code samples)"


def test_load_txt_html_and_pdf(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Line one.\r\n\r\n\r\nLine two.   \r\n", encoding="utf-8")
    txt_doc = load_document(txt_file)
    assert txt_doc.mime_type == "text/plain"
    assert txt_doc.text == "Line one.\n\nLine two."

    html_file = tmp_path / "guide.html"
    html_file.write_text(
        """<html><head><title>HTML Guide</title><style>.x{}</style></head>
        <body><nav>Ignore nav</nav><script>alert(1)</script>
        <main><h1>Overview</h1><p>Useful paragraph.</p>
        <pre><code class="language-python">print("hi")</code></pre></main>
        <footer>Ignore footer</footer></body></html>""",
        encoding="utf-8",
    )
    html_doc = load_document(html_file)
    assert html_doc.mime_type == "text/html"
    assert "Ignore nav" not in html_doc.text
    assert "alert(1)" not in html_doc.text
    assert "Ignore footer" not in html_doc.text
    assert "Useful paragraph." in html_doc.text
    assert "```python\nprint(\"hi\")\n```" in html_doc.text

    pdf_file = tmp_path / "sample.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with pdf_file.open("wb") as fh:
        writer.write(fh)
    pdf_doc = load_document(pdf_file)
    assert pdf_doc.mime_type == "application/pdf"
    assert pdf_doc.source_file == "sample.pdf"
