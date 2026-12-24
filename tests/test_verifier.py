"""Unit tests for claim parsing, citation extraction, NLI label order, and aggregation."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from src.generation.verifier import (
    LABEL_CONTRADICTION,
    LABEL_ENTAILMENT,
    LABEL_NEUTRAL,
    NLIVerifier,
    aggregate_claim_status,
    aggregate_window_results,
    extract_citation_ids,
    select_premise_windows,
    split_claims,
    strip_markdown_for_nli,
)
from src.models import NLIProbabilities, RetrievalHit


def _hit(idx: int, text: str) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=f"c{idx}",
        doc_id="doc1",
        source_file="doc.md",
        doc_title="Doc",
        section_path="Doc > Sec",
        chunk_index=idx,
        chunking_strategy="recursive_header",
        text=text,
        display_text=f"[Doc > Sec]\n{text}",
        rerank_prob=0.9,
    )


def test_split_claims_preserves_urls_abbreviations_versions_and_codes() -> None:
    answer = (
        "Diagnostic AZFD0010 fires on Linux Consumption e.g. when TZ is set [1]. "
        "See https://learn.microsoft.com/en-us/azure/azure-functions/ for host.json v4.x info [2]. "
        "Timeout is 0.95 seconds or 5 min [1, 2]."
    )
    claims = split_claims(answer)
    assert len(claims) == 3
    assert "AZFD0010" in claims[0] and "e.g." in claims[0]
    assert "https://learn.microsoft.com/en-us/azure/azure-functions/" in claims[1]
    assert "host.json" in claims[1] and "v4.x" in claims[1]
    assert "0.95" in claims[2]


def test_extract_citation_ids_formats_and_invalid_ids() -> None:
    v1, inv1 = extract_citation_ids("Claim [1, 2][3] and bad [9] plus [1].", max_valid_id=3)
    assert v1 == [1, 2, 3]
    assert inv1 == [9]

    v2, inv2 = extract_citation_ids("Zero is invalid [0].", max_valid_id=2)
    assert v2 == []
    assert inv2 == [0]


def test_nli_label_order_and_multi_citation_aggregation() -> None:
    # Verify label constants strictly match [contradiction, entailment, neutral]
    assert (LABEL_CONTRADICTION, LABEL_ENTAILMENT, LABEL_NEUTRAL) == (0, 1, 2)

    assert aggregate_claim_status({1: "verified", 2: "unsupported"}, []) == "verified"
    assert aggregate_claim_status({1: "verified", 2: "contradicted"}, []) == "contradicted"
    assert aggregate_claim_status({1: "unsupported", 2: "unsupported"}, []) == "unsupported"
    assert aggregate_claim_status({}, [9]) == "invalid_id"
    assert aggregate_claim_status({}, []) == "unsupported"

    # End-to-end NLIVerifier with mocked logits
    mock_model = MagicMock()
    # Pairs:
    # 0: claim 0 vs [1] -> neutral (idx 2 highest)
    # 1: claim 0 vs [2] -> entailment (idx 1 highest)  => claim 0 aggregated = verified
    # 2: claim 1 vs [1] -> contradiction (idx 0 highest) => claim 1 aggregated = contradicted
    # claim 2 has [9] only => invalid_id
    # claim 3 has no citation => unsupported
    mock_model.predict.return_value = np.array(
        [
            [-2.0, -1.0, 4.0],
            [-3.0, 5.0, -1.0],
            [4.5, -2.0, -1.0],
        ]
    )
    verifier = NLIVerifier(model=mock_model)
    answer = (
        "Claim zero is entailed by chunk two [1, 2]. "
        "Claim one contradicts chunk one [1]. "
        "Claim two cites a missing chunk [9]. "
        "Claim three has no citation at all."
    )
    results = verifier.verify(answer, [_hit(1, "Chunk one."), _hit(2, "Chunk two.")])
    assert len(results) == 4
    assert results[0].status == "verified"
    assert results[0].per_citation_status == {1: "unsupported", 2: "verified"}
    assert results[1].status == "contradicted"
    assert results[2].status == "invalid_id"
    assert results[2].invalid_ids == [9]
    assert results[3].status == "unsupported"


def test_strip_markdown_for_nli_preserves_negation_and_display_claim() -> None:
    raw = "No, **Flex Consumption** (`flex-consumption-plan`) does not support slots [1]."
    assert (
        strip_markdown_for_nli(raw)
        == "No, Flex Consumption (flex-consumption-plan) does not support slots [1]."
    )

    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([[-3.0, 5.0, -1.0]])
    verifier = NLIVerifier(model=mock_model)
    hit = _hit(1, "Flex Consumption doesn't support deployment slots.")
    results = verifier.verify(raw, [hit])

    # Original display claim retains markdown; NLI hypothesis strips markdown only (keeps "No, ")
    assert "`flex-consumption-plan`" in results[0].claim_text
    assert "**Flex Consumption**" in results[0].claim_text
    sent_hyp = mock_model.predict.call_args[0][0][0][1]
    assert "`" not in sent_hyp
    assert "**" not in sent_hyp
    assert sent_hyp.startswith("No, Flex Consumption")
    assert results[0].status == "verified"


def test_long_multibullet_chunk_ignores_unrelated_negative_bullet() -> None:
    multi_bullet_body = (
        "+ **Triggers**: During the container preview, Azure Service Bus and Durable Functions "
        "aren't supported.\n"
        "+ **Regions**: While Flex Consumption is available in many Azure regions, it doesn't "
        "currently support all regions.\n"
        "+ **Pricing**: Consumption billing details are published separately on the pricing page.\n"
        "+ **Deployments**: Deployment slots aren't currently supported on Flex Consumption."
    )
    hit = RetrievalHit(
        chunk_id="c-multi",
        doc_id="d1",
        source_file="flex-consumption-plan.md",
        doc_title="Flex Consumption Plan",
        section_path="Flex Consumption Plan > Considerations",
        pivot_scope="flex-consumption-plan",
        chunk_index=0,
        chunking_strategy="recursive_header",
        text=multi_bullet_body,
        display_text=f"[Flex Consumption Plan > Considerations]\n{multi_bullet_body}",
        rerank_prob=0.9,
    )
    claim = "No, deployment slots are not supported on the Flex Consumption plan [1]."
    windows = select_premise_windows(hit, strip_markdown_for_nli(claim), max_windows=3)
    assert 1 <= len(windows) <= 3
    # Header with pivot scope stays attached to every window
    assert all("pivot: flex-consumption-plan" in w for w, _ in windows)
    # Top overlapping window MUST be the Deployments bullet; unrelated negative bullets excluded
    assert "Deployment slots" in windows[0][0]
    assert not any("Service Bus" in w for w, _ in windows)

    # Even if an unrelated negative bullet somehow scored contradiction, aggregation
    # protects the entailing high-overlap Deployments window
    win_results = [
        ("verified", NLIProbabilities(contradiction=0.01, entailment=0.95, neutral=0.04), 0.75),
        ("contradicted", NLIProbabilities(contradiction=0.80, entailment=0.05, neutral=0.15), 0.10),
    ]
    status, _ = aggregate_window_results(win_results, contradiction_threshold=0.65)
    assert status == "verified"


def test_genuine_contradicting_sentence_in_same_chunk_still_flags_contradicted() -> None:
    body = (
        "+ **Deployments**: Deployment slots are supported on Flex Consumption plans.\n"
        "+ **Regions**: Flex Consumption is available in many Azure regions worldwide.\n"
        "+ **Monitoring**: Application Insights integration is available for telemetry.\n"
        "+ **Deployments**: Deployment slots aren't supported on Flex Consumption plans."
    )
    hit = RetrievalHit(
        chunk_id="c-contra",
        doc_id="d1",
        source_file="flex-consumption-plan.md",
        doc_title="Flex Consumption Plan",
        section_path="Flex Consumption Plan > Considerations",
        chunk_index=0,
        chunking_strategy="recursive_header",
        text=body,
        display_text=f"[Flex Consumption Plan > Considerations]\n{body}",
        rerank_prob=0.9,
    )
    mock_model = MagicMock()
    # Both Deployments bullets have equal high overlap and are both sent to NLI:
    # window 0 strongly contradicts (~0.99 >= 0.65), window 1 entails -> chunk is contradicted
    mock_model.predict.return_value = np.array(
        [
            [4.0, -1.5, -1.5],  # strongly contradicts (~0.99)
            [-3.0, 5.0, -1.0],  # entails
        ]
    )
    verifier = NLIVerifier(model=mock_model)
    claim = "Deployment slots are not supported on Flex Consumption [1]."
    results = verifier.verify(claim, [hit])
    assert len(mock_model.predict.call_args[0][0]) == 2
    assert results[0].status == "contradicted"
