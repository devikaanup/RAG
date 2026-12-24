"""Claim parsing & local CPU NLI citation verifier (cross-encoder/nli-deberta-v3-small)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from src.models import ClaimVerification, NLIProbabilities, RetrievalHit, VerificationStatus

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"

# STRICT label index mapping for cross-encoder/nli-deberta-v3-small
LABEL_CONTRADICTION = 0
LABEL_ENTAILMENT = 1
LABEL_NEUTRAL = 2

_BRACKET_GROUP_RE = re.compile(r"\[(\s*\d+(?:\s*[,;]\s*\d+)*\s*)\]")
_ABBREV_WORDS = (
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "approx.",
    "Dr.",
    "Mr.",
    "Mrs.",
    "Ms.",
    "No.",
    "cf.",
)
_SENT_BOUNDARY_RE = re.compile(
    r"(?<=[.!?])(?:\s*\[(?:\s*\d+(?:\s*[,;]\s*\d+)*\s*)\])*\s+(?=[A-Z0-9\"'`(])"
)
_URL_RE = re.compile(r"https?://\S+")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)]|#{1,6})\s+")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_FENCE_RE = re.compile(r"^\s*```")
_MD_BOLD_RE = re.compile(r"(\*\*|__)(.+?)\1")
_MD_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "of", "to", "in", "on", "at", "by", "for", "with", "as", "and", "or",
        "it", "this", "that", "these", "those", "its", "can", "may", "will",
    }
)
DEFAULT_LONG_PREMISE_CHARS = 400
DEFAULT_MAX_PREMISE_WINDOWS = 3
DEFAULT_WINDOW_CONTRADICTION_THRESHOLD = 0.65


def softmax(logits: Sequence[float]) -> np.ndarray:
    """Numerically stable softmax over a 1D vector of logits."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def extract_citation_ids(text: str, max_valid_id: int) -> tuple[list[int], list[int]]:
    """Extract (valid_ids, invalid_ids) preserving first-seen order without duplicates.

    Handles [1], [1, 2], [1,2], [1][2], [1; 2].
    """
    valid: list[int] = []
    invalid: list[int] = []
    seen_valid: set[int] = set()
    seen_invalid: set[int] = set()

    for match in _BRACKET_GROUP_RE.finditer(text):
        for raw_num in re.split(r"[,;]", match.group(1)):
            raw_num = raw_num.strip()
            if not raw_num.isdigit():
                continue
            cid = int(raw_num)
            if 1 <= cid <= max_valid_id:
                if cid not in seen_valid:
                    seen_valid.add(cid)
                    valid.append(cid)
            else:
                if cid not in seen_invalid:
                    seen_invalid.add(cid)
                    invalid.append(cid)
    return valid, invalid


def strip_citation_markers(text: str) -> str:
    """Remove bracketed numeric citation markers and normalize spacing."""
    cleaned = _BRACKET_GROUP_RE.sub("", text)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def strip_markdown_for_nli(text: str) -> str:
    """Strip inline Markdown formatting (backticks, bold, italics, extra spaces) for NLI only.

    Intentionally preserves leading 'No, ' and all negation words.
    """
    cleaned = text.replace("`", "")
    cleaned = _MD_BOLD_RE.sub(r"\2", cleaned)
    cleaned = _MD_ITALIC_STAR_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def _content_tokens(text: str) -> set[str]:
    norm = strip_markdown_for_nli(text).lower()
    return {t for t in _WORD_TOKEN_RE.findall(norm) if len(t) > 1 and t not in _STOPWORDS}


def _token_overlap_score(window_text: str, claim_tokens: set[str]) -> float:
    if not claim_tokens:
        return 0.0
    win_tokens = _content_tokens(window_text)
    if not win_tokens:
        return 0.0
    return len(win_tokens & claim_tokens) / len(claim_tokens)


def _hit_header(hit: RetrievalHit) -> str:
    sec = hit.section_path.strip() if hit.section_path else ""
    if not sec:
        return ""
    if hit.pivot_scope and hit.pivot_scope.strip():
        return f"[{sec} | pivot: {hit.pivot_scope.strip()}]"
    return f"[{sec}]"


def _split_body_into_windows(body: str) -> list[str]:
    """Split a long or multi-bullet chunk body into clean sentence/bullet windows."""
    raw_lines = [ln.rstrip() for ln in body.replace("\r\n", "\n").splitlines()]
    bullet_lines = sum(1 for ln in raw_lines if _BULLET_LINE_RE.match(ln))
    windows: list[str] = []

    if bullet_lines >= 2:
        current: list[str] = []
        for ln in raw_lines:
            s = ln.strip()
            if not s:
                if current:
                    windows.append(" ".join(current))
                    current = []
                continue
            if _BULLET_LINE_RE.match(ln):
                if current:
                    windows.append(" ".join(current))
                current = [s]
            else:
                if current:
                    current.append(s)
                else:
                    # Non-bullet prose line before/between bullets -> split sentences
                    sub = split_claims(s)
                    windows.extend(sub if sub else [s])
        if current:
            windows.append(" ".join(current))
        return [w.strip() for w in windows if w.strip()]

    # Non-bullet prose: group into 1-2 sentence windows (each <= ~450 chars)
    sents = split_claims(body)
    if not sents:
        return [body.strip()] if body.strip() else []
    i = 0
    while i < len(sents):
        win = sents[i]
        if i + 1 < len(sents) and len(win) + 1 + len(sents[i + 1]) <= 450:
            win = f"{win} {sents[i + 1]}"
            i += 2
        else:
            i += 1
        windows.append(win.strip())
    return windows


def select_premise_windows(
    hit: RetrievalHit,
    hypothesis: str,
    *,
    max_windows: int = DEFAULT_MAX_PREMISE_WINDOWS,
    long_threshold: int = DEFAULT_LONG_PREMISE_CHARS,
) -> list[tuple[str, float]]:
    """Return top-K (window_with_header, token_overlap) pairs for a cited chunk.

    Short single-block chunks stay intact. Chunks longer than `long_threshold` chars
    or containing multiple bullets/lines are split into sentence/bullet windows with
    the chunk's section/pivot header prepended so plan scope remains attached.
    """
    body = (hit.text or "").strip()
    header = _hit_header(hit)
    claim_tokens = _content_tokens(hypothesis)

    bullet_count = sum(1 for ln in body.splitlines() if _BULLET_LINE_RE.match(ln))
    non_empty_lines = sum(1 for ln in body.splitlines() if ln.strip())
    is_long_or_bullety = len(body) > long_threshold or bullet_count >= 2 or non_empty_lines >= 4

    if not is_long_or_bullety:
        full_premise = hit.display_text or (f"{header}\n{body}" if header else body)
        return [(full_premise, _token_overlap_score(full_premise, claim_tokens))]

    raw_windows = _split_body_into_windows(body)
    if not raw_windows:
        full_premise = hit.display_text or (f"{header}\n{body}" if header else body)
        return [(full_premise, _token_overlap_score(full_premise, claim_tokens))]

    scored: list[tuple[float, int, str]] = []
    for idx, win in enumerate(raw_windows):
        overlap = _token_overlap_score(win, claim_tokens)
        full_win = f"{header}\n{win}" if (header and not win.startswith("[")) else win
        scored.append((overlap, idx, full_win))

    if len(scored) <= max_windows:
        return [(win, ov) for ov, _, win in scored]

    # Select top max_windows by normalized token overlap; tie-break by original order
    scored.sort(key=lambda item: (-item[0], item[1]))
    top = scored[:max_windows]
    best_ov = top[0][0]
    # Drop weakly-matching sibling bullets (e.g. Triggers/Regions vs Deployments) when
    # a clearly stronger matching window exists, while keeping equally-topical contradictions.
    if best_ov > 0.0:
        min_rel_ov = best_ov * 0.75
        filtered = [item for item in top if item[0] >= min_rel_ov]
        if filtered:
            top = filtered
    return [(win, ov) for ov, _, win in top]


def split_claims(answer_text: str) -> list[str]:
    """Regex-aware sentence/claim splitter preserving URLs, abbreviations, versions, and codes."""
    if not answer_text or not answer_text.strip():
        return []

    # Drop fenced code blocks when splitting factual prose claims
    lines: list[str] = []
    in_fence = False
    for raw_line in answer_text.replace("\r\n", "\n").splitlines():
        if _FENCE_RE.match(raw_line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        stripped = _LIST_PREFIX_RE.sub("", raw_line).strip()
        if stripped:
            lines.append(stripped)

    claims: list[str] = []
    for line in lines:
        # Mask URLs and common abbreviations so periods inside them never split a sentence
        placeholders: dict[str, str] = {}

        def _mask_url(m: re.Match[str], _ph: dict[str, str] = placeholders) -> str:
            key = f"__URL_{len(_ph)}__"
            _ph[key] = m.group(0)
            return key

        masked = _URL_RE.sub(_mask_url, line)
        for abbr in _ABBREV_WORDS:
            safe = abbr.replace(".", "\x00")
            masked = re.sub(re.escape(abbr), safe, masked, flags=re.IGNORECASE)

        # Protect dotted version/filename tokens like 4.x, 1.0.1, host.json
        masked = re.sub(r"(?<=[A-Za-z0-9])\.(?=[A-Za-z0-9])", "\x00", masked)

        # Split at true sentence boundaries (allowing citations immediately after period)
        pieces: list[str] = []
        cursor = 0
        for match in _SENT_BOUNDARY_RE.finditer(masked):
            # Keep trailing citations attached to the claim before the whitespace split
            split_at = match.end()
            seg = masked[cursor:split_at].strip()
            if seg:
                pieces.append(seg)
            cursor = split_at
        tail = masked[cursor:].strip()
        if tail:
            pieces.append(tail)

        for piece in pieces:
            restored = piece.replace("\x00", ".")
            for key, url in placeholders.items():
                restored = restored.replace(key, url)
            restored = restored.strip()
            # Ignore punctuation-only fragments or lone markers
            if restored and len(strip_citation_markers(restored)) >= 4:
                claims.append(restored)

    return claims


def classify_nli_probs(
    probs: Sequence[float] | np.ndarray,
    *,
    entailment_threshold: float = 0.50,
) -> tuple[VerificationStatus, NLIProbabilities]:
    """Map softmax probabilities [contradiction, entailment, neutral] to status."""
    p_contra = float(probs[LABEL_CONTRADICTION])
    p_entail = float(probs[LABEL_ENTAILMENT])
    p_neutral = float(probs[LABEL_NEUTRAL])
    nli_probs = NLIProbabilities(
        contradiction=max(0.0, min(1.0, p_contra)),
        entailment=max(0.0, min(1.0, p_entail)),
        neutral=max(0.0, min(1.0, p_neutral)),
    )
    argmax_idx = int(np.argmax([p_contra, p_entail, p_neutral]))
    if argmax_idx == LABEL_CONTRADICTION:
        return "contradicted", nli_probs
    if argmax_idx == LABEL_ENTAILMENT or p_entail >= entailment_threshold:
        return "verified", nli_probs
    return "unsupported", nli_probs


def aggregate_window_results(
    window_results: Sequence[tuple[VerificationStatus, NLIProbabilities, float]],
    *,
    contradiction_threshold: float = DEFAULT_WINDOW_CONTRADICTION_THRESHOLD,
) -> tuple[VerificationStatus, NLIProbabilities]:
    """Aggregate NLI results across windows within a single cited chunk.

    If a window entails the claim, another window only overrides to `contradicted`
    when it clears `p_contradiction >= contradiction_threshold` (0.65) AND has
    meaningful claim token overlap (>= 0.25) so unrelated negative bullets cannot
    falsely contradict a supported claim.
    """
    if len(window_results) == 1:
        status, probs, _ = window_results[0]
        return status, probs

    entailing = [(p, ov) for st, p, ov in window_results if st == "verified"]
    strong_contra = [
        (p, ov)
        for st, p, ov in window_results
        if st == "contradicted" and p.contradiction >= contradiction_threshold
    ]

    if entailing:
        best_entail_ov = max(ov for _, ov in entailing)
        overlapping_contra = [
            (p, ov)
            for p, ov in strong_contra
            if ov >= max(0.25, best_entail_ov * 0.5)
        ]
        if overlapping_contra:
            worst = max((p for p, _ in overlapping_contra), key=lambda p: p.contradiction)
            return "contradicted", worst
        return "verified", max((p for p, _ in entailing), key=lambda p: p.entailment)

    if strong_contra:
        return "contradicted", max((p for p, _ in strong_contra), key=lambda p: p.contradiction)

    return "unsupported", max((p for _, p, _ in window_results), key=lambda p: p.neutral)


def aggregate_claim_status(
    per_citation: dict[int, VerificationStatus],
    invalid_ids: Sequence[int],
) -> VerificationStatus:
    """Aggregate statuses across multiple cited chunks for a single claim.

    - Any valid chunk contradicts -> contradicted
    - Any valid chunk entails (and none contradict) -> verified
    - No valid citations, but invalid citation IDs present -> invalid_id
    - Otherwise (all neutral or uncited) -> unsupported
    """
    if not per_citation:
        return "invalid_id" if invalid_ids else "unsupported"
    statuses = set(per_citation.values())
    if "contradicted" in statuses:
        return "contradicted"
    if "verified" in statuses:
        return "verified"
    return "unsupported"


class NLIVerifier:
    """Local CPU NLI citation verifier using cross-encoder/nli-deberta-v3-small."""

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        *,
        entailment_threshold: float = 0.50,
        window_contradiction_threshold: float = DEFAULT_WINDOW_CONTRADICTION_THRESHOLD,
        max_windows: int = DEFAULT_MAX_PREMISE_WINDOWS,
        long_premise_chars: int = DEFAULT_LONG_PREMISE_CHARS,
        model: Any | None = None,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.entailment_threshold = entailment_threshold
        self.window_contradiction_threshold = window_contradiction_threshold
        self.max_windows = max_windows
        self.long_premise_chars = long_premise_chars
        self.device = device
        self._model = model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def verify(
        self,
        answer_text: str,
        hits: Sequence[RetrievalHit],
    ) -> list[ClaimVerification]:
        """Parse generated claims and verify every bracketed citation locally via NLI."""
        raw_claims = split_claims(answer_text)
        if not raw_claims:
            return []

        max_valid_id = len(hits)
        parsed: list[tuple[str, str, list[int], list[int]]] = []
        nli_pairs: list[tuple[str, str]] = []
        pair_meta: list[tuple[int, int, float]] = []  # (claim_idx, citation_id, overlap)

        for claim_idx, raw_claim in enumerate(raw_claims):
            valid_ids, invalid_ids = extract_citation_ids(raw_claim, max_valid_id)
            clean_claim = strip_citation_markers(raw_claim)
            # Strip markdown only on the NLI hypothesis copy; keep clean_claim for display
            nli_hypothesis = strip_markdown_for_nli(clean_claim)
            parsed.append((raw_claim, clean_claim, valid_ids, invalid_ids))
            for cid in valid_ids:
                windows = select_premise_windows(
                    hits[cid - 1],
                    nli_hypothesis,
                    max_windows=self.max_windows,
                    long_threshold=self.long_premise_chars,
                )
                for premise, overlap in windows:
                    # CrossEncoder NLI expects (premise, hypothesis); strip markdown formatting only
                    nli_pairs.append((strip_markdown_for_nli(premise), nli_hypothesis))
                    pair_meta.append((claim_idx, cid, overlap))

        per_claim_window_results: list[
            dict[int, list[tuple[VerificationStatus, NLIProbabilities, float]]]
        ] = [{} for _ in parsed]

        if nli_pairs:
            model = self.load()
            raw_logits = np.asarray(model.predict(nli_pairs), dtype=np.float64)
            if raw_logits.ndim == 1:
                raw_logits = raw_logits.reshape(1, -1)
            if raw_logits.shape[1] != 3:
                raise ValueError(
                    f"Expected 3 NLI logits [contradiction, entailment, neutral], "
                    f"got shape {raw_logits.shape}"
                )
            for (claim_idx, cid, overlap), logits in zip(pair_meta, raw_logits, strict=True):
                probs = softmax(logits)
                status, nli_probs = classify_nli_probs(
                    probs,
                    entailment_threshold=self.entailment_threshold,
                )
                per_claim_window_results[claim_idx].setdefault(cid, []).append(
                    (status, nli_probs, overlap)
                )

        per_claim_citations: list[dict[int, VerificationStatus]] = [{} for _ in parsed]
        per_claim_probs: list[list[NLIProbabilities]] = [[] for _ in parsed]
        for claim_idx, by_cid in enumerate(per_claim_window_results):
            for cid, win_results in by_cid.items():
                agg_status, agg_probs = aggregate_window_results(
                    win_results,
                    contradiction_threshold=self.window_contradiction_threshold,
                )
                per_claim_citations[claim_idx][cid] = agg_status
                per_claim_probs[claim_idx].append(agg_probs)

        results: list[ClaimVerification] = []
        for idx, (_, clean_claim, valid_ids, invalid_ids) in enumerate(parsed):
            per_cit = per_claim_citations[idx]
            final_status = aggregate_claim_status(per_cit, invalid_ids)
            chosen_probs: NLIProbabilities | None = None
            prob_list = per_claim_probs[idx]
            if prob_list:
                if final_status == "contradicted":
                    chosen_probs = max(prob_list, key=lambda p: p.contradiction)
                elif final_status == "verified":
                    chosen_probs = max(prob_list, key=lambda p: p.entailment)
                else:
                    chosen_probs = max(prob_list, key=lambda p: p.neutral)

            results.append(
                ClaimVerification(
                    claim_text=clean_claim,
                    cited_ids=valid_ids,
                    invalid_ids=invalid_ids,
                    status=final_status,
                    nli_probs=chosen_probs,
                    per_citation_status=per_cit,
                )
            )
        return results
