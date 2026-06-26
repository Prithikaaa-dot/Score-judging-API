"""
tamil_normalizer.py
-------------------
Normalizes Tamil script text before similarity comparison and LLM evaluation.

Tamil has several character pairs/triplets that are phonetically equivalent
or frequently interchanged in casual/regional speech. When comparing a
participant's transcript to an expected reference, we must treat these
as equivalent — otherwise a speaker who says "வாழை" vs "வாளை" gets
penalised for a phonetic variation, not a content error.

Equivalence groups applied:
  ல / ள / ழ  — all three map to the canonical form 'ல'
  ந / ன       — both map to 'ந'
  ர / ற       — both map to 'ர'

Usage
-----
    from app.services.tamil_normalizer import normalize_tamil, are_equivalent

    norm = normalize_tamil("வேகமாக ஓடினாள்")
    # "வேகமாக ஓடினால்"  (ள → ல)

    score = similarity_score("அவள் பேசினாள்", "அவல் பேசினால்")
    # 1.0  — treated as identical after normalization
"""
from __future__ import annotations

import re
import unicodedata


# ---------------------------------------------------------------------------
# Equivalence mapping
# Each tuple: (characters to collapse, canonical replacement)
# ---------------------------------------------------------------------------

_EQUIVALENCE_GROUPS: list[tuple[str, str]] = [
    # ல (la) / ள (lla) / ழ (zha) — all normalised to ல
    ("ளழ", "ல"),
    # ந (na) / ன (na2) — both normalised to ந
    ("ன", "ந"),
    # ர (ra) / ற (rra) — both normalised to ர
    ("ற", "ர"),
]

# Pre-compile a single translation table for speed
_TRANS_TABLE = str.maketrans(
    "".join(src for src, _ in _EQUIVALENCE_GROUPS),
    "".join(tgt * len(src) for src, tgt in _EQUIVALENCE_GROUPS),
)


def normalize_tamil(text: str) -> str:
    """
    Apply Tamil phonetic normalization to *text*.

    Steps:
    1. Unicode NFC normalization (composing form — standard for Tamil).
    2. Collapse equivalent consonant pairs/triplets.
    3. Collapse multiple whitespace to a single space.

    Parameters
    ----------
    text : str
        Raw Tamil (or mixed-language) text.

    Returns
    -------
    str
        Normalized text with equivalent Tamil characters collapsed.
    """
    if not text:
        return text

    # Step 1: NFC
    text = unicodedata.normalize("NFC", text)

    # Step 2: collapse equivalents
    text = text.translate(_TRANS_TABLE)

    # Step 3: clean whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def similarity_score(transcript: str, expected: str) -> float:
    """
    Compute a normalized character-level similarity score between two strings
    after Tamil normalization.

    Uses the Ratcliff/Obershelp algorithm (Python's difflib) — robust for
    short texts without requiring heavy NLP libraries.

    Returns
    -------
    float
        0.0 (completely different) to 1.0 (identical after normalization).
    """
    import difflib

    a = normalize_tamil(transcript.lower().strip())
    b = normalize_tamil(expected.lower().strip())

    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    return difflib.SequenceMatcher(None, a, b).ratio()


def build_similarity_note(transcript: str, expected: str | None) -> str:
    """
    Build a human-readable note for the LLM prompt describing how closely
    the transcript matches the expected text.

    Returns an empty string when expected is None or empty (no comparison
    requested).
    """
    if not expected or not expected.strip():
        return ""

    score = similarity_score(transcript, expected)
    pct = round(score * 100, 1)

    norm_transcript = normalize_tamil(transcript)
    norm_expected   = normalize_tamil(expected)

    return (
        f"\n\n## Expected Text Comparison\n"
        f"**Expected text provided:** {norm_expected}\n\n"
        f"**Participant transcript (normalized):** {norm_transcript}\n\n"
        f"**Character-level similarity (after Tamil normalization):** {pct}%\n\n"
        f"Note: The following Tamil character variations are treated as equivalent "
        f"when computing similarity — ல/ள/ழ, ந/ன, ர/ற. "
        f"Do NOT penalise the participant for these variations when scoring."
    )
