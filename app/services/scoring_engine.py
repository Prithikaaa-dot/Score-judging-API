"""
scoring_engine.py
-----------------
Stage 5 – Final Scoring Engine.
Stage 6 – Explainability Layer.

Stage 5: Combines quality_score and content_score using weights from
evaluation_config:

    final_score = (quality_score × quality_weight/100)
                + (content_score × content_weight/100)

Stage 6: Generates human-readable strengths and improvements lists from
the per-criterion scores and reasoning, making scores explainable and
contestable by participants.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stage 5 – Final score
# ---------------------------------------------------------------------------

def compute_final_score(
    quality_score: float,
    content_score: float,
    quality_weight: float,
    content_weight: float,
) -> float:
    """
    Compute the weighted final score.

    Parameters
    ----------
    quality_score   : float – Stage 2 overall_quality (0–100).
    content_score   : float – Stage 4 content_score (0–100).
    quality_weight  : float – From evaluation_config (e.g. 30).
    content_weight  : float – From evaluation_config (e.g. 70).

    Returns
    -------
    float – Final score in [0, 100].
    """
    total_weight = quality_weight + content_weight
    if total_weight <= 0:
        logger.warning("quality_weight + content_weight = 0. Returning 0.")
        return 0.0

    if abs(total_weight - 100.0) > 0.01:
        logger.warning(
            "Weights don't sum to 100 (got %.1f). Normalising automatically.",
            total_weight,
        )

    # Normalise so they always sum to 100
    qw = quality_weight / total_weight
    cw = content_weight / total_weight

    final = (quality_score * qw) + (content_score * cw)
    return round(final, 2)


# ---------------------------------------------------------------------------
# Stage 6 – Explainability
# ---------------------------------------------------------------------------

# Score band definitions used for generating human-readable commentary
_BANDS = [
    (90, 101, "excellent"),
    (75,  90, "strong"),
    (60,  75, "decent"),
    (40,  60, "moderate"),
    ( 0,  40, "weak"),
]


def generate_explainability(
    criterion_scores: Dict[str, float],
    quality_scores: Dict[str, float],
    reasoning: Dict[str, str],
    criteria: List[Dict[str, Any]],
) -> Dict[str, List[str]]:
    """
    Generate strengths and improvements lists for Stage 6 output.

    Logic:
      - Strengths:    criteria or quality metrics scoring ≥ 75 (strong/excellent).
      - Improvements: criteria or quality metrics scoring < 60 (moderate/weak).
      - Neutral zone: 60–74 — mentioned only if there is nothing better to say.

    Parameters
    ----------
    criterion_scores : dict – {criterion_key: score} from multi-judge averaging.
    quality_scores   : dict – subset of quality metrics (resolution, sharpness, etc.)
    reasoning        : dict – per-criterion reasoning from multi-judge.
    criteria         : list – original criteria config (for display names).

    Returns
    -------
    dict with keys "strengths" and "improvements", each a list of strings.
    """
    # Map criterion key → display name
    key_to_name: Dict[str, str] = {}
    for c in criteria:
        key = c["name"].lower().replace(" ", "_")
        key_to_name[key] = c["name"]

    strengths: List[str] = []
    improvements: List[str] = []

    # --- Content criteria ---
    for key, score in criterion_scores.items():
        display = key_to_name.get(key, key.replace("_", " ").title())
        reasoning_text = reasoning.get(key, "")

        if score >= 75:
            msg = f"{display} ({int(score)}/100)"
            if reasoning_text:
                # Extract first judge's reasoning for brevity
                first = reasoning_text.split("|")[0].strip()
                # Remove judge label prefix if present (e.g. "Strict Judge: ...")
                if ":" in first:
                    first = first.split(":", 1)[1].strip()
                if first:
                    msg += f" — {first}"
            strengths.append(msg)
        elif score < 60:
            msg = f"{display} ({int(score)}/100) needs improvement"
            if reasoning_text:
                first = reasoning_text.split("|")[0].strip()
                if ":" in first:
                    first = first.split(":", 1)[1].strip()
                if first:
                    msg += f": {first}"
            improvements.append(msg)

    # --- Quality metrics (selected ones that viewers experience directly) ---
    quality_labels = {
        "sharpness": "Video sharpness",
        "stability": "Camera stability",
        "brightness": "Lighting / brightness",
        "audio_clarity": "Audio clarity",
    }

    for key, label in quality_labels.items():
        score = quality_scores.get(key)
        if score is None:
            continue
        if score >= 75:
            strengths.append(f"{label} ({int(score)}/100)")
        elif score < 60:
            improvements.append(f"{label} ({int(score)}/100) could be improved")

    # If both lists are empty (everything was in the neutral zone), surface
    # the top/bottom content criterion as a comment
    if not strengths and not improvements and criterion_scores:
        best_key = max(criterion_scores, key=criterion_scores.__getitem__)
        worst_key = min(criterion_scores, key=criterion_scores.__getitem__)
        if criterion_scores[best_key] > 60:
            strengths.append(
                f"{key_to_name.get(best_key, best_key)} "
                f"({int(criterion_scores[best_key])}/100) was the strongest area"
            )
        if criterion_scores[worst_key] < 75:
            improvements.append(
                f"{key_to_name.get(worst_key, worst_key)} "
                f"({int(criterion_scores[worst_key])}/100) has the most room to grow"
            )

    return {
        "strengths": strengths,
        "improvements": improvements,
    }