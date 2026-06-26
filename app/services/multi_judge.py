"""
multi_judge.py
--------------
Stage 4 – Multi-Judge Reliability Layer.

Runs N independent evaluation passes through ContentEvaluator and averages
the per-criterion scores to reduce LLM variance.

Judge variants:
  - Judge 1 (Strict)    – rigorous, penalise vagueness
  - Judge 2 (Balanced)  – standard balanced interpretation
  - Judge 3 (Expert)    – domain expert perspective

Each judge sees the same transcript, frames, criteria, weights, and
expected_text. Only the evaluative stance differs.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_JUDGE_STANCES = [
    (
        "Strict Judge",
        "Apply the rubric rigorously. Penalise vague answers, lack of evidence, "
        "and missed criteria. Do not give benefit of the doubt.",
    ),
    (
        "Balanced Judge",
        "Apply the rubric with balanced judgment. Give credit where it is clearly "
        "earned, and deduct where standards are not met.",
    ),
    (
        "Expert Judge",
        "Apply the rubric from the perspective of a domain expert. Consider real-world "
        "applicability and depth of understanding, not just surface presentation.",
    ),
]


class MultiJudge:
    def __init__(self, num_judges: int = 3):
        self.num_judges = min(num_judges, len(_JUDGE_STANCES))

    def evaluate(
        self,
        transcript: str,
        frame_paths: List[Path],
        criteria: List[Dict[str, Any]],
        content_prompt: str,
        video_path,
        provider: str = "openai",
        expected_text: Optional[str] = None,
    ):
        from app.services.evaluator_factory import get_evaluator
        from app.services.content_evaluator import ContentScores, _compute_content_score

        evaluator = get_evaluator(provider)

        judge_results = []
        logger.info("Provider: %s", provider)
        logger.info("Frame count sent to model: %d", len(frame_paths))
        logger.info("Frame paths: %s", [str(p) for p in frame_paths])

        for i in range(self.num_judges):
            judge_name, stance = _JUDGE_STANCES[i]
            logger.info("Running %s (pass %d/%d)...", judge_name, i + 1, self.num_judges)

            augmented_prompt = (
                f"{content_prompt}\n\n"
                f"[Evaluator stance: {judge_name}] {stance}"
            )

            try:
                result = evaluator.evaluate(
                    transcript=transcript,
                    frame_paths=frame_paths,
                    criteria=criteria,
                    video_path=video_path,
                    content_prompt=augmented_prompt,
                    expected_text=expected_text,
                )
                judge_results.append(result)
                logger.info(
                    "%s scores: %s  |  content_score=%.1f",
                    judge_name,
                    {k: round(v, 1) for k, v in result.criterion_scores.items()},
                    result.content_score,
                )
            except Exception as exc:
                logger.error("%s evaluation failed: %s", judge_name, exc, exc_info=True)

        if not judge_results:
            raise RuntimeError("All judge evaluations failed. Cannot compute content score.")

        averaged_scores = _average_scores(judge_results)
        content_score = _compute_content_score(averaged_scores, criteria)
        merged_reasoning = _merge_reasoning(judge_results, _JUDGE_STANCES[: self.num_judges])

        logger.info(
            "Multi-judge averages: %s  |  final_content_score=%.1f",
            {k: round(v, 1) for k, v in averaged_scores.items()},
            content_score,
        )

        return ContentScores(
            criterion_scores=averaged_scores,
            content_score=content_score,
            reasoning=merged_reasoning,
            transcript=judge_results[0].transcript,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _average_scores(results) -> Dict[str, float]:
    if not results:
        return {}
    criterion_keys = list(results[0].criterion_scores.keys())
    averaged: Dict[str, float] = {}
    for key in criterion_keys:
        scores = [r.criterion_scores.get(key, 0.0) for r in results]
        averaged[key] = round(sum(scores) / len(scores), 2)
    return averaged


def _merge_reasoning(results, stances) -> Dict[str, str]:
    if not results:
        return {}
    criterion_keys = list(results[0].criterion_scores.keys())
    merged: Dict[str, str] = {}
    for key in criterion_keys:
        parts = []
        for result, (judge_name, _) in zip(results, stances):
            text = result.reasoning.get(key, "").strip()
            if text:
                parts.append(f"{judge_name}: {text}")
        merged[key] = " | ".join(parts) if parts else ""
    return merged