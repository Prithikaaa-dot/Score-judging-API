"""
content_evaluator.py
--------------------
Stage 3c – Multimodal content evaluation using Claude Sonnet 4 Vision.

Inputs:
  - Transcript (text from Faster-Whisper, Tamil-normalized)
  - Representative frames (JPEGs from FrameExtractor)
  - Criteria list from evaluation_config (name + weight per criterion)
  - content_prompt (contextual background, NOT used to derive weights)
  - expected_text (optional reference text for similarity comparison)

Output:
  - Per-criterion scores (0–100)
  - Reasoning text per criterion
  - Weighted content_score

Design constraints (CRITICAL):
  • Weights come ONLY from evaluation_config.criteria — never inferred
    from content_prompt.
  • content_prompt is passed to the LLM as *context* (what the video is
    about) so the judge understands the domain, but the judging rubric
    (criteria names + weights) comes entirely from the caller.
  • temperature=0 is set on every LLM call for determinism.
  • When expected_text is provided, the LLM is instructed to compare
    the transcript against it, treating ல/ள/ழ, ந/ன, ர/ற as equivalent.
"""
from __future__ import annotations
from urllib import response
from anthropic import Anthropic
import base64
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Maximum number of frames to send per LLM call.
MAX_FRAMES_PER_CALL = 15


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class ContentScores:
    """Per-criterion scores (0–100) plus the weighted content_score."""

    def __init__(
        self,
        criterion_scores: Dict[str, float],
        content_score: float,
        reasoning: Dict[str, str],
        transcript: str,
    ):
        self.criterion_scores = criterion_scores   # e.g. {"creativity": 85, ...}
        self.content_score = content_score         # weighted aggregate
        self.reasoning = reasoning                 # per-criterion reasoning text
        self.transcript = transcript


# ---------------------------------------------------------------------------
# ContentEvaluator
# ---------------------------------------------------------------------------

class ContentEvaluator:
    """
    Sends transcript + frames to Claude Sonnet 4 Vision and parses criterion scores.

    One instance is shared across the app; it holds only the API key and
    a reference to the Anthropic client (lazy-loaded).
    """

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY must be set to use ContentEvaluator."
            )
        self.api_key = api_key
        self._client = None  # lazy-loaded

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        transcript: str,
        frame_paths: List[Path],
        video_path,
        criteria: List[Dict[str, Any]],
        content_prompt: str,
        expected_text: Optional[str] = None,
    ) -> ContentScores:
        """
        Run a single evaluation pass (one judge).

        Parameters
        ----------
        transcript     : str    – Full speech transcript (already Tamil-normalized).
        frame_paths    : list   – Paths to representative JPEG frames.
        criteria       : list   – [{"name": str, "weight": float}, ...].
                                  Weights must sum to 100.
        content_prompt : str    – Contextual description of the task.
                                  NOT used to derive weights.
        expected_text  : str    – Optional reference text to compare against.
                                  Tamil phonetic equivalents are pre-normalized
                                  by TamilNormalizer before reaching here.

        Returns
        -------
        ContentScores with scores, reasoning, weighted content_score.
        """
        client = self._get_client()

        parts = self._build_messages(
            transcript, frame_paths, criteria, content_prompt, expected_text
        )

        logger.info(
            "Calling Claude Sonnet 4 | frames=%d | criteria=%s | expected_text=%s",
            min(len(frame_paths), MAX_FRAMES_PER_CALL),
            [c["name"] for c in criteria],
            "yes" if expected_text else "no",
        )

        response = client.messages.create(
            system="""
You are a JSON API.

Always return valid JSON.

Never return explanations.
Never return markdown.
Never return prose.
""",
            model="claude-sonnet-4-6",
            max_tokens=4000,
            temperature=0,
            messages=[
                {
                    "role": "user",
                    "content": parts
                }
            ]
        )
        print("\n===== CLAUDE TOKEN USAGE =====")

        if hasattr(response, "usage"):
            print(f"Input Tokens  : {response.usage.input_tokens}")
            print(f"Output Tokens : {response.usage.output_tokens}")

            total = (
                response.usage.input_tokens
                + response.usage.output_tokens
            )

            print(f"Total Tokens  : {total}")

        print("==============================\n")

        raw_text = response.content[0].text
        logger.debug("Claude raw response: %s", raw_text)
        return self._parse_response(raw_text, criteria, transcript)

    # ------------------------------------------------------------------
    # Message construction
    # ------------------------------------------------------------------
    def _build_messages(
        self,
        transcript,
        frame_paths,
        criteria,
        content_prompt,
        expected_text,
    ):

        parts = []

        prompt = f"""
You are an expert competition judge.

Context:
{content_prompt}

Transcript:
{transcript}

IMPORTANT:

A set of representative still frames from the video has been provided as images,
along with the full speech transcript.

Use the transcript as the PRIMARY source for:

- Accuracy
- Fluency
- Confidence (as conveyed through word choice and structure)

Use the provided frames as supporting visual evidence for:

- Expression
- Body language
- Visual presentation

Base your evaluation only on the transcript and the provided frames. Do not
assume access to audio, motion, or any part of the video not shown in the
frames.
"""

        if expected_text:
            prompt += f"""

Expected Text:
{expected_text}

Treat these Tamil letters as equivalent:
ல ள ழ
ந ன
ர ற
"""

        criteria_lines = "\n".join(
            f"- {c['name']} ({c['weight']}%)"
            for c in criteria
        )

        prompt += f"""

Evaluate using these criteria:

{criteria_lines}

Return ONLY valid JSON.

DO NOT provide explanations before the JSON.
DO NOT provide markdown.
DO NOT provide analysis text.
DO NOT wrap JSON inside ```json blocks.

Your response MUST start with {{ and end with }}.

Example:
{{
  "accuracy": 85,
  "completeness": 90,
  "fluency": 88,
  "confidence": 80,
  "reasoning": {{
    "accuracy": "Minor pronunciation mistakes.",
    "completeness": "Entire verse was recited.",
    "fluency": "Speech was smooth.",
    "confidence": "Participant appeared confident."
  }}
}}

"""

        parts.append({
            "type": "text",
            "text": prompt
        })

        for frame_path in frame_paths[:MAX_FRAMES_PER_CALL]:
            try:
                image_data = _encode_image(frame_path)

                parts.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image_data
                    }
                })

            except Exception as exc:
                logger.warning(
                    "Failed to load frame %s: %s",
                    frame_path,
                    exc
                )

        return parts

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_response(
        self,
        raw_text: str,
        criteria: List[Dict[str, Any]],
        transcript: str,
    ) -> ContentScores:

        try:
            raw_text = raw_text.strip()

            raw_text = raw_text.replace("```json", "")
            raw_text = raw_text.replace("```JSON", "")
            raw_text = raw_text.replace("```", "")

            raw_text = raw_text.strip()

            match = re.search(r"\{.*\}", raw_text, re.DOTALL)

            if not match:
                raise ValueError("No JSON object found")

            data = json.loads(match.group(0))

        except Exception as exc:
            logger.error(
                "Failed to parse LLM JSON response: %s | raw=%r",
                exc,
                raw_text[:500]
            )
            data = {}

        criterion_scores: Dict[str, float] = {}

        for c in criteria:
            key = c["name"].lower().replace(" ", "_")

            raw_score = data.get(
                key,
                data.get(c["name"].lower(), 50)
            )

            criterion_scores[key] = float(
                max(0, min(100, raw_score))
            )

        reasoning: Dict[str, str] = {}

        raw_reasoning = data.get("reasoning", {})

        for c in criteria:
            key = c["name"].lower().replace(" ", "_")

            reasoning[key] = raw_reasoning.get(
                key,
                raw_reasoning.get(
                    c["name"].lower(),
                    ""
                )
            )

        content_score = _compute_content_score(
            criterion_scores,
            criteria
        )

        return ContentScores(
            criterion_scores=criterion_scores,
            content_score=content_score,
            reasoning=reasoning,
            transcript=transcript,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _get_client(self):
        """Lazy-load the Anthropic client."""
        if self._client is None:
            try:
                from anthropic import Anthropic

                self._client = Anthropic(
                    api_key=self.api_key
                )

            except ImportError as exc:
                raise RuntimeError(
                    "anthropic package is not installed. "
                    "Run: pip install anthropic"
                ) from exc

        return self._client


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _encode_image(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _compute_content_score(
    criterion_scores: Dict[str, float],
    criteria: List[Dict[str, Any]],
) -> float:
    """Weighted average of criterion scores."""
    total_weight = sum(c["weight"] for c in criteria)
    if total_weight == 0:
        return 0.0

    weighted_sum = 0.0
    for c in criteria:
        key = c["name"].lower().replace(" ", "_")
        score = criterion_scores.get(key, 50.0)
        weighted_sum += score * (c["weight"] / total_weight)

    return round(weighted_sum, 2)