"""
content_evaluator.py
--------------------
Stage 3c – Multimodal content evaluation using GPT-5 Vision.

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
from pyexpat.errors import messages
from google import genai
from PIL import Image
import base64
import json
import logging
import time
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
    Sends transcript + frames to GPT-5 Vision and parses criterion scores.

    One instance is shared across the app; it holds only the API key and
    a reference to the OpenAI client (lazy-loaded).
    """

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError(
    "GEMINI_API_KEY must be set to use ContentEvaluator."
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
        expected_text: Optional[str] = None,   # NEW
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

        messages = self._build_messages(
            transcript, frame_paths, criteria, content_prompt, expected_text
        )

        logger.info(
    "Calling Gemini 2.5 Flash | frames=%d | criteria=%s | expected_text=%s",
    min(len(frame_paths), MAX_FRAMES_PER_CALL),
    [c["name"] for c in criteria],
    "yes" if expected_text else "no",
)

        video_file = client.files.upload(
            file=str(video_path)
        )

        logger.info(
            "Uploaded video to Gemini: %s",
            video_file.name
        )

        # Wait until Gemini finishes processing
        while video_file.state.name not in ["ACTIVE", "FAILED"]:

            logger.info(
                "Waiting for Gemini file processing... current state=%s",
                video_file.state.name
            )

            time.sleep(2)

            video_file = client.files.get(
                name=video_file.name
            )
            if video_file.state.name == "FAILED":
                raise RuntimeError(
                f"Gemini file processing failed: {video_file.name}"
    )

        logger.info(
            "Gemini file is ACTIVE: %s",
            video_file.name
        )
        print("\n===== GEMINI INPUT =====")
        print("Messages:")
        for msg in messages:
            print(msg)

        print(f"Video File: {video_path}")
        print("========================\n")

        response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=[
        video_file,
        *messages
    ],
)
        if hasattr(response, "usage") and response.usage:
            print("\n===== TOKEN USAGE =====")
            print(f"Input Tokens  : {response.usage.prompt_tokens}")
            print(f"Output Tokens : {response.usage.completion_tokens}")
            print(f"Total Tokens  : {response.usage.total_tokens}")
            print("=======================\n")
        print("\n===== FULL RESPONSE =====")
        print(response)
        print("========================\n")

        raw_text = response.text
        print("\n===== GPT RAW RESPONSE =====")
        print(raw_text)
        print("============================\n")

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

A full video file has been provided.

Use the uploaded video and its audio track as the PRIMARY source for:

- Accuracy
- Pronunciation
- Fluency
- Confidence
- Pace
- Expression
- Body language

Use transcript only as supporting evidence.

Do not state that audio or video is unavailable.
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

Example:

{{
  "accuracy": 85,
  "fluency": 90,
  "confidence": 80,
  "reasoning": {{
    "accuracy": "...",
    "fluency": "...",
    "confidence": "..."
  }}
}}
"""

        parts.append(prompt)

        for frame_path in frame_paths[:MAX_FRAMES_PER_CALL]:
            try:
                img = Image.open(frame_path)
                parts.append(img)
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
            # Gemini often wraps JSON inside markdown code blocks
            raw_text = raw_text.strip()

            raw_text = raw_text.replace("```json", "")
            raw_text = raw_text.replace("```JSON", "")
            raw_text = raw_text.replace("```", "")

            raw_text = raw_text.strip()

            data = json.loads(raw_text)

        except json.JSONDecodeError as exc:
            logger.error(
                "Failed to parse LLM JSON response: %s | raw=%r",
                exc,
                raw_text[:300]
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
        """Lazy-load the Gemini client."""
        if self._client is None:
            try:
                from google import genai

                self._client = genai.Client(
                    api_key=self.api_key
                )

            except ImportError as exc:
                raise RuntimeError(
                    "google-genai package is not installed. "
                    "Run: pip install google-genai"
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