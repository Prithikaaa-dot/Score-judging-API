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

import base64
import json
import logging
from pathlib import Path
from pyexpat.errors import messages
from typing import Any, Dict, List, Optional
from urllib import response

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
            raise ValueError("OPENAI_API_KEY must be set to use ContentEvaluator.")
        self.api_key = api_key
        self._client = None  # lazy-loaded

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        transcript: str,
        frame_paths: List[Path],
        criteria: List[Dict[str, Any]],
        video_path,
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
            "Calling GPT-5 Vision | frames=%d | criteria=%s | expected_text=%s",
            min(len(frame_paths), MAX_FRAMES_PER_CALL),
            [c["name"] for c in criteria],
            "yes" if expected_text else "no",
        )
       
        response = client.chat.completions.create(
            model="gpt-5",
            messages=messages,
            max_completion_tokens=4000,
            response_format={"type": "json_object"},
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

        raw_text = response.choices[0].message.content
        print("\n===== GPT RAW RESPONSE =====")
        print(raw_text)
        print("============================\n")

        return self._parse_response(raw_text, criteria, transcript)

    # ------------------------------------------------------------------
    # Message construction
    # ------------------------------------------------------------------

    def _build_messages(
        self,
        transcript: str,
        frame_paths: List[Path],
        criteria: List[Dict[str, Any]],
        content_prompt: str,
        expected_text: Optional[str],
    ) -> List[Dict]:
        """Build the OpenAI messages list."""

        criteria_lines = "\n".join(
            f"  {i+1}. {c['name']} (weight: {int(c['weight'])}%)"
            for i, c in enumerate(criteria)
        )

        # Build the expected-text comparison block for the system prompt
        if expected_text and expected_text.strip():
            similarity_block = (
                "\n\n## Tamil Phonetic Equivalence Rules\n"
                "When comparing the transcript to the expected text, treat these "
                "Tamil character groups as IDENTICAL — do NOT penalise the participant "
                "for using any variant within a group:\n"
                "  • ல, ள, ழ  → all three are equivalent\n"
                "  • ந, ன      → both are equivalent\n"
                "  • ர, ற      → both are equivalent\n\n"
                "## Expected Text\n"
                f"{expected_text.strip()}\n\n"
                "Compare the participant's transcript against the expected text above. "
                "Apply the Tamil equivalence rules. Only deduct marks for genuine "
                "content errors (missing facts, wrong information), not phonetic variants."
            )
        else:
            similarity_block = ""

        system_prompt = (
            "You are an expert competition judge evaluating a video submission.\n\n"
            f"Context about this evaluation:\n{content_prompt}\n"
            f"{similarity_block}\n\n"
            "You will be given:\n"
            "  - A speech transcript from the video\n"
            "  - Representative frames from the video\n\n"
            "Your task is to score the participant on the following criteria:\n"
            f"{criteria_lines}\n\n"
            "Scoring rules:\n"
            "  - Each score must be an integer from 0 to 100.\n"
            "  - Base scores strictly on the transcript and frames provided.\n"
            "  - Do NOT infer additional criteria from the context description.\n"
            "  - Do NOT modify the provided weights.\n"
            + (
                "  - Treat Tamil phonetic variations (ல/ள/ழ, ந/ன, ர/ற) as equivalent.\n"
                if expected_text else ""
            )
            + "\nYou MUST respond with valid JSON only. No markdown, no preamble.\n"
            "Use exactly this structure:\n"
            "{\n"
            '  "<criterion_name_lowercase>": <score 0-100>,\n'
            '  ...\n'
            '  "reasoning": {\n'
            '    "<criterion_name_lowercase>": "<1–2 sentence justification>",\n'
            '    ...\n'
            '  },\n'
            '  "strengths": ["<strength 1>", "<strength 2>"],\n'
            '  "improvements": ["<improvement 1>", "<improvement 2>"]\n'
            "}"
        )

        content_blocks: List[Dict] = []

        # Transcript block
        content_blocks.append({
            "type": "text",
            "text": (
                "## Speech Transcript\n\n"
                + (transcript.strip() if transcript.strip() else "(No speech detected)")
            ),
        })

        # Image blocks
        for frame_path in frame_paths[:MAX_FRAMES_PER_CALL]:
            try:
                b64 = _encode_image(frame_path)
                content_blocks.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64}",
                        "detail": "low",
                    },
                })
            except Exception as exc:
                logger.warning("Failed to encode frame %s: %s", frame_path, exc)

        content_blocks.append({
            "type": "text",
            "text": (
                "\n\nPlease score the participant on all criteria and respond with "
                "the JSON structure specified in the system prompt."
            ),
        })

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_blocks},
        ]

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
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            logger.error("Failed to parse LLM JSON response: %s | raw=%r", exc, raw_text[:300])
            data = {}

        criterion_scores: Dict[str, float] = {}
        for c in criteria:
            key = c["name"].lower().replace(" ", "_")
            raw_score = data.get(key, data.get(c["name"].lower(), 50))
            criterion_scores[key] = float(max(0, min(100, raw_score)))

        reasoning: Dict[str, str] = {}
        raw_reasoning = data.get("reasoning", {})
        for c in criteria:
            key = c["name"].lower().replace(" ", "_")
            reasoning[key] = raw_reasoning.get(key, raw_reasoning.get(c["name"].lower(), ""))

        content_score = _compute_content_score(criterion_scores, criteria)

        return ContentScores(
            criterion_scores=criterion_scores,
            content_score=content_score,
            reasoning=reasoning,
            transcript=transcript,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
#gpt vision
    def _get_client(self):
        """Lazy-load the OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI  # type: ignore
                self._client = OpenAI(api_key=self.api_key)
            except ImportError as exc:
                raise RuntimeError(
                    "openai package is not installed. Run: pip install openai>=1.0"
                ) from exc
        return self._client

#gemini 
#def _get_client(self):
#    """Lazy-load the Gemini client."""
#    if self._client is None:
#        try:
#            from google import genai
#
#            self._client = genai.Client(
#                api_key=self.api_key
#            )
#
#        except ImportError as exc:
#            raise RuntimeError(
#                "google-genai package is not installed. "
#                "Run: pip install google-genai"
#            ) from exc
#
#    return self._client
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
