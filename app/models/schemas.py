"""
Pydantic request / response schemas.
"""
from __future__ import annotations

from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, HttpUrl, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class EvaluationStatus(str, Enum):
    COMPLETED = "completed"
    FAILED    = "failed"


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

class CriterionConfig(BaseModel):
    name: str   = Field(..., description="Criterion name, e.g. 'Accuracy'.")
    weight: float = Field(..., ge=0, le=100, description="Weight as a percentage (0-100).")


class EvaluationConfig(BaseModel):
    quality_weight: float = Field(default=30, ge=0, le=100)
    content_weight: float = Field(default=70, ge=0, le=100)
    content_prompt: Optional[str] = Field(
        default=None,
        description="Context about what the participant should do. Used by the LLM judge.",
    )
    criteria: Optional[List[CriterionConfig]] = Field(
        default=None,
        description="Evaluation criteria with weights. Required for content scoring.",
    )
    expected_text: Optional[str] = Field(
        default=None,
        description=(
            "Optional reference/expected speech text. "
            "When provided, the LLM compares the participant's transcript against this "
            "text. Tamil phonetic variations (ல/ள/ழ, ந/ன, ர/ற) are treated as equivalent."
        ),
    )

    @model_validator(mode="after")
    def _require_criteria_with_prompt(self) -> "EvaluationConfig":
        if self.content_prompt and not self.criteria:
            raise ValueError("criteria must be provided when content_prompt is set.")
        return self


class EvaluateRequest(BaseModel):
    video_url: HttpUrl = Field(..., description="Publicly accessible video URL.")
    evaluation_config: EvaluationConfig = Field(default_factory=EvaluationConfig)
    provider: Optional[Literal["openai", "gemini", "claude"]] = Field(
        default="openai",
        description="LLM provider to use for content evaluation. Defaults to 'openai'.",
    )


# ---------------------------------------------------------------------------
# Video metadata (Stage 1)
# ---------------------------------------------------------------------------

class VideoMetadata(BaseModel):
    duration: float
    fps: float
    resolution: str
    codec: str          = ""
    bitrate_kbps: float = 0.0
    size_bytes: int     = 0


# ---------------------------------------------------------------------------
# Quality breakdown (Stage 2)
# ---------------------------------------------------------------------------

class QualityBreakdown(BaseModel):
    resolution: float      = Field(..., ge=0, le=100)
    brightness: float      = Field(..., ge=0, le=100)
    sharpness: float       = Field(..., ge=0, le=100)
    stability: float       = Field(..., ge=0, le=100)
    overall_quality: float = Field(..., ge=0, le=100)


# ---------------------------------------------------------------------------
# Content breakdown (Stages 3-4)
# ---------------------------------------------------------------------------

class ContentBreakdown(BaseModel):
    criterion_scores: Dict[str, float] = Field(
        ..., description="Per-criterion scores (0-100) after multi-judge averaging."
    )
    reasoning: Dict[str, str] = Field(
        default_factory=dict,
        description="Per-criterion reasoning text from the judge panel.",
    )
    transcript_similarity: Optional[float] = Field(
        default=None,
        description=(
            "Character-level similarity (0.0–1.0) between the participant's transcript "
            "and the expected text, after Tamil normalization. None if no expected text."
        ),
    )


# ---------------------------------------------------------------------------
# Response (Stages 5-6)  — no database fields
# ---------------------------------------------------------------------------

class EvaluateResponse(BaseModel):
    status: EvaluationStatus
    video_url: str
    metadata: VideoMetadata

    # Top-level scores
    quality_score: float           = Field(..., description="Stage 2 overall quality (0-100).")
    content_score: Optional[float] = Field(None, description="Stage 4 content score (0-100). Null when criteria not provided.")
    final_score:   Optional[float] = Field(None, description="Weighted combination of quality + content. Null when criteria not provided.")

    # Breakdowns
    quality_breakdown: QualityBreakdown
    content_breakdown: Optional[ContentBreakdown] = None

    # Explainability (Stage 6)
    strengths:    List[str] = Field(default_factory=list)
    improvements: List[str] = Field(default_factory=list)

    warnings: List[str] = Field(default_factory=list)