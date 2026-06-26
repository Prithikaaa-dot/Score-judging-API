"""
POST /v1/video/evaluate
-----------------------
Full pipeline: Stage 1 → 2 → 3 → 4 → 5 → 6.
No database. Returns the evaluation result directly.

Content evaluation (Stages 3-6) runs only when evaluation_config.criteria
is provided. Without it, the response contains quality scores only.
"""
from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.models.schemas import (
    ContentBreakdown,
    EvaluateRequest,
    EvaluateResponse,
    EvaluationStatus,
    QualityBreakdown,
    VideoMetadata,
)
from app.services.quality_assessor import QualityAssessor
from app.services.video_processor import VideoProcessor
from app.core.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# ── Singletons ────────────────────────────────────────────────────────────
_processor = VideoProcessor(download_dir=settings.DOWNLOAD_DIR)
_assessor  = QualityAssessor(sample_frames=settings.SAMPLE_FRAMES)

_transcriber     = None
_frame_extractor = None
_multi_judge     = None


def _get_content_pipeline():
    global _transcriber, _frame_extractor, _multi_judge

    if _multi_judge is None:
        from app.services.transcriber import Transcriber
        from app.services.frame_extractor import FrameExtractor
        from app.services.multi_judge import MultiJudge

        logger.info("WHISPER MODEL FROM CONFIG = %s", settings.WHISPER_MODEL)

        _transcriber = Transcriber(
            model_size=settings.WHISPER_MODEL,
            device=settings.DEVICE
        )
        _frame_extractor = FrameExtractor()
        _multi_judge = MultiJudge(num_judges=settings.NUM_JUDGES)

    return _transcriber, _frame_extractor, _multi_judge


def _validate_provider_key(provider: str):
    """Raise HTTP 503 if the required API key for the given provider is missing."""
    p = provider.lower()
    if p == "openai" and not settings.OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured.")
    if p == "gemini" and not settings.GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured.")
    if p == "claude" and not settings.ANTHROPIC_API_KEY:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY is not configured.")


# ── Route ────────────────────────────────────────────────────────────────

@router.post("/video/evaluate", response_model=EvaluateResponse)
async def evaluate_video(request: EvaluateRequest):
    url = str(request.video_url)
    cfg = request.evaluation_config
    provider = (getattr(request, "provider", None) or "openai").lower()

    logger.info("Evaluation request | url=%s | provider=%s", url, provider)

    # ── Stage 1: Download + extract ──────────────────────────────────────
    try:
        proc = await _processor.process(url)
    except Exception as exc:
        logger.exception("Stage 1 failed: %s", exc)
        raise HTTPException(status_code=422, detail=f"Video processing failed: {exc}")

    # ── Stage 2: Quality assessment ──────────────────────────────────────
    try:
        raw_scores = _assessor.assess(proc.local_path, proc.metadata)
    except Exception as exc:
        logger.exception("Stage 2 failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Quality assessment failed: {exc}")

    meta = proc.metadata
    quality_breakdown = QualityBreakdown(
        resolution=raw_scores.resolution,
        brightness=raw_scores.brightness,
        sharpness=raw_scores.sharpness,
        stability=raw_scores.stability,
        overall_quality=raw_scores.overall_quality,
    )

    content_breakdown  = None
    final_score        = None
    content_score      = None
    strengths: list[str]    = []
    improvements: list[str] = []

    if cfg.criteria:
        _validate_provider_key(provider)

        criteria_dicts = [{"name": c.name, "weight": c.weight} for c in cfg.criteria]
        content_prompt = cfg.content_prompt or ""
        expected_text  = cfg.expected_text
        frames_dir     = Path(tempfile.mkdtemp(prefix="frames_"))

        try:
            transcriber, frame_extractor, multi_judge = _get_content_pipeline()

            # Stage 3a – Transcription
            logger.info("Stage 3a: Transcribing audio...")
            raw_transcript = transcriber.transcribe(proc.audio_path)

            from app.services.tamil_normalizer import normalize_tamil, similarity_score
            transcript = normalize_tamil(raw_transcript)
            logger.info("Stage 3a: Tamil normalization applied.")

            transcript_sim: float | None = None
            if expected_text and expected_text.strip():
                transcript_sim = round(similarity_score(raw_transcript, expected_text), 4)
                logger.info(
                    "Transcript similarity (after normalization): %.1f%%",
                    transcript_sim * 100,
                )

            # Stage 3b – Frame extraction
            logger.info("Stage 3b: Extracting representative frames...")
            frame_paths = frame_extractor.extract(Path(proc.local_path), frames_dir)

            # Stages 3c + 4 – Multi-judge evaluation
            logger.info("Stages 3c/4: Running %d-judge evaluation (provider=%s)...", settings.NUM_JUDGES, provider)
            content_result = multi_judge.evaluate(
                transcript=transcript,
                frame_paths=frame_paths,
                criteria=criteria_dicts,
                video_path=proc.local_path,
                content_prompt=content_prompt,
                provider=provider,
                expected_text=expected_text,
            )

            content_score     = content_result.content_score
            content_breakdown = ContentBreakdown(
                criterion_scores=content_result.criterion_scores,
                reasoning=content_result.reasoning,
                transcript_similarity=transcript_sim,
            )

            # Stage 5 – Final score
            from app.services.scoring_engine import compute_final_score, generate_explainability

            final_score = compute_final_score(
                quality_score=raw_scores.overall_quality,
                content_score=content_result.content_score,
                quality_weight=cfg.quality_weight,
                content_weight=cfg.content_weight,
            )

            # Stage 6 – Explainability
            expl = generate_explainability(
                criterion_scores=content_result.criterion_scores,
                quality_scores={
                    "sharpness":  raw_scores.sharpness,
                    "stability":  raw_scores.stability,
                    "brightness": raw_scores.brightness,
                },
                reasoning=content_result.reasoning,
                criteria=criteria_dicts,
            )
            strengths    = expl["strengths"]
            improvements = expl["improvements"]

            logger.info(
                "Evaluation complete | quality=%.1f | content=%.1f | final=%.1f | sim=%s",
                raw_scores.overall_quality,
                content_result.content_score,
                final_score,
                f"{transcript_sim*100:.1f}%" if transcript_sim is not None else "n/a",
            )

        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Stages 3-6 failed: %s", exc)
            raise HTTPException(status_code=500, detail=f"Content evaluation failed: {exc}")
        finally:
            shutil.rmtree(frames_dir, ignore_errors=True)

    return EvaluateResponse(
        status=EvaluationStatus.COMPLETED,
        video_url=url,
        metadata=VideoMetadata(
            duration    =meta.get("duration", 0.0),
            fps         =meta.get("fps", 0.0),
            resolution  =meta.get("resolution", "unknown"),
            codec       =meta.get("codec", ""),
            bitrate_kbps=meta.get("bitrate_kbps", 0.0),
            size_bytes  =meta.get("size_bytes", 0),
        ),
        quality_score    =raw_scores.overall_quality,
        content_score    =content_score,
        final_score      =final_score,
        quality_breakdown=quality_breakdown,
        content_breakdown=content_breakdown,
        strengths        =strengths,
        improvements     =improvements,
        warnings         =proc.warnings,
    )