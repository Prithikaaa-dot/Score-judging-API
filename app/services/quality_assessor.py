"""
Stage 2 – Video Quality Evaluation Pipeline
=============================================
Produces four deterministic scores (0-100) using only:
  • OpenCV   – sharpness (Laplacian variance), brightness, optical-flow stability
  • MoviePy  – duration / fps cross-check
  • FFmpeg   – resolution reference (already parsed in Stage 1 metadata)

NO LLMs are used in this stage.

Scores
------
resolution  – tiered lookup against standard resolutions
sharpness   – Laplacian variance averaged across sampled frames
brightness  – mean luminance proximity to an ideal midpoint (128)
stability   – inverse of mean inter-frame optical-flow magnitude
overall     – weighted composite of the four scores
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Score output
# ---------------------------------------------------------------------------

@dataclass
class QualityScores:
    resolution: float = 0.0
    brightness: float = 0.0
    sharpness: float = 0.0
    stability: float = 0.0
    audio_clarity: float = 0.0      # Filled in by AudioAssessor, then passed here
    overall_quality: float = 0.0


# ---------------------------------------------------------------------------
# Scoring tables & constants
# ---------------------------------------------------------------------------

# (min_width, min_height, score)  – first match wins
RESOLUTION_TABLE: list[tuple[int, int, float]] = [
    (3840, 2160, 100.0),
    (2560, 1440, 98.0),
    (1920, 1080, 92.0),
    (1280, 720,  80.0),
    (854,  480,  60.0),
    (640,  360,  50.0),
    (0,    0,    30.0),
]

# Ideal luminance midpoint and acceptable deviation band
BRIGHTNESS_IDEAL = 128.0
BRIGHTNESS_BAND  = 80.0    # ±80 from ideal = score 0

# Laplacian variance → sharpness (values above this cap get 100)
SHARPNESS_CAP = 600.0
BLUR_THRESHOLD = 100.0     # frames below this are counted as blurry

# Optical-flow magnitude → stability (magnitudes above this cap = score 0)
FLOW_CAP = 15.0

# Composite weights (must sum to 1.0)
# audio_clarity is blended in after AudioAssessor runs via compute_overall()
VIDEO_WEIGHTS = {
    "resolution": 0.25,
    "sharpness":  0.30,
    "brightness": 0.20,
    "stability":  0.25,
}

# When audio is present, blend video composite with audio_clarity
OVERALL_WEIGHTS = {
    "video":  0.60,
    "audio":  0.40,
}


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(max(lo, min(hi, value)))


def _resolution_score(width: int, height: int) -> float:
    for min_w, min_h, score in RESOLUTION_TABLE:
        if width >= min_w and height >= min_h:
            return score
    return 30.0


def _brightness_score(mean_lum: float) -> float:
    """Score 100 at ideal, drops linearly to 0 at ±BRIGHTNESS_BAND."""
    deviation = abs(mean_lum - BRIGHTNESS_IDEAL)
    score = 100.0 * max(0.0, 1.0 - deviation / BRIGHTNESS_BAND)
    return _clamp(score)


def _sharpness_score(avg_lap_var: float) -> float:
    """Map Laplacian variance to 0-100."""
    score = 100.0 * min(avg_lap_var / SHARPNESS_CAP, 1.0)
    return _clamp(score)


def _stability_score(avg_flow_mag: float) -> float:
    """Lower optical-flow magnitude → more stable → higher score."""
    score = 100.0 * max(0.0, 1.0 - avg_flow_mag / FLOW_CAP)
    return _clamp(score)


# ---------------------------------------------------------------------------
# Main assessor
# ---------------------------------------------------------------------------

class QualityAssessor:
    """
    Computes video quality scores from a local video file.

    Parameters
    ----------
    sample_frames : int
        Number of frames to sample uniformly for per-frame metrics.
    stability_pairs : int
        Number of consecutive frame pairs used for optical-flow computation.
        Kept smaller than sample_frames because optical flow is expensive.
    """

    def __init__(self, sample_frames: int = 30, stability_pairs: int = 15):
        self.sample_frames   = sample_frames
        self.stability_pairs = stability_pairs

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def assess(self, video_path: str | Path, metadata: dict) -> QualityScores:
        """
        Run all four quality sub-assessments and return a QualityScores object.

        Parameters
        ----------
        video_path : str | Path
            Path to the local video file.
        metadata : dict
            Metadata dict produced by VideoProcessor (Stage 1).
            Must contain at least: width, height.
        """
        video_path = Path(video_path)
        scores = QualityScores()

        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        # 1. Resolution (from metadata, no CV needed)
        scores.resolution = _resolution_score(
            metadata.get("width", 0), metadata.get("height", 0)
        )
        logger.info("Resolution score: %.1f", scores.resolution)

        # 2. Open video with OpenCV for frame-level analysis
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error("OpenCV cannot open: %s", video_path)
            return scores

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            logger.warning("Frame count unavailable for %s", video_path)
            return scores

        # Sample indices for sharpness + brightness
        sample_idx = np.linspace(0, total_frames - 1, self.sample_frames, dtype=int)

        # Sample indices for optical flow (fewer pairs, consecutive)
        flow_idx = np.linspace(0, total_frames - 2, self.stability_pairs, dtype=int)

        # --- Per-frame metrics (sharpness + brightness) ---
        sharpness_vals: list[float] = []
        brightness_vals: list[float] = []

        for idx in sample_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Sharpness: Laplacian variance
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            sharpness_vals.append(lap_var)

            # Brightness: mean luminance on the Y channel
            brightness_vals.append(float(gray.mean()))

        if sharpness_vals:
            scores.sharpness = _sharpness_score(float(np.mean(sharpness_vals)))
        if brightness_vals:
            scores.brightness = _brightness_score(float(np.mean(brightness_vals)))

        logger.info(
            "Sharpness score: %.1f (avg Lap var=%.1f)",
            scores.sharpness, np.mean(sharpness_vals) if sharpness_vals else 0,
        )
        logger.info(
            "Brightness score: %.1f (avg lum=%.1f)",
            scores.brightness, np.mean(brightness_vals) if brightness_vals else 0,
        )

        # --- Optical-flow stability ---
        flow_mags: list[float] = []
        prev_gray: np.ndarray | None = None

        for idx in flow_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
            ret, frame = cap.read()
            if not ret or frame is None:
                prev_gray = None
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Downscale for speed
            gray_small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)

            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray_small,
                    None,
                    pyr_scale=0.5,
                    levels=3,
                    winsize=15,
                    iterations=3,
                    poly_n=5,
                    poly_sigma=1.2,
                    flags=0,
                )
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                flow_mags.append(float(mag.mean()))

            prev_gray = gray_small

        cap.release()

        if flow_mags:
            scores.stability = _stability_score(float(np.mean(flow_mags)))
        logger.info(
            "Stability score: %.1f (avg flow=%.3f)",
            scores.stability, np.mean(flow_mags) if flow_mags else 0,
        )

        # --- Weighted video composite (audio blended separately) ---
        video_composite = _clamp(
            VIDEO_WEIGHTS["resolution"] * scores.resolution
            + VIDEO_WEIGHTS["sharpness"]  * scores.sharpness
            + VIDEO_WEIGHTS["brightness"] * scores.brightness
            + VIDEO_WEIGHTS["stability"]  * scores.stability
        )
        # overall_quality is finalised in compute_overall() once audio score is known
        scores.overall_quality = round(video_composite, 1)

        logger.info("Video composite score: %.1f", scores.overall_quality)
        return scores

    # ------------------------------------------------------------------
    # Call AFTER AudioAssessor to blend video + audio into overall_quality
    # ------------------------------------------------------------------

    @staticmethod
    def compute_overall(scores: QualityScores, has_audio: bool = True) -> QualityScores:
        """
        Blend video composite and audio_clarity into overall_quality.

        Parameters
        ----------
        scores : QualityScores
            Object with all individual scores already populated.
        has_audio : bool
            If False, overall_quality = video composite only.
        """
        video_composite = _clamp(
            VIDEO_WEIGHTS["resolution"] * scores.resolution
            + VIDEO_WEIGHTS["sharpness"]  * scores.sharpness
            + VIDEO_WEIGHTS["brightness"] * scores.brightness
            + VIDEO_WEIGHTS["stability"]  * scores.stability
        )

        if has_audio and scores.audio_clarity > 0:
            overall = (
                OVERALL_WEIGHTS["video"] * video_composite
                + OVERALL_WEIGHTS["audio"] * scores.audio_clarity
            )
        else:
            overall = video_composite

        scores.overall_quality = round(_clamp(overall), 1)
        logger.info(
            "Overall quality: %.1f (video=%.1f, audio=%.1f, has_audio=%s)",
            scores.overall_quality, video_composite, scores.audio_clarity, has_audio,
        )
        return scores

    # ------------------------------------------------------------------
    # Convenience: round all scores for API response
    # ------------------------------------------------------------------

    @staticmethod
    def to_dict(scores: QualityScores) -> dict:
        return {
            "resolution":     round(scores.resolution, 1),
            "brightness":     round(scores.brightness, 1),
            "sharpness":      round(scores.sharpness, 1),
            "stability":      round(scores.stability, 1),
            "audio_clarity":  round(scores.audio_clarity, 1),
            "overall_quality": round(scores.overall_quality, 1),
        }
