"""
Stage 1 – Video Processing Service
====================================
Downloads the remote video file and extracts:
  • Metadata  (duration, fps, resolution, codec, bitrate)
  • Raw frames (saved to disk for Stage 2)
  • Audio track (reserved for Stage 3 – audio quality)

Tools used: FFmpeg (via subprocess), OpenCV, MoviePy.
"""
from __future__ import annotations

import hashlib
import logging
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import cv2
import httpx
from moviepy import VideoFileClip

from app.core.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class ProcessorResult:
    local_path: str                        # Path to the downloaded video file
    frames_dir: str                        # Directory containing sampled frames
    audio_path: Optional[str]             # Path to extracted WAV (None if no audio)
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# VideoProcessor
# ---------------------------------------------------------------------------

class VideoProcessor:
    """
    Downloads a video from a URL and prepares it for the evaluation pipeline.

    Parameters
    ----------
    download_dir : str
        Root directory where videos and extracted assets are stored.
    sample_frames : int
        Number of frames to extract uniformly for quality analysis.
    timeout : int
        HTTP download timeout in seconds.
    """

    def __init__(
        self,
        download_dir: str | None = None,
        sample_frames: int | None = None,
        timeout: int = 120,
    ):
        self.download_dir = Path(download_dir or settings.DOWNLOAD_DIR)
        self.sample_frames = sample_frames or settings.SAMPLE_FRAMES
        self.timeout = timeout
        self.download_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def process(self, video_url: str) -> ProcessorResult:
        """
        Full Stage-1 pipeline:
          1. Download video
          2. Validate with FFmpeg
          3. Extract metadata via MoviePy + OpenCV
          4. Sample frames
          5. Extract audio track

        Parameters
        ----------
        video_url : str
            Publicly accessible URL of the video.

        Returns
        -------
        ProcessorResult
        """
        warnings: list[str] = []

        # 1. Download -------------------------------------------------
        local_path = await self._download(video_url)
        logger.info("Video downloaded to: %s", local_path)

        # 2. FFmpeg probe (validate + extra metadata) -----------------
        ffprobe_meta = self._ffprobe(local_path)

        # 3. MoviePy + OpenCV metadata --------------------------------
        meta = self._extract_metadata(local_path, ffprobe_meta)

        # 4. Sample frames -------------------------------------------
        frames_dir = self._extract_frames(local_path)

        # 5. Audio track ---------------------------------------------
        audio_path, audio_warning = self._extract_audio(local_path)
        if audio_warning:
            warnings.append(audio_warning)

        return ProcessorResult(
            local_path=str(local_path),
            frames_dir=str(frames_dir),
            audio_path=audio_path,
            metadata=meta,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Download
    # ------------------------------------------------------------------

    async def _download(self, url: str) -> Path:
        """Stream-download the video; use a content-hash filename to deduplicate."""
        url_hash = hashlib.md5(url.encode()).hexdigest()[:12]
        suffix = Path(urlparse(url).path).suffix or ".mp4"
        dest = self.download_dir / f"{url_hash}{suffix}"

        if dest.exists():
            logger.info("Cache hit – skipping download: %s", dest)
            return dest

        logger.info("Downloading: %s", url)
        async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
            async with client.stream("GET", url) as response:
                response.raise_for_status()
                with open(dest, "wb") as fh:
                    async for chunk in response.aiter_bytes(chunk_size=1 << 16):
                        fh.write(chunk)

        logger.info("Download complete: %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
        return dest

    # ------------------------------------------------------------------
    # FFmpeg probe
    # ------------------------------------------------------------------

    def _ffprobe(self, path: Path) -> dict:
        """Run ffprobe to extract stream information."""
        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_streams", "-show_format",
            str(path),
        ]
        try:
            import json
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            return json.loads(result.stdout) if result.returncode == 0 else {}
        except Exception as exc:
            logger.warning("ffprobe failed: %s", exc)
            return {}

    # ------------------------------------------------------------------
    # Metadata extraction
    # ------------------------------------------------------------------

    def _extract_metadata(self, path: Path, ffprobe_meta: dict) -> dict:
        """Combine MoviePy + OpenCV + ffprobe into a single metadata dict."""
        meta: dict = {}

        # --- MoviePy ---
        try:
            clip = VideoFileClip(str(path))
            meta["duration"] = round(clip.duration, 3)
            meta["fps"] = clip.fps
            meta["resolution"] = f"{clip.size[0]}x{clip.size[1]}"
            meta["width"] = clip.size[0]
            meta["height"] = clip.size[1]
            clip.close()
        except Exception as exc:
            logger.warning("MoviePy metadata extraction failed: %s", exc)

        # --- OpenCV (fill gaps / cross-check) ---
        cap = cv2.VideoCapture(str(path))
        if cap.isOpened():
            if "fps" not in meta or meta["fps"] == 0:
                meta["fps"] = cap.get(cv2.CAP_PROP_FPS)
            if "width" not in meta:
                meta["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                meta["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                meta["resolution"] = f"{meta['width']}x{meta['height']}"

            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            meta["codec"] = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip()
            cap.release()

        # --- File size ---
        meta["size_bytes"] = path.stat().st_size

        # --- Bitrate from ffprobe ---
        try:
            fmt = ffprobe_meta.get("format", {})
            if fmt.get("bit_rate"):
                meta["bitrate_kbps"] = round(int(fmt["bit_rate"]) / 1000, 1)
        except Exception:
            pass

        # Fallback bitrate from file size
        if "bitrate_kbps" not in meta and meta.get("duration", 0) > 0:
            meta["bitrate_kbps"] = round(
                meta["size_bytes"] * 8 / meta["duration"] / 1000, 1
            )

        logger.info("Metadata: %s", meta)
        return meta

    # ------------------------------------------------------------------
    # Frame extraction
    # ------------------------------------------------------------------

    def _extract_frames(self, path: Path) -> Path:
        """
        Extract `self.sample_frames` frames uniformly using OpenCV.
        Frames are saved as JPEG files inside a sibling directory.
        """
        frames_dir = path.parent / f"{path.stem}_frames"
        frames_dir.mkdir(exist_ok=True)

        # Skip if already extracted
        existing = list(frames_dir.glob("frame_*.jpg"))
        if len(existing) >= self.sample_frames:
            logger.info("Frames already extracted (%d files)", len(existing))
            return frames_dir

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            logger.error("OpenCV cannot open video for frame extraction: %s", path)
            return frames_dir

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return frames_dir

        import numpy as np
        indices = np.linspace(0, total - 1, self.sample_frames, dtype=int)

        saved = 0
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            out = frames_dir / f"frame_{idx:06d}.jpg"
            cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            saved += 1

        cap.release()
        logger.info("Extracted %d frames to %s", saved, frames_dir)
        return frames_dir

    # ------------------------------------------------------------------
    # Audio extraction
    # ------------------------------------------------------------------

    def _extract_audio(self, path: Path) -> tuple[Optional[str], Optional[str]]:
        """
        Extract the audio stream as 16 kHz mono WAV using MoviePy.

        Returns
        -------
        (audio_path, warning_message)
        """
        audio_out = path.parent / f"{path.stem}_audio.wav"

        try:
            clip = VideoFileClip(str(path))
            if clip.audio is None:
                clip.close()
                return None, "No audio stream found in video."

            clip.audio.write_audiofile(
                str(audio_out),
                fps=16000,
                nbytes=2,
                ffmpeg_params=["-ac", "1"],
                logger=None,
            )
            clip.close()
            logger.info("Audio extracted to: %s", audio_out)
            return str(audio_out), None
        except Exception as exc:
            logger.warning("Audio extraction failed: %s", exc)
            return None, f"Audio extraction error: {exc}"
