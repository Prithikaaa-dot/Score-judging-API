"""
frame_extractor.py
------------------
Stage 3b – Representative frame extraction.

Strategy (in order of preference):
  1. PySceneDetect (ContentDetector) – detects actual scene cuts and picks
     one keyframe per scene. Best for videos with multiple distinct scenes.
  2. Periodic fallback – if PySceneDetect finds < 3 scenes (e.g. a single
     talking-head shot), falls back to evenly-spaced frame sampling.

Both strategies use OpenCV for the actual frame reading and saving.

Output: A list of JPEG paths for the representative frames (10–20 images).
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Desired range of representative frames to extract
MIN_FRAMES = 10
MAX_FRAMES = 20


class FrameExtractor:
    """
    Extracts representative frames from a video file.

    Usage
    -----
    extractor = FrameExtractor()
    frame_paths = extractor.extract(video_path, output_dir)
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, video_path: Path, output_dir: Path) -> List[Path]:
        """
        Extract representative frames from the given video.

        Parameters
        ----------
        video_path : Path
            Path to the downloaded video file.
        output_dir : Path
            Directory where extracted JPEG frames will be saved.
            Created if it doesn't exist.

        Returns
        -------
        List[Path]
            Sorted list of paths to the extracted JPEG frames.
            Between MIN_FRAMES and MAX_FRAMES items.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Try scene-based extraction first
        frames = self._extract_by_scenes(video_path, output_dir)

        if len(frames) < MIN_FRAMES:
            logger.info(
                "Scene-based extraction yielded only %d frames (min=%d). "
                "Switching to periodic sampling.",
                len(frames),
                MIN_FRAMES,
            )
            # Clean up the too-few scene frames before switching
            for f in frames:
                f.unlink(missing_ok=True)
            frames = self._extract_periodic(video_path, output_dir)

        logger.info("Extracted %d representative frames from %s", len(frames), video_path.name)
        return sorted(frames)

    # ------------------------------------------------------------------
    # Scene-based extraction (PySceneDetect)
    # ------------------------------------------------------------------

    def _extract_by_scenes(self, video_path: Path, output_dir: Path) -> List[Path]:
        """
        Use PySceneDetect ContentDetector to find scene boundaries,
        then save one keyframe per scene.

        Returns an empty list (not an exception) if PySceneDetect is
        unavailable or detects no scenes.
        """
        try:
            from scenedetect import open_video, SceneManager  # type: ignore
            from scenedetect.detectors import ContentDetector  # type: ignore
        except ImportError:
            logger.warning("PySceneDetect not installed. Skipping scene detection.")
            return []

        try:
            video = open_video(str(video_path))
            scene_manager = SceneManager()
            scene_manager.add_detector(ContentDetector(threshold=27.0))
            scene_manager.detect_scenes(video, show_progress=False)
            scene_list = scene_manager.get_scene_list()
        except Exception as exc:
            logger.warning("PySceneDetect failed (%s). Falling back.", exc)
            return []

        if not scene_list:
            logger.info("No scene cuts detected (static shot or very slow pan).")
            return []

        logger.info("PySceneDetect found %d scenes.", len(scene_list))

        # Cap at MAX_FRAMES: if more scenes than MAX, subsample evenly
        if len(scene_list) > MAX_FRAMES:
            indices = np.linspace(0, len(scene_list) - 1, MAX_FRAMES, dtype=int)
            scene_list = [scene_list[i] for i in indices]

        # Extract one frame per scene (frame at the scene's midpoint)
        cap = cv2.VideoCapture(str(video_path))
        paths: List[Path] = []

        for idx, (start_time, end_time) in enumerate(scene_list):
            # Frame number at midpoint of the scene
            start_fn = start_time.get_frames()
            end_fn = end_time.get_frames()
            mid_fn = (start_fn + end_fn) // 2

            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_fn)
            ret, frame = cap.read()
            if not ret:
                continue

            out_path = output_dir / f"scene_{idx:04d}.jpg"
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            paths.append(out_path)

        cap.release()
        return paths

    # ------------------------------------------------------------------
    # Periodic fallback (OpenCV)
    # ------------------------------------------------------------------

    def _extract_periodic(self, video_path: Path, output_dir: Path) -> List[Path]:
        """
        Uniformly sample frames across the video duration.

        Targets MAX_FRAMES frames (or fewer if the video is very short).
        """
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30

        if total_frames <= 0:
            cap.release()
            logger.warning("Could not read frame count from %s. Returning empty list.", video_path)
            return []

        # Target one frame per second, capped between MIN and MAX
        duration_secs = total_frames / fps
        n_frames = max(MIN_FRAMES, min(MAX_FRAMES, math.ceil(duration_secs)))
        # Never request more frames than there are
        n_frames = min(n_frames, total_frames)

        frame_indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)
        paths: List[Path] = []

        for i, fn in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fn))
            ret, frame = cap.read()
            if not ret:
                continue

            out_path = output_dir / f"frame_{i:04d}.jpg"
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            paths.append(out_path)

        cap.release()
        logger.info("Periodic extraction: %d frames from %d total.", len(paths), total_frames)
        return paths