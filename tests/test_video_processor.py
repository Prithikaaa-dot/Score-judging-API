"""
Unit tests for Stage 1 – VideoProcessor.

Run with:
    pytest tests/test_video_processor.py -v
"""
from __future__ import annotations

import pytest

from app.services.video_processor import VideoProcessor


class TestVideoProcessor:
    """Tests that don't require a real network call."""

    def test_download_dir_created(self, tmp_path):
        proc = VideoProcessor(download_dir=str(tmp_path / "dl"))
        assert (tmp_path / "dl").exists()

    def test_resolution_score_helper(self):
        from app.services.quality_assessor import _resolution_score
        assert _resolution_score(1920, 1080) == 92.0
        assert _resolution_score(1280, 720)  == 80.0
        assert _resolution_score(640, 480)   == 60.0

    def test_ffprobe_returns_dict_on_missing_binary(self, tmp_path, monkeypatch):
        """If ffprobe isn't installed, _ffprobe should return {} gracefully."""
        import subprocess

        proc = VideoProcessor(download_dir=str(tmp_path))

        def raise_file_not_found(*args, **kwargs):
            raise FileNotFoundError("ffprobe not found")

        monkeypatch.setattr(subprocess, "run", raise_file_not_found)
        result = proc._ffprobe(tmp_path / "fake.mp4")
        assert result == {}

    def test_extract_audio_no_audio_stream(self, tmp_path, monkeypatch):
        """When MoviePy reports no audio, _extract_audio should return (None, warning)."""
        import types

        class FakeAudio:
            pass

        class FakeClip:
            audio = None
            def close(self): pass

        import moviepy.editor as mpe
        monkeypatch.setattr(mpe, "VideoFileClip", lambda *_: FakeClip())

        dummy = tmp_path / "no_audio.mp4"
        dummy.write_bytes(b"\x00" * 10)

        proc = VideoProcessor(download_dir=str(tmp_path))
        path, warning = proc._extract_audio(dummy)

        assert path is None
        assert warning is not None
        assert "No audio" in warning
