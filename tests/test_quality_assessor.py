"""
Unit tests for Stage 2 – QualityAssessor.

Run with:
    pytest tests/test_quality_assessor.py -v
"""
from __future__ import annotations

import numpy as np
import pytest

from app.services.quality_assessor import (
    BLUR_THRESHOLD,
    FLOW_CAP,
    QualityAssessor,
    QualityScores,
    _brightness_score,
    _resolution_score,
    _sharpness_score,
    _stability_score,
)


# ---------------------------------------------------------------------------
# Unit tests for individual scoring functions
# ---------------------------------------------------------------------------

class TestResolutionScore:
    def test_1080p(self):
        assert _resolution_score(1920, 1080) == 92.0

    def test_720p(self):
        assert _resolution_score(1280, 720) == 80.0

    def test_480p(self):
        assert _resolution_score(854, 480) == 60.0

    def test_4k(self):
        assert _resolution_score(3840, 2160) == 100.0

    def test_very_low(self):
        assert _resolution_score(320, 240) == 30.0

    def test_exact_boundary_720p(self):
        # Exactly 1280x720 should hit the 720p tier
        assert _resolution_score(1280, 720) == 80.0


class TestBrightnessScore:
    def test_ideal(self):
        # Mean luminance exactly at ideal → score 100
        assert _brightness_score(128.0) == pytest.approx(100.0)

    def test_too_dark(self):
        # Mean luminance = 0 → max deviation → score 0
        assert _brightness_score(0.0) == pytest.approx(0.0, abs=5.0)

    def test_overexposed(self):
        assert _brightness_score(255.0) == pytest.approx(0.0, abs=5.0)

    def test_slightly_dark(self):
        score = _brightness_score(80.0)
        assert 40.0 < score < 90.0

    def test_bounds(self):
        for val in [0, 64, 128, 192, 255]:
            assert 0.0 <= _brightness_score(val) <= 100.0


class TestSharpnessScore:
    def test_very_sharp(self):
        assert _sharpness_score(600.0) == pytest.approx(100.0)

    def test_blurry(self):
        assert _sharpness_score(0.0) == pytest.approx(0.0)

    def test_moderate(self):
        score = _sharpness_score(300.0)
        assert 45.0 < score < 55.0

    def test_above_cap(self):
        # Values above the cap should be clamped to 100
        assert _sharpness_score(1000.0) == pytest.approx(100.0)


class TestStabilityScore:
    def test_perfectly_stable(self):
        assert _stability_score(0.0) == pytest.approx(100.0)

    def test_very_shaky(self):
        assert _stability_score(FLOW_CAP) == pytest.approx(0.0)

    def test_moderate_shake(self):
        score = _stability_score(FLOW_CAP / 2)
        assert 45.0 < score < 55.0

    def test_above_cap_clamped(self):
        assert _stability_score(FLOW_CAP * 2) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Integration-style test with a synthetic video (no real file needed)
# ---------------------------------------------------------------------------

class TestQualityAssessor:
    """
    Tests that QualityAssessor raises the right errors and returns
    a correctly structured QualityScores object when given a real video.
    These tests mock the OpenCV video capture so no file is needed.
    """

    def test_file_not_found_raises(self, tmp_path):
        assessor = QualityAssessor()
        with pytest.raises(FileNotFoundError):
            assessor.assess(tmp_path / "nonexistent.mp4", metadata={})

    def test_scores_in_range(self, tmp_path, monkeypatch):
        """Patch cv2.VideoCapture to return synthetic frames."""
        import cv2

        class FakeCap:
            _frame_idx = 0
            _total = 60

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return self._total
                if prop == cv2.CAP_PROP_FOURCC:
                    return 0
                return 0.0

            def set(self, prop, value):
                self._frame_idx = int(value)

            def read(self):
                # Return a synthetic 320×180 grey frame
                frame = np.full((180, 320, 3), 128, dtype=np.uint8)
                # Add some texture so Laplacian isn't exactly 0
                frame[::10, ::10] = 255
                return True, frame

            def release(self):
                pass

        monkeypatch.setattr(cv2, "VideoCapture", lambda *_: FakeCap())

        # Create a dummy file so exists() passes
        dummy = tmp_path / "dummy.mp4"
        dummy.write_bytes(b"\x00" * 100)

        assessor = QualityAssessor(sample_frames=5, stability_pairs=3)
        scores = assessor.assess(dummy, metadata={"width": 1920, "height": 1080})

        assert isinstance(scores, QualityScores)
        assert 0.0 <= scores.resolution     <= 100.0
        assert 0.0 <= scores.brightness     <= 100.0
        assert 0.0 <= scores.sharpness      <= 100.0
        assert 0.0 <= scores.stability      <= 100.0
        assert 0.0 <= scores.overall_quality <= 100.0

    def test_to_dict_keys(self):
        scores = QualityScores(
            resolution=92.0, brightness=88.0,
            sharpness=75.0, stability=90.0, overall_quality=86.5,
        )
        d = QualityAssessor.to_dict(scores)
        assert set(d.keys()) == {"resolution", "brightness", "sharpness", "stability", "overall_quality"}
        for v in d.values():
            assert isinstance(v, float)
