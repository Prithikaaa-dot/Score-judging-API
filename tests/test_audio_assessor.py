"""
Unit tests for AudioAssessor (Stage 2b – audio quality).

Run with:
    pytest tests/test_audio_assessor.py -v
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from app.services.audio_assessor import (
    AUDIO_WEIGHTS,
    SNR_CAP,
    SNR_FLOOR,
    AudioAssessor,
    AudioScores,
    _estimate_snr,
    _norm,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sine_wave(freq: float = 440.0, sr: int = 16000, duration: float = 2.0) -> torch.Tensor:
    """Generate a clean sine-wave tensor (1 × N)."""
    t = torch.linspace(0, duration, int(sr * duration))
    return (0.5 * torch.sin(2 * math.pi * freq * t)).unsqueeze(0)


def _noisy_wave(snr_target_db: float = 5.0, sr: int = 16000) -> torch.Tensor:
    """Generate a sine wave mixed with white noise at a target SNR."""
    signal = _sine_wave(sr=sr)
    signal_power = (signal ** 2).mean().item()
    noise_power  = signal_power / (10 ** (snr_target_db / 10))
    noise        = torch.randn_like(signal) * math.sqrt(noise_power)
    return signal + noise


# ---------------------------------------------------------------------------
# _norm helper
# ---------------------------------------------------------------------------

class TestNorm:
    def test_midpoint(self):
        assert _norm(5.0, 0.0, 10.0) == pytest.approx(0.5)

    def test_lo(self):
        assert _norm(0.0, 0.0, 10.0) == pytest.approx(0.0)

    def test_hi(self):
        assert _norm(10.0, 0.0, 10.0) == pytest.approx(1.0)

    def test_clamp_above(self):
        assert _norm(15.0, 0.0, 10.0) == pytest.approx(1.0)

    def test_clamp_below(self):
        assert _norm(-5.0, 0.0, 10.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# SNR estimation
# ---------------------------------------------------------------------------

class TestEstimateSNR:
    def test_clean_signal_high_snr(self):
        waveform = _sine_wave()
        snr, noise_level = _estimate_snr(waveform, 16000)
        assert snr > 10.0, f"Expected SNR > 10 dB for clean signal, got {snr}"

    def test_noisy_signal_low_snr(self):
        waveform = _noisy_wave(snr_target_db=3.0)
        snr, noise_level = _estimate_snr(waveform, 16000)
        # Should detect relatively low SNR (not necessarily exact but meaningfully low)
        assert snr < 30.0

    def test_silent_audio_returns_high_snr(self):
        silence = torch.zeros(1, 16000)
        snr, noise_level = _estimate_snr(silence, 16000)
        # All-zero → noise_energy < 1e-10 → returns 60.0
        assert snr == pytest.approx(60.0)

    def test_noise_level_in_range(self):
        waveform = _sine_wave()
        _, noise_level = _estimate_snr(waveform, 16000)
        assert 0.0 <= noise_level <= 1.0

    def test_returns_tuple_of_floats(self):
        waveform = _sine_wave()
        result = _estimate_snr(waveform, 16000)
        assert isinstance(result, tuple) and len(result) == 2
        assert all(isinstance(v, float) for v in result)


# ---------------------------------------------------------------------------
# AudioScores dataclass
# ---------------------------------------------------------------------------

class TestAudioScores:
    def test_defaults_are_zero(self):
        s = AudioScores()
        assert s.snr_db        == 0.0
        assert s.noise_level   == 0.0
        assert s.speech_ratio  == 0.0
        assert s.mos_score     == 0.0
        assert s.num_speakers  == 0
        assert s.overlap_ratio == 0.0
        assert s.audio_clarity == 0.0


# ---------------------------------------------------------------------------
# Composite scoring (_composite_score)
# ---------------------------------------------------------------------------

class TestCompositeScore:
    def _make_scores(self, mos=4.5, snr=35.0, speech=0.85, overlap=0.02) -> AudioScores:
        return AudioScores(
            mos_score=mos,
            snr_db=snr,
            speech_ratio=speech,
            overlap_ratio=overlap,
        )

    def test_high_quality_audio_scores_high(self):
        scores = self._make_scores(mos=4.8, snr=38.0, speech=0.90, overlap=0.01)
        result = AudioAssessor._composite_score(scores)
        assert result > 75.0, f"Expected >75 for high-quality audio, got {result}"

    def test_low_quality_audio_scores_low(self):
        scores = self._make_scores(mos=1.2, snr=2.0, speech=0.10, overlap=0.60)
        result = AudioAssessor._composite_score(scores)
        assert result < 40.0, f"Expected <40 for low-quality audio, got {result}"

    def test_output_in_range(self):
        for mos in [1.0, 3.0, 5.0]:
            for snr in [0.0, 20.0, 40.0]:
                scores = self._make_scores(mos=mos, snr=snr, speech=0.7, overlap=0.1)
                result = AudioAssessor._composite_score(scores)
                assert 0.0 <= result <= 100.0, f"Out of range: {result}"

    def test_perfect_audio_approaches_100(self):
        scores = AudioScores(
            mos_score=5.0, snr_db=40.0,
            speech_ratio=1.0, overlap_ratio=0.0,
        )
        result = AudioAssessor._composite_score(scores)
        assert result >= 95.0

    def test_worst_audio_approaches_0(self):
        scores = AudioScores(
            mos_score=1.0, snr_db=0.0,
            speech_ratio=0.0, overlap_ratio=1.0,
        )
        result = AudioAssessor._composite_score(scores)
        assert result <= 10.0


# ---------------------------------------------------------------------------
# to_dict helper
# ---------------------------------------------------------------------------

class TestToDict:
    def test_all_keys_present(self):
        scores = AudioScores(
            snr_db=22.5, noise_level=0.003, speech_ratio=0.78,
            mos_score=3.4, num_speakers=2, overlap_ratio=0.05,
            audio_clarity=71.3,
        )
        d = AudioAssessor.to_dict(scores)
        expected_keys = {
            "snr_db", "noise_level", "speech_ratio",
            "mos_score", "num_speakers", "overlap_ratio", "audio_clarity",
        }
        assert set(d.keys()) == expected_keys

    def test_values_are_numeric(self):
        scores = AudioScores(audio_clarity=80.0, mos_score=4.0, snr_db=25.0)
        d = AudioAssessor.to_dict(scores)
        for k, v in d.items():
            assert isinstance(v, (int, float)), f"Key {k} has non-numeric value {v}"


# ---------------------------------------------------------------------------
# AudioAssessor.assess() – file-not-found path
# ---------------------------------------------------------------------------

class TestAudioAssessorAssess:
    def test_missing_file_returns_zero_scores(self, tmp_path):
        assessor = AudioAssessor()
        result = assessor.assess(tmp_path / "nonexistent.wav")
        assert isinstance(result, AudioScores)
        assert result.audio_clarity == 0.0

    def test_assess_with_real_wav(self, tmp_path):
        """
        Writes a real 16 kHz mono WAV with a sine wave and runs the full
        assess() pipeline.  Models are NOT loaded (no internet access in CI),
        so only the SNR path is exercised; we just verify the contract.
        """
        import torchaudio

        wav_path = tmp_path / "test.wav"
        waveform = _sine_wave(sr=16000, duration=3.0)
        torchaudio.save(str(wav_path), waveform, 16000)

        assessor = AudioAssessor()
        result = assessor.assess(wav_path)

        # SNR should be populated from the waveform-based estimator
        assert result.snr_db > 0.0
        # Noise level in [0, 1]
        assert 0.0 <= result.noise_level <= 1.0
        # audio_clarity should be a valid score
        assert 0.0 <= result.audio_clarity <= 100.0
