"""
Audio Quality Assessor
========================
Measures audio quality using three models — no LLM involved.

Models
------
Silero VAD      – Voice Activity Detection → speech ratio + silence ratio
SpeechBrain     – DNSMOS-style MOS prediction (Mean Opinion Score proxy)
PyAnnote        – Speaker diarization → speaker count + overlap ratio

Metrics computed
----------------
snr_db          – Signal-to-Noise Ratio (waveform-based WADA approximation)
noise_level     – Mean energy of non-speech frames (lower = cleaner)
speech_clarity  – Composite 0-100 derived from MOS, SNR, speech ratio, overlap
audio_clarity   – Final rounded score reported in the API response (0-100)
"""
from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchaudio

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class AudioScores:
    snr_db: float = 0.0            # Estimated SNR in decibels
    noise_level: float = 0.0       # Mean non-speech frame energy (0-1 normalised)
    speech_ratio: float = 0.0      # Fraction of audio that contains speech (Silero)
    mos_score: float = 0.0         # Mean Opinion Score proxy 1-5 (SpeechBrain)
    num_speakers: int = 0          # Detected speakers (PyAnnote)
    overlap_ratio: float = 0.0     # Fraction of overlapping speech (PyAnnote)
    audio_clarity: float = 0.0     # Final composite score 0-100


# ---------------------------------------------------------------------------
# Score weights for composite audio_clarity
# ---------------------------------------------------------------------------

AUDIO_WEIGHTS = {
    "mos":          0.35,   # perceptual quality
    "snr":          0.30,   # signal cleanliness
    "speech_ratio": 0.20,   # how much of the clip is usable speech
    "overlap":      0.15,   # penalise heavy cross-talk
}

SNR_CAP   = 40.0   # dB — above this = perfect SNR score
SNR_FLOOR = 0.0    # dB — below this = zero SNR score


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(max(lo, min(hi, v)))


def _norm(value: float, lo: float, hi: float) -> float:
    return float(np.clip((value - lo) / max(hi - lo, 1e-9), 0.0, 1.0))


# ---------------------------------------------------------------------------
# SNR estimation (no external model needed)
# ---------------------------------------------------------------------------

def _estimate_snr(waveform: torch.Tensor, sample_rate: int) -> tuple[float, float]:
    """
    Estimate SNR using the WADA (Waveform Amplitude Distribution Analysis)
    approximation:
      - Split waveform into 20 ms frames
      - Signal energy  = 90th-percentile frame energy
      - Noise energy   = 10th-percentile frame energy
      - SNR = 10 * log10(signal / noise)

    Returns
    -------
    (snr_db, noise_level)
        snr_db      – estimated SNR in dB
        noise_level – normalised mean noise energy (0-1)
    """
    mono = waveform.mean(dim=0) if waveform.dim() > 1 else waveform.squeeze()
    frame_len = max(int(sample_rate * 0.02), 1)   # 20 ms
    hop       = frame_len // 2

    # Unfold into overlapping frames
    frames = mono.unfold(0, frame_len, hop)           # (n_frames, frame_len)
    energies = (frames ** 2).mean(dim=1).numpy()      # (n_frames,)

    n = len(energies)
    if n == 0:
        return 0.0, 0.0

    signal_energy = float(np.percentile(energies, 90))
    noise_energy  = float(np.percentile(energies, 10))

    if noise_energy < 1e-10:
        snr_db = 60.0
    else:
        snr_db = float(10 * np.log10(signal_energy / max(noise_energy, 1e-10)))
        snr_db = float(np.clip(snr_db, -10, 80))

    # Noise level: mean of bottom-10% frame energies, normalised to [0,1]
    bottom_idx    = max(1, int(n * 0.10))
    sorted_e      = np.sort(energies)
    noise_mean    = float(sorted_e[:bottom_idx].mean())
    noise_level   = float(np.clip(noise_mean * 100, 0.0, 1.0))   # rough normalisation

    return round(snr_db, 2), round(noise_level, 4)


# ---------------------------------------------------------------------------
# Main assessor class
# ---------------------------------------------------------------------------

class AudioAssessor:
    """
    Runs audio quality analysis using Silero VAD, SpeechBrain, and PyAnnote.

    Parameters
    ----------
    silero_repo : str
        Torch Hub repo string for Silero VAD.
    speechbrain_model : str
        HuggingFace model ID for SpeechBrain DNSMOS/enhancement model.
    pyannote_model : str
        HuggingFace model ID for PyAnnote speaker diarization.
    hf_token : str | None
        HuggingFace auth token (required for gated PyAnnote model).
    device : str
        "cuda" or "cpu".
    """

    def __init__(
        self,
        silero_repo: str = "snakers4/silero-vad",
        speechbrain_model: str = "speechbrain/dns-enhancement",
        pyannote_model: str = "pyannote/speaker-diarization-3.1",
        hf_token: Optional[str] = None,
        device: str = "cpu",
    ):
        self.device           = device
        self._silero_repo     = silero_repo
        self._sb_model_name   = speechbrain_model
        self._pyannote_model  = pyannote_model
        self._hf_token        = hf_token or os.environ.get("HF_TOKEN")

        # Lazy-loaded — only instantiated on first call
        self._silero_model  = None
        self._silero_utils  = None
        self._mos_model     = None
        self._diarizer      = None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def assess(self, audio_path: str | Path) -> AudioScores:
        """
        Run full audio quality assessment on a WAV file.

        Parameters
        ----------
        audio_path : str | Path
            Path to a 16 kHz mono WAV file (produced by VideoProcessor Stage 1).

        Returns
        -------
        AudioScores
        """
        audio_path = Path(audio_path)
        scores = AudioScores()

        if not audio_path.exists():
            logger.error("Audio file not found: %s", audio_path)
            return scores

        # Load waveform
        waveform, sample_rate = self._load_waveform(audio_path)
        if waveform is None:
            return scores

        logger.info(
            "Audio loaded | sr=%d | duration=%.1fs | channels=%d",
            sample_rate, waveform.shape[-1] / sample_rate, waveform.shape[0],
        )

        # 1. SNR + noise level (no external model)
        scores.snr_db, scores.noise_level = _estimate_snr(waveform, sample_rate)
        logger.info("SNR=%.1f dB | noise_level=%.4f", scores.snr_db, scores.noise_level)

        # 2. Speech ratio via Silero VAD
        scores.speech_ratio = self._run_silero(waveform, sample_rate)
        logger.info("Speech ratio=%.3f", scores.speech_ratio)

        # 3. MOS proxy via SpeechBrain
        scores.mos_score = self._run_speechbrain(audio_path, waveform, sample_rate)
        logger.info("MOS score=%.3f", scores.mos_score)

        # 4. Speaker count + overlap via PyAnnote
        scores.num_speakers, scores.overlap_ratio = self._run_pyannote(audio_path)
        logger.info("Speakers=%d | overlap=%.3f", scores.num_speakers, scores.overlap_ratio)

        # 5. Composite audio_clarity score
        scores.audio_clarity = self._composite_score(scores)
        logger.info("Audio clarity score=%.1f", scores.audio_clarity)

        return scores

    # ------------------------------------------------------------------
    # Composite scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _composite_score(s: AudioScores) -> float:
        mos_norm      = _norm(s.mos_score, 1.0, 5.0)           # 1-5 → 0-1
        snr_norm      = _norm(s.snr_db, SNR_FLOOR, SNR_CAP)    # dB  → 0-1
        overlap_score = 1.0 - float(np.clip(s.overlap_ratio, 0, 1))  # lower overlap = better

        raw = (
            AUDIO_WEIGHTS["mos"]          * mos_norm
            + AUDIO_WEIGHTS["snr"]          * snr_norm
            + AUDIO_WEIGHTS["speech_ratio"] * float(np.clip(s.speech_ratio, 0, 1))
            + AUDIO_WEIGHTS["overlap"]      * overlap_score
        )
        return round(_clamp(raw * 100), 1)

    # ------------------------------------------------------------------
    # Waveform loader
    # ------------------------------------------------------------------

    def _load_waveform(self, path: Path):
        try:
            waveform, sr = torchaudio.load(str(path))
            return waveform.to(self.device), sr
        except Exception as exc:
            logger.error("torchaudio failed to load %s: %s", path, exc)
            return None, 0

    # ------------------------------------------------------------------
    # Silero VAD – speech ratio
    # ------------------------------------------------------------------

    def _load_silero(self):
        if self._silero_model is not None:
            return
        try:
            model, utils = torch.hub.load(
                repo_or_dir=self._silero_repo,
                model="silero_vad",
                force_reload=False,
                onnx=False,
            )
            self._silero_model = model.to("cpu")   # Silero runs on CPU
            self._silero_utils = utils
            logger.info("Silero VAD loaded from %s", self._silero_repo)
        except Exception as exc:
            logger.error("Failed to load Silero VAD: %s", exc)

    def _run_silero(self, waveform: torch.Tensor, sample_rate: int) -> float:
        """Return fraction of audio classified as speech (0.0 – 1.0)."""
        self._load_silero()
        if self._silero_model is None:
            logger.warning("Silero VAD unavailable; defaulting speech_ratio=0")
            return 0.0

        try:
            (get_speech_timestamps, *_) = self._silero_utils

            # Silero requires mono 16 kHz on CPU
            mono = waveform.mean(dim=0) if waveform.dim() > 1 else waveform.squeeze()
            mono = mono.to("cpu")
            if sample_rate != 16000:
                mono = torchaudio.functional.resample(mono, sample_rate, 16000)
                sample_rate = 16000

            timestamps = get_speech_timestamps(
                mono,
                self._silero_model,
                sampling_rate=sample_rate,
                return_seconds=True,
            )
            total_speech = sum(t["end"] - t["start"] for t in timestamps)
            total_dur    = mono.shape[-1] / sample_rate
            return round(float(total_speech / max(total_dur, 1e-6)), 4)

        except Exception as exc:
            logger.warning("Silero VAD inference failed: %s", exc)
            return 0.0

    # ------------------------------------------------------------------
    # SpeechBrain – MOS proxy
    # ------------------------------------------------------------------

    def _load_speechbrain(self):
        if self._mos_model is not None:
            return
        try:
            from speechbrain.pretrained import SpectralMaskEnhancement
            self._mos_model = SpectralMaskEnhancement.from_hparams(
                source=self._sb_model_name,
                run_opts={"device": self.device},
            )
            logger.info("SpeechBrain model loaded: %s", self._sb_model_name)
        except Exception as exc:
            logger.error("Failed to load SpeechBrain model: %s", exc)
            self._mos_model = None

    def _run_speechbrain(
        self, audio_path: Path, waveform: torch.Tensor, sample_rate: int
    ) -> float:
        """
        Return a MOS-proxy score (1.0 – 5.0).
        Uses enhancement delta as a quality signal; falls back to SNR mapping.
        """
        self._load_speechbrain()
        if self._mos_model is not None:
            try:
                enhanced = self._mos_model.enhance_batch(
                    waveform, lengths=torch.tensor([1.0])
                )
                orig_e     = float((waveform ** 2).mean())
                enhanced_e = float((enhanced ** 2).mean())
                delta      = (enhanced_e - orig_e) / max(orig_e, 1e-9)
                mos_proxy  = float(np.clip(3.0 + delta * 2.0, 1.0, 5.0))
                return round(mos_proxy, 3)
            except Exception as exc:
                logger.warning("SpeechBrain inference failed: %s", exc)

        # Fallback: ITU-T P.800 rough SNR → MOS mapping
        snr, _ = _estimate_snr(waveform, sample_rate)
        return round(float(np.clip(1.0 + snr / 10.0, 1.0, 5.0)), 3)

    # ------------------------------------------------------------------
    # PyAnnote – speaker diarization
    # ------------------------------------------------------------------

    def _load_pyannote(self):
        if self._diarizer is not None:
            return
        try:
            from pyannote.audio import Pipeline
            self._diarizer = Pipeline.from_pretrained(
                self._pyannote_model,
                use_auth_token=self._hf_token,
            )
            self._diarizer.to(torch.device(self.device))
            logger.info("PyAnnote diarizer loaded: %s", self._pyannote_model)
        except Exception as exc:
            logger.error("Failed to load PyAnnote pipeline: %s", exc)
            self._diarizer = None

    def _run_pyannote(self, audio_path: Path) -> tuple[int, float]:
        """
        Return (num_speakers, overlap_ratio).

        overlap_ratio – fraction of total active speech where ≥2 speakers
                        are talking simultaneously.
        """
        self._load_pyannote()
        if self._diarizer is None:
            logger.warning("PyAnnote unavailable; defaulting speakers=0, overlap=0")
            return 0, 0.0

        try:
            diarization = self._diarizer(str(audio_path))

            speakers: set[str] = set()
            timeline: dict[str, list[tuple[float, float]]] = {}
            total_dur = 0.0

            for turn, _, speaker in diarization.itertracks(yield_label=True):
                speakers.add(speaker)
                timeline.setdefault(speaker, []).append((turn.start, turn.end))
                total_dur += turn.end - turn.start

            overlap_dur = 0.0
            if len(speakers) > 1:
                all_segs = sorted(
                    [seg for segs in timeline.values() for seg in segs],
                    key=lambda x: x[0],
                )
                max_end = -1.0
                for start, end in all_segs:
                    if start < max_end:
                        overlap_dur += min(end, max_end) - start
                    max_end = max(max_end, end)

            overlap_ratio = float(overlap_dur / max(total_dur, 1e-6))
            return len(speakers), round(overlap_ratio, 4)

        except Exception as exc:
            logger.warning("PyAnnote diarization failed: %s", exc)
            return 0, 0.0

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def to_dict(scores: AudioScores) -> dict:
        return {
            "snr_db":        round(scores.snr_db, 1),
            "noise_level":   round(scores.noise_level, 4),
            "speech_ratio":  round(scores.speech_ratio, 3),
            "mos_score":     round(scores.mos_score, 3),
            "num_speakers":  scores.num_speakers,
            "overlap_ratio": round(scores.overlap_ratio, 4),
            "audio_clarity": scores.audio_clarity,
        }
