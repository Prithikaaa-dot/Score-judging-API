"""
transcriber.py
--------------
Stage 3a – Speech-to-text using Faster-Whisper Large-V3-Turbo.

Transcribes the extracted WAV audio and returns a plain-text transcript.
Faster-Whisper is a CTranslate2-based reimplementation of OpenAI Whisper —
same accuracy, significantly lower memory and latency.

Model: "large-v3-turbo"
  - Same accuracy as large-v3 for most languages (including Tamil).
  - ~8x faster than large-v3 due to a reduced decoder.
  - Requires ~3 GB VRAM on GPU, ~6 GB RAM on CPU.
  - Controlled via WHISPER_MODEL in settings (default: "large-v3-turbo").
"""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class Transcriber:
    """
    Wraps Faster-Whisper for audio transcription.

    Lazy-loads the model on first use to avoid startup cost when the
    service is imported but not yet called.
    """

    def __init__(self, model_size: str = "large-v3-turbo", device: str = "cpu"):
        """
        Parameters
        ----------
        model_size : str
            Faster-Whisper model identifier.
            Default is "large-v3-turbo" — best accuracy/speed tradeoff.
            Other options: "large-v3", "medium", "small", "base", "tiny".
        device : str
            "cpu" or "cuda". Use "cuda" if a GPU is available.
            On CPU, large-v3-turbo runs with int8 quantization.
        """
        self.model_size = model_size
        self.device = device
        self._model = None  # lazy-loaded

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transcribe(self, audio_path) -> str:
        """
        Transcribe the given audio file to text.

        Parameters
        ----------
        audio_path : Path
            Path to a WAV file (16 kHz mono, as produced by VideoProcessor).

        Returns
        -------
        str
            Full transcript as a single string with segments joined by spaces.
            Returns an empty string if the audio contains no speech.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            logger.warning("Audio file not found: %s. Returning empty transcript.", audio_path)
            return ""

        model = self._get_model()
        logger.info("Transcribing audio: %s (model=%s)", audio_path.name, self.model_size)

        try:
            segments, info = model.transcribe(
                str(audio_path),
                beam_size=5,
                word_timestamps=False,
                vad_filter=True,            # skip non-speech segments
                vad_parameters=dict(
                    min_silence_duration_ms=500,
                ),
            )
            text_parts = [seg.text.strip() for seg in segments if seg.text.strip()]
            transcript = " ".join(text_parts)

            logger.info(
                "Transcription complete | lang=%s | prob=%.2f | chars=%d",
                info.language,
                info.language_probability,
                len(transcript),
            )
            print("\n===== TRANSCRIPT =====")
            print(transcript)
            print("======================\n")
            return transcript

        except Exception as exc:
            logger.error("Transcription failed: %s", exc, exc_info=True)
            return ""

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_model(self):
        """Lazy-load the Faster-Whisper model."""
        if self._model is None:
            try:
                from faster_whisper import WhisperModel  # type: ignore

                logger.info(
                    "Loading Faster-Whisper model '%s' on device '%s'...",
                    self.model_size,
                    self.device,
                )
                # int8 quantization: works on both CPU and GPU.
                # For GPU with float16 support, use compute_type="float16" for speed.
                compute_type = "float16" if self.device == "cuda" else "int8"
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=compute_type,
                )
                logger.info("Faster-Whisper model '%s' loaded.", self.model_size)
            except ImportError as exc:
                raise RuntimeError(
                    "faster-whisper is not installed. "
                    "Run: pip install faster-whisper"
                ) from exc
        return self._model
