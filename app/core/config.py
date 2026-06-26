"""
Application-wide settings loaded from environment variables / .env file.
"""
from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── General ────────────────────────────────────────────────────────
    ENV:       str = Field(default="development", env="ENV")
    LOG_LEVEL: str = Field(default="INFO",        env="LOG_LEVEL")

    # ── Storage ────────────────────────────────────────────────────────
    DOWNLOAD_DIR: str = Field(
        default=str(Path(__file__).resolve().parents[3] / "downloads"),
        env="DOWNLOAD_DIR",
    )

    # ── Device ─────────────────────────────────────────────────────────
    DEVICE: str = Field(default="cpu", env="DEVICE")

    # ── Video sampling (Stage 2) ────────────────────────────────────────
    SAMPLE_FRAMES: int = Field(default=30, env="SAMPLE_FRAMES")

    # ── Whisper (Stage 3a) ──────────────────────────────────────────────
    # Changed from "base" to "large-v3-turbo" for production accuracy.
    # large-v3-turbo: same accuracy as large-v3, ~8x faster decoder.
    # To override: set WHISPER_MODEL=base in .env for faster dev testing.
    WHISPER_MODEL: str = Field(default="large-v3-turbo", env="WHISPER_MODEL")

    # ── Frame extraction (Stage 3b) ─────────────────────────────────────
    MAX_CONTENT_FRAMES: int = Field(default=15, env="MAX_CONTENT_FRAMES")

    # ── LLM / Content evaluation (Stage 3c) ─────────────────────────────
    #OPENAI_API_KEY: str = Field(default="", env="OPENAI_API_KEY")
    # LLM Configuration
    LLM_PROVIDER: str = Field(default="gemini", env="LLM_PROVIDER")

    OPENAI_API_KEY: str = Field(default="", env="OPENAI_API_KEY")
    GEMINI_API_KEY: str = Field(default="", env="GEMINI_API_KEY")
    ANTHROPIC_API_KEY: str = Field(default="", env="ANTHROPIC_API_KEY")
    # ── Multi-judge (Stage 4) ────────────────────────────────────────────
    NUM_JUDGES: int = Field(default=3, env="NUM_JUDGES")

    class Config:
        env_file          = ".env"
        env_file_encoding = "utf-8"
        case_sensitive    = True


settings = Settings()

print("================================")
print("LLM_PROVIDER =", settings.LLM_PROVIDER)
print("================================")

# Ensure download directory exists at import time
Path(settings.DOWNLOAD_DIR).mkdir(parents=True, exist_ok=True)
