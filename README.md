# Video Evaluator – Phase 2: Video + Audio Quality

Evaluates video **and** audio quality using deterministic computer vision and
signal-processing models — **no LLM involved in the quality stage**.

## Architecture

```
POST /v1/video/evaluate
        │
        ▼
┌────────────────────┐
│  Stage 1           │  FFmpeg · OpenCV · MoviePy
│  VideoProcessor    │  Download → metadata → frames → audio WAV
└────────┬───────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌──────────┐  ┌──────────────────────────────┐
│ Stage 2a │  │ Stage 2b                     │
│  Video   │  │  Audio                       │
│ Quality  │  │  Silero VAD  (speech ratio)  │
│ OpenCV   │  │  SpeechBrain (MOS proxy)     │
│ MoviePy  │  │  PyAnnote   (diarization)    │
└────┬─────┘  └──────────┬───────────────────┘
     │                   │
     └─────────┬─────────┘
               ▼
        overall_quality
        (video 60% + audio 40%)
               │
               ▼
          JSON Response
```

## Quality Scores

### Video (OpenCV + MoviePy + FFmpeg)
| Score       | Method                              |
|-------------|-------------------------------------|
| resolution  | Tier lookup: 4K→100, 1080p→92, 720p→80, 480p→60 … |
| sharpness   | Laplacian variance per sampled frame |
| brightness  | Mean Y-channel luminance vs ideal (128) |
| stability   | Farneback optical-flow magnitude — low = stable |

### Audio (Silero + SpeechBrain + PyAnnote)
| Score         | Model       | Method                            |
|---------------|-------------|-----------------------------------|
| snr_db        | —           | WADA waveform SNR estimation      |
| noise_level   | —           | Bottom-10% frame energy           |
| speech_ratio  | Silero VAD  | Fraction of audio with speech     |
| mos_score     | SpeechBrain | Enhancement delta → MOS proxy     |
| num_speakers  | PyAnnote    | Speaker diarization count         |
| overlap_ratio | PyAnnote    | Fraction of overlapping speech    |
| audio_clarity | all above   | Weighted composite (0-100)        |

## Quick Start

### 1. Install system dependency (FFmpeg)
```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y ffmpeg

# macOS
brew install ffmpeg
```

### 2. Python environment
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Environment variables
Create a `.env` file:
```
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxx   # Required for PyAnnote (gated model)
DEVICE=cpu                               # or "cuda"
SAMPLE_FRAMES=30
LOG_LEVEL=INFO
```

> **Getting a HuggingFace token**
> 1. Create an account at https://huggingface.co
> 2. Accept the terms for `pyannote/speaker-diarization-3.1`
> 3. Generate a token at https://huggingface.co/settings/tokens

### 4. Start the server
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Call the API
```bash
curl -X POST http://localhost:8000/v1/video/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "video_url": "https://thirukkural-images.s3.ap-south-1.amazonaws.com/videos/video-1778897664450.webm",
    "evaluation_config": {
      "quality_weight": 30,
      "content_weight": 70
    }
  }'
```

## Request Body
```json
{
  "video_url": "https://thirukkural-images.s3.ap-south-1.amazonaws.com/videos/video-1778897664450.webm",
  "evaluation_config": {
    "quality_weight": 30,
    "content_weight": 70
  }
}
```

## Response Body
```json
{
  "status": "completed",
  "video_url": "https://thirukkural-images.s3.ap-south-1.amazonaws.com/videos/video-1778897664450.webm",
  "metadata": {
    "duration": 58.4,
    "fps": 30.0,
    "resolution": "1280x720",
    "codec": "VP80",
    "bitrate_kbps": 1356.2,
    "size_bytes": 9901234
  },
  "quality": {
    "resolution":      80.0,
    "brightness":      85.3,
    "sharpness":       76.4,
    "stability":       91.2,
    "audio_clarity":   86.0,
    "overall_quality": 88.0
  },
  "audio_detail": {
    "snr_db":        22.5,
    "noise_level":   0.0031,
    "speech_ratio":  0.823,
    "mos_score":     3.74,
    "num_speakers":  1,
    "overlap_ratio": 0.0
  },
  "warnings": []
}
```

## Run Tests
```bash
pytest tests/ -v
```

## Project Structure
```
video_evaluator/
├── app/
│   ├── main.py                        # FastAPI app entry point
│   ├── api/
│   │   └── routes/
│   │       └── evaluate.py            # POST /v1/video/evaluate
│   ├── services/
│   │   ├── video_processor.py         # Stage 1: download + extract
│   │   ├── quality_assessor.py        # Stage 2a: CV video scoring
│   │   └── audio_assessor.py          # Stage 2b: audio scoring (Silero/SpeechBrain/PyAnnote)
│   ├── models/
│   │   └── schemas.py                 # Pydantic request/response models
│   └── core/
│       ├── config.py                  # Settings (env vars)
│       └── logging.py                 # Structured logger
├── tests/
│   ├── test_quality_assessor.py       # Video quality unit tests
│   ├── test_audio_assessor.py         # Audio quality unit tests
│   └── test_video_processor.py        # Processor unit tests
├── requirements.txt
└── README.md
```

## Environment Variables

| Variable            | Default                             | Description                          |
|---------------------|-------------------------------------|--------------------------------------|
| `ENV`               | `development`                       | Environment name                     |
| `LOG_LEVEL`         | `INFO`                              | Logging verbosity                    |
| `DOWNLOAD_DIR`      | `<project_root>/downloads`          | Video cache directory                |
| `DEVICE`            | `cpu`                               | `cpu` or `cuda`                      |
| `SAMPLE_FRAMES`     | `30`                                | Frames sampled per video             |
| `HF_TOKEN`          | —                                   | HuggingFace token (PyAnnote)         |
| `SILERO_REPO`       | `snakers4/silero-vad`               | Torch Hub repo for Silero VAD        |
| `SPEECHBRAIN_MODEL` | `speechbrain/dns-enhancement`       | SpeechBrain model ID                 |
| `PYANNOTE_MODEL`    | `pyannote/speaker-diarization-3.1`  | PyAnnote model ID                    |
