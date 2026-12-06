"""Speech and voice-server settings (read from .env / the environment)."""
import os
from pathlib import Path

from app import config  # noqa: F401  (importing config loads .env first)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

STT_MODEL = os.getenv("STT_MODEL", "whisper-large-v3-turbo")
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "en")  # ISO-639-1; telling Whisper the language helps accuracy and speed

TTS_VOICE = os.getenv("TTS_VOICE", "en_US-lessac-medium")
VOICES_DIR = Path(os.getenv("VOICES_DIR", PROJECT_ROOT / "data" / "voices"))

# One JSON line per voice request (timings etc.). scripts/voice_latency_report.py reads it.
VOICE_LOG_PATH = Path(os.getenv("VOICE_LOG_PATH", PROJECT_ROOT / "evaluation" / "results" / "voice_requests.jsonl"))

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # a spoken question is a few hundred KB; anything bigger is a mistake
