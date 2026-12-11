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

# ---- hands-free conversation ------------------------------------------------------------------
# Which end-of-turn detector to use: "rules" (instant, offline) or "hybrid" (rules first, a small
# LLM call only when the rules cannot tell).
TURN_DETECTOR = os.getenv("TURN_DETECTOR", "hybrid").strip().lower()
TURN_MODEL = os.getenv("TURN_MODEL", "").strip()          # empty = use the main chat model
HOLD_SECONDS = float(os.getenv("HOLD_SECONDS", "2.0"))    # how long to wait for the rest of an unfinished sentence
MAX_HOLDS = int(os.getenv("MAX_HOLDS", "2"))              # how many times in a row we will wait
VAD_SILENCE_MS = int(os.getenv("VAD_SILENCE_MS", "400"))  # silence that ends a spoken chunk (browser side)
BARGE_IN_MS = int(os.getenv("BARGE_IN_MS", "250"))        # speech needed to interrupt the agent (browser side)
STREAMING_LLM = os.getenv("STREAMING_LLM", "true").strip().lower() not in {"0", "false", "no"}

# Debug aid: folder where every chunk of speech the server receives is saved as a WAV file next to what was
# understood (transcripts.jsonl). Empty = off. Listen to these when the assistant mishears you.
AUDIO_DUMP_DIR = os.getenv("AUDIO_DUMP_DIR", "").strip()
