"""Speech-to-text through Groq's hosted Whisper."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from groq import Groq

from app import config
from app.database import get_connection
from app.speech import settings

logger = logging.getLogger(__name__)

NO_SPEECH_THRESHOLD = 0.8   # Whisper's own "this segment is not speech" probability
VOCABULARY_MAX_CHARS = 600  # Groq limits the prompt to 224 tokens


@dataclass
class Transcript:
    text: str
    latency_ms: float


def build_vocabulary_prompt(db_path: str | Path | None = None) -> str:
    """A short prompt listing brand and product names so Whisper spells them correctly."""
    conn = get_connection(db_path or config.DB_PATH)
    try:
        rows = conn.execute("SELECT DISTINCT brand, name FROM products ORDER BY brand, name").fetchall()
    finally:
        conn.close()

    terms: list[str] = []
    for row in rows:
        for term in (row["brand"], row["name"]):
            if term not in terms:
                terms.append(term)

    prompt = "A customer asks a supermarket assistant about products. Names: "
    for term in terms:
        candidate = prompt + term + ", "
        if len(candidate) > VOCABULARY_MAX_CHARS:
            break
        prompt = candidate
    return prompt.rstrip(", ") + "."


def _segment_value(segment, key: str):
    return segment.get(key) if isinstance(segment, dict) else getattr(segment, key, None)


def _is_silence(response) -> bool:
    segments = getattr(response, "segments", None) or []
    probabilities = [
        p for p in (_segment_value(s, "no_speech_prob") for s in segments) if isinstance(p, (int, float))
    ]
    return bool(probabilities) and min(probabilities) > NO_SPEECH_THRESHOLD


class GroqWhisperSTT:
    def __init__(self, client=None, model: str | None = None, language: str | None = None, prompt: str | None = None):
        if client is None:
            if not config.GROQ_API_KEY:
                raise RuntimeError("Speech-to-text uses Groq: set GROQ_API_KEY in .env.")
            client = Groq(api_key=config.GROQ_API_KEY, max_retries=config.GROQ_MAX_RETRIES)
        self.client = client
        self.model = model or settings.STT_MODEL
        self.language = language or settings.STT_LANGUAGE
        self.prompt = prompt

    def transcribe(self, audio: bytes, filename: str = "recording.webm") -> Transcript:
        started = perf_counter()
        options = {
            "file": (filename, audio),
            "model": self.model,
            "language": self.language,
            "response_format": "verbose_json",  # includes per-segment no_speech_prob
            "temperature": 0.0,
        }
        if self.prompt:
            options["prompt"] = self.prompt
        response = self.client.audio.transcriptions.create(**options)
        latency_ms = (perf_counter() - started) * 1000

        text = (getattr(response, "text", "") or "").strip()
        if text and _is_silence(response):
            logger.info("Dropping transcript %r: Whisper marked it as non-speech", text)
            text = ""
        return Transcript(text=text, latency_ms=latency_ms)
