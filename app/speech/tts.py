"""Text-to-speech with Piper, running locally (no API, no rate limits)."""
from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from app.speech import settings

try:  # piper-tts renamed its package; support both names
    from piper_tts import PiperVoice
except ImportError:  # pragma: no cover - older piper-tts
    from piper import PiperVoice


@dataclass
class SpeechResult:
    audio_wav: bytes
    latency_ms: float
    audio_seconds: float


class PiperTTS:
    def __init__(self, voice=None, voice_name: str | None = None, voices_dir: str | Path | None = None):
        if voice is None:
            name = voice_name or settings.TTS_VOICE
            model_path = Path(voices_dir or settings.VOICES_DIR) / f"{name}.onnx"
            if not model_path.exists() or not Path(f"{model_path}.json").exists():
                raise FileNotFoundError(
                    f"Piper voice '{name}' not found in {model_path.parent}. "
                    "Download it with:  uv run python -m scripts.download_voice"
                )
            voice = PiperVoice.load(str(model_path))
        self.voice = voice

    def synthesize(self, text: str) -> SpeechResult:
        started = perf_counter()
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            self.voice.synthesize_wav(text, wav_file)
        audio = buffer.getvalue()
        latency_ms = (perf_counter() - started) * 1000

        with wave.open(io.BytesIO(audio), "rb") as wav_file:
            seconds = wav_file.getnframes() / float(wav_file.getframerate() or 1)
        return SpeechResult(audio_wav=audio, latency_ms=latency_ms, audio_seconds=seconds)
