"""One voice request, end to end: audio -> transcript -> agent -> spoken answer, with timings.

This class knows nothing about HTTP, so it is easy to test and later easy to reuse
(for example when the browser sends streaming audio instead of a finished recording).
"""
from __future__ import annotations

import base64
import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from app.speech.text import clean_for_speech

logger = logging.getLogger("voice")

NO_SPEECH_REPLY = "Sorry, I didn't catch that. Could you say it again?"
TROUBLE_REPLY = "Sorry, I'm having trouble right now. Please try again in a moment."


class VoiceError(Exception):
    """A stage failed so badly that there is nothing to play back (e.g. speech-to-text is down)."""

    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage
        self.message = message


class VoiceService:
    def __init__(self, stt, tts, agent, log_path: str | Path | None = None):
        self.stt = stt
        self.tts = tts
        self.agent = agent
        self.log_path = Path(log_path) if log_path else None
        self._agent_lock = threading.Lock()  # one conversation at a time (local, single-user app)
        self._log_lock = threading.Lock()

    # ------------------------------------------------------------------ main pipeline
    def handle(self, audio: bytes, filename: str = "recording.webm") -> dict:
        started = perf_counter()
        request_id = uuid.uuid4().hex[:12]
        error: str | None = None

        try:
            transcript = self.stt.transcribe(audio, filename)
        except Exception as exc:
            logger.exception("Speech-to-text failed")
            raise VoiceError("stt_failed", str(exc)) from exc

        tool_calls: list[dict] = []
        llm_ms: list[int] = []
        tool_ms: list[float] = []
        agent_ms = 0
        no_speech = not transcript.text

        if no_speech:
            answer = NO_SPEECH_REPLY
        else:
            try:
                with self._agent_lock:
                    result = self.agent.ask(transcript.text)
                answer = (result.answer or "").strip() or TROUBLE_REPLY
                tool_calls = [{"name": c.name, "arguments": c.arguments} for c in result.tool_calls]
                tool_ms = [round(c.latency_ms, 1) for c in result.tool_calls]
                llm_ms = [round(ms) for ms in result.llm_latencies_ms]
                agent_ms = round(result.total_ms)
            except Exception as exc:
                logger.exception("Agent failed")
                answer = TROUBLE_REPLY
                error = f"agent_failed: {exc}"

        spoken_text = clean_for_speech(answer)
        audio_b64: str | None = None
        audio_seconds = 0.0
        tts_ms = 0
        try:
            speech = self.tts.synthesize(spoken_text)
            audio_b64 = base64.b64encode(speech.audio_wav).decode("ascii")
            audio_seconds = round(speech.audio_seconds, 2)
            tts_ms = round(speech.latency_ms)
        except Exception as exc:
            logger.exception("Text-to-speech failed")
            error = (error + "; " if error else "") + f"tts_failed: {exc}"

        timings = {
            "stt_ms": round(transcript.latency_ms),
            "agent_ms": agent_ms,
            "llm_ms": llm_ms,
            "tool_ms": tool_ms,
            "tts_ms": tts_ms,
            "server_total_ms": round((perf_counter() - started) * 1000),
            "audio_seconds": audio_seconds,
        }
        reply = {
            "request_id": request_id,
            "transcript": transcript.text,
            "answer": answer,
            "spoken_text": spoken_text,
            "audio_b64": audio_b64,
            "audio_mime": "audio/wav",
            "tool_calls": tool_calls,
            "timings": timings,
            "no_speech": no_speech,
            "error": error,
        }

        logger.info(
            "request %s | stt=%dms agent=%dms (llm=%s tools=%s) tts=%dms total=%dms | %r -> %r",
            request_id, timings["stt_ms"], agent_ms, llm_ms, tool_ms, tts_ms,
            timings["server_total_ms"], transcript.text, answer,
        )
        self._log({
            "type": "request", "request_id": request_id, "transcript": transcript.text, "answer": answer,
            "tools": [c["name"] for c in tool_calls], "timings": timings, "no_speech": no_speech, "error": error,
        })
        return reply

    # ------------------------------------------------------------------ extras
    def reset(self) -> None:
        with self._agent_lock:
            self.agent.reset()

    def log_client_timing(self, request_id: str, perceived_ms: float) -> None:
        """The browser reports how long the user waited between pressing Stop and hearing the answer."""
        self._log({"type": "client", "request_id": request_id, "perceived_ms": round(perceived_ms)})

    def describe(self) -> dict:
        return {
            "llm_model": getattr(self.agent, "model", None),
            "stt_model": getattr(self.stt, "model", None),
        }

    def _log(self, record: dict) -> None:
        if self.log_path is None:
            return
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
        try:
            with self._log_lock:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning("Could not write the voice log", exc_info=True)
