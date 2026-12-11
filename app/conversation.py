"""One live conversation: a browser WebSocket, from the customer's voice to the agent's voice and back.

The browser sends finished chunks of speech (it cuts them on silence) and tells us when the customer
talks over the agent. Per chunk we:

  1. transcribe it,
  2. ask the turn detector whether the customer is really done (silence is not the same as done),
     and if not, wait for the rest and glue the pieces together,
  3. run the streaming agent; every sentence is turned into speech and sent as soon as it exists,
  4. on an interruption, stop everything and keep in the history only what the customer actually heard.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Awaitable, Callable

from langsmith import traceable

from app.agent.streaming_agent import StreamedTurn, TurnCancelled
from app.speech.text import clean_for_speech
from app.tracing_utils import safe_outputs
from app.voice_service import TROUBLE_REPLY

logger = logging.getLogger("conversation")

FULL_FRACTION = 0.95   # a sentence played this far counts as fully heard
MIN_FRACTION = 0.05    # below this, a sentence counts as not heard at all


# ---------------------------------------------------------------------------------------- heard text
def heard_text(sentences: list[str], played: list[dict] | None, turn_cut: bool) -> str:
    """What the customer actually heard, rebuilt from how much of each sentence the browser played.

    `played` is [{"seq": 0, "fraction": 1.0}, {"seq": 1, "fraction": 0.4}, ...]. A partly played sentence is
    cut after the matching share of its words. `turn_cut` says the answer was stopped before it was finished.
    """
    fractions: dict[int, float] = {}
    for item in played or []:
        try:
            fractions[int(item["seq"])] = max(0.0, min(1.0, float(item["fraction"])))
        except (KeyError, TypeError, ValueError):
            continue

    heard: list[str] = []
    cut = turn_cut
    for seq, sentence in enumerate(sentences):
        fraction = fractions.get(seq, 0.0)
        if fraction >= FULL_FRACTION:
            heard.append(sentence)
            continue
        cut = True
        if fraction >= MIN_FRACTION:
            words = sentence.split()
            heard.append(" ".join(words[: max(1, int(len(words) * fraction))]))
        break

    text = " ".join(heard)
    return f"{text} \u2026" if text and cut else text


# ---------------------------------------------------------------------------------------- tracing
@traceable(
    run_type="tool", name="speech_to_text",
    process_inputs=lambda i: {"audio_bytes": len(i["audio"]), "filename": i["filename"]},
    process_outputs=safe_outputs(lambda t: {"text": t.text, "latency_ms": round(t.latency_ms)}),
)
def traced_transcribe(stt, audio: bytes, filename: str):
    return stt.transcribe(audio, filename)


@traceable(
    run_type="tool", name="text_to_speech",
    process_inputs=lambda i: {"text": i["text"]},
    process_outputs=safe_outputs(lambda s: {"audio_seconds": round(s.audio_seconds, 2), "latency_ms": round(s.latency_ms)}),
)
def traced_synthesize(tts, text: str):
    return tts.synthesize(text)


@traceable(
    run_type="chain", name="turn_detection",
    process_inputs=lambda i: {"text": i["text"]},
    process_outputs=safe_outputs(lambda d: {"complete": d.complete, "reason": d.reason, "source": d.source,
                                            "latency_ms": round(d.latency_ms, 1)}),
)
def traced_assess(detector, text: str):
    return detector.assess(text)


@traceable(run_type="chain", name="barge_in", process_inputs=lambda i: {k: i[k] for k in ("turn_id", "reason", "played")},
           process_outputs=safe_outputs(lambda o: o))
def record_barge_in(turn_id: int, reason: str, played, spoken_text: str, sentences_produced: int) -> dict:
    return {"spoken_text": spoken_text, "sentences_produced": sentences_produced}


@traceable(
    run_type="chain", name="conversation_turn",
    process_inputs=lambda i: {"user_text": i["turn"].user_text, "turn_id": i["turn"].id},
    process_outputs=safe_outputs(lambda o: {"sentences": o.sentences, "cancelled": o.cancelled,
                                            "tools": [c.name for c in o.tool_calls], "total_ms": round(o.total_ms)}),
)
def run_turn_traced(session: "ConversationSession", turn: "Turn", loop: asyncio.AbstractEventLoop) -> StreamedTurn:
    """Runs in a worker thread: the agent writes, every sentence is spoken and sent right away."""

    def on_sentence(text: str) -> None:
        if turn.cancel.is_set():
            raise TurnCancelled
        speech = traced_synthesize(session.tts, clean_for_speech(text))
        if turn.cancel.is_set():
            raise TurnCancelled
        seq = len(turn.sentences)
        turn.sentences.append({"seq": seq, "text": text})
        turn.tts_ms.append(round(speech.latency_ms))
        if seq == 0:
            turn.first_audio_ms = (perf_counter() - turn.received_at) * 1000
        message = {
            "type": "audio", "turn": turn.id, "seq": seq, "text": text, "mime": "audio/wav",
            "audio_b64": base64.b64encode(speech.audio_wav).decode("ascii"),
            "duration_s": round(speech.audio_seconds, 2),
        }
        try:
            asyncio.run_coroutine_threadsafe(session.send(message), loop).result(timeout=10)
        except Exception as exc:  # the socket is gone: stop working for nobody
            raise TurnCancelled from exc

    try:
        return session.agent.run_turn(turn.user_text, turn.cancel, on_sentence)
    except Exception as exc:
        logger.exception("Agent failed")
        turn.error = f"agent_failed: {exc}"
        try:
            on_sentence(TROUBLE_REPLY)
        except TurnCancelled:
            pass
        return StreamedTurn(sentences=[s["text"] for s in turn.sentences])


# ---------------------------------------------------------------------------------------- the session
@dataclass
class Turn:
    id: int
    user_text: str
    received_at: float
    stt_ms: float = 0.0
    detect_ms: float = 0.0
    cancel: threading.Event = field(default_factory=threading.Event)
    task: asyncio.Task | None = None
    outcome: StreamedTurn | None = None
    sentences: list[dict] = field(default_factory=list)   # only sentences that were really sent
    tts_ms: list[int] = field(default_factory=list)
    first_audio_ms: float | None = None
    committed_index: int | None = None
    committed: bool = False
    interrupted: bool = False
    error: str | None = None


class JsonlLog:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        if self.path is None:
            return
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning("Could not write the conversation log", exc_info=True)


class ConversationSession:
    def __init__(
        self,
        send: Callable[[dict], Awaitable[None]],
        stt,
        tts,
        agent,
        detector,
        *,
        conversation_id: str | None = None,
        hold_seconds: float = 2.0,
        max_holds: int = 2,
        log_path: str | Path | None = None,
        audio_dump_dir: str | Path | None = None,
    ):
        self.send = send
        self.stt = stt
        self.tts = tts
        self.agent = agent
        self.detector = detector
        self.conversation_id = conversation_id or uuid.uuid4().hex[:12]
        self.hold_seconds = hold_seconds
        self.max_holds = max_holds
        self.log = JsonlLog(log_path)
        self.audio_dump_dir = Path(audio_dump_dir) if audio_dump_dir else None

        self.turn: Turn | None = None
        self._turn_counter = 0
        self._utterance_counter = 0
        self.pending_text = ""
        self.holds = 0
        self._utterance_lock = asyncio.Lock()
        self._interrupt_lock = asyncio.Lock()  # a barge-in and a new utterance can arrive together
        self._hold_token = 0
        self._hold_task: asyncio.Task | None = None

    # ------------------------------------------------------------------ entry point
    async def handle_message(self, message: dict) -> None:
        kind = message.get("type")
        if kind == "utterance":
            await self._on_utterance(message)
        elif kind == "barge_in":
            await self._interrupt_current(message.get("played"), "barge_in")
        elif kind == "reset":
            await self.reset()
        elif kind == "metrics":
            self.log.write({"type": "client", "conversation_id": self.conversation_id, "turn_id": message.get("turn"),
                            "perceived_ms": message.get("perceived_ms")})
        elif kind == "ping":
            await self.send({"type": "pong"})
        else:
            await self.send({"type": "error", "stage": "protocol", "message": f"Unknown message type {kind!r}."})

    # ------------------------------------------------------------------ 1. one chunk of speech
    async def _on_utterance(self, message: dict) -> None:
        async with self._utterance_lock:
            received = perf_counter()
            self._utterance_counter += 1
            utterance_id = self._utterance_counter
            extra = {"metadata": {"thread_id": self.conversation_id, "utterance_id": utterance_id}, "tags": ["live"]}

            # Any speech means the customer is talking: whatever the agent was saying is over.
            await self._interrupt_current(message.get("played"), "new_utterance")
            self._cancel_hold()

            try:
                audio = base64.b64decode(message["audio_b64"])
                transcript = await asyncio.to_thread(
                    traced_transcribe, self.stt, audio, message.get("filename", "utterance.wav"), langsmith_extra=extra)
            except Exception as exc:
                logger.exception("Speech-to-text failed")
                await self.send({"type": "error", "stage": "stt_failed", "message": str(exc)})
                return
            stt_ms = (perf_counter() - received) * 1000
            self._dump_utterance(audio, utterance_id, transcript.text)

            if not transcript.text:
                await self.send({"type": "no_speech", "utterance": utterance_id})
                return

            combined = f"{self.pending_text} {transcript.text}".strip() if self.pending_text else transcript.text
            await self.send({"type": "transcript", "utterance": utterance_id, "text": transcript.text, "combined": combined})

            detect_started = perf_counter()
            decision = await asyncio.to_thread(traced_assess, self.detector, combined, langsmith_extra=extra)
            detect_ms = (perf_counter() - detect_started) * 1000
            await self.send({"type": "turn_decision", "complete": decision.complete, "reason": decision.reason,
                             "source": decision.source})

            if not decision.complete and self.holds < self.max_holds:
                self.pending_text = combined
                self.holds += 1
                self._start_hold()
                await self.send({"type": "listening_more", "text": combined})
                return

            self.pending_text, self.holds = "", 0
            self._start_turn(combined, received, stt_ms, detect_ms)

    def _dump_utterance(self, audio: bytes, utterance_id: int, text: str) -> None:
        """Debug aid (AUDIO_DUMP_DIR): keep exactly what the microphone sent, next to what was understood."""
        if self.audio_dump_dir is None:
            return
        name = f"{self.conversation_id}-{utterance_id:03d}.wav"
        try:
            self.audio_dump_dir.mkdir(parents=True, exist_ok=True)
            (self.audio_dump_dir / name).write_bytes(audio)
            with (self.audio_dump_dir / "transcripts.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"file": name, "text": text, "bytes": len(audio)}, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning("Could not save the utterance", exc_info=True)

    # ------------------------------------------------------------------ waiting for the rest of a sentence
    def _start_hold(self) -> None:
        self._hold_token += 1
        self._hold_task = asyncio.create_task(self._hold_timeout(self._hold_token))

    def _cancel_hold(self) -> None:
        self._hold_token += 1
        if self._hold_task is not None and not self._hold_task.done() and self._hold_task is not asyncio.current_task():
            self._hold_task.cancel()
        self._hold_task = None

    async def _hold_timeout(self, token: int) -> None:
        await asyncio.sleep(self.hold_seconds)
        async with self._utterance_lock:
            if token != self._hold_token or not self.pending_text:
                return
            text, self.pending_text, self.holds = self.pending_text, "", 0
            await self.send({"type": "turn_decision", "complete": True, "reason": "waited_long_enough", "source": "timer"})
            self._start_turn(text, perf_counter(), 0.0, 0.0)

    # ------------------------------------------------------------------ 2. the agent's turn
    def _start_turn(self, text: str, received_at: float, stt_ms: float, detect_ms: float) -> None:
        self._turn_counter += 1
        turn = Turn(id=self._turn_counter, user_text=text, received_at=received_at, stt_ms=stt_ms, detect_ms=detect_ms)
        self.turn = turn
        turn.task = asyncio.create_task(self._run_turn(turn))

    async def _run_turn(self, turn: Turn) -> None:
        loop = asyncio.get_running_loop()
        extra = {"metadata": {"thread_id": self.conversation_id, "turn_id": turn.id}, "tags": ["live"]}
        turn.outcome = await asyncio.to_thread(run_turn_traced, self, turn, loop, langsmith_extra=extra)

        if turn.cancel.is_set() or turn.outcome.cancelled:
            return                                     # the interruption handler finishes this turn
        if turn.error:                                 # nothing reliable to remember
            await self._send_turn_done(turn, "", interrupted=False)
            return
        spoken = " ".join(s["text"] for s in turn.sentences)
        turn.committed_index = self.agent.commit_turn(turn.user_text, spoken)
        turn.committed = True
        await self._send_turn_done(turn, spoken, interrupted=False)

    # ------------------------------------------------------------------ 3. interruption
    async def _interrupt_current(self, played: list[dict] | None, reason: str) -> None:
        async with self._interrupt_lock:
            await self._interrupt_locked(played, reason)

    async def _interrupt_locked(self, played: list[dict] | None, reason: str) -> None:
        turn = self.turn
        if turn is None or turn.interrupted:
            return

        if turn.task is not None and not turn.task.done():
            turn.cancel.set()
            try:
                await turn.task
            except Exception:
                logger.exception("Turn failed while being cancelled")
            turn.interrupted = True
            heard = heard_text([s["text"] for s in turn.sentences], played, turn_cut=True)
            turn.committed_index = self.agent.commit_turn(turn.user_text, heard)
            turn.committed = True
        elif turn.committed and played is not None:
            # The answer was fully written (and is in the history), but the customer cut it off while it played.
            heard = heard_text([s["text"] for s in turn.sentences], played, turn_cut=False)
            full = " ".join(s["text"] for s in turn.sentences)
            if heard == full:
                return                                  # they heard all of it
            turn.interrupted = True
            if turn.committed_index is not None:
                self.agent.replace_assistant(turn.committed_index, heard)
        else:
            return

        record_barge_in(turn.id, reason, played, heard, len(turn.sentences),
                        langsmith_extra={"metadata": {"thread_id": self.conversation_id, "turn_id": turn.id}, "tags": ["live"]})
        await self._send_turn_done(turn, heard, interrupted=True)

    # ------------------------------------------------------------------ reporting
    async def _send_turn_done(self, turn: Turn, spoken_text: str, interrupted: bool) -> None:
        outcome = turn.outcome
        timings = {
            "stt_ms": round(turn.stt_ms),
            "detect_ms": round(turn.detect_ms),
            "llm_ms": [round(c["latency_ms"]) for c in outcome.llm_calls] if outcome else [],
            "ttft_ms": [c["ttft_ms"] for c in outcome.llm_calls] if outcome else [],
            "tool_ms": [round(c.latency_ms, 1) for c in outcome.tool_calls] if outcome else [],
            "tts_ms": turn.tts_ms,
            "first_audio_ms": round(turn.first_audio_ms) if turn.first_audio_ms is not None else None,
            "total_ms": round((perf_counter() - turn.received_at) * 1000),
        }
        tools = [c.name for c in outcome.tool_calls] if outcome else []
        logger.info(
            "turn %s | stt=%sms detect=%sms llm=%s tools=%s tts=%s first_audio=%sms total=%sms%s | %r -> %r",
            turn.id, timings["stt_ms"], timings["detect_ms"], timings["llm_ms"], timings["tool_ms"], timings["tts_ms"],
            timings["first_audio_ms"], timings["total_ms"], " INTERRUPTED" if interrupted else "",
            turn.user_text, spoken_text,
        )
        await self.send({"type": "turn_done", "turn": turn.id, "interrupted": interrupted, "spoken_text": spoken_text,
                         "error": turn.error, "timings": timings, "tools": tools})
        self.log.write({"type": "turn", "conversation_id": self.conversation_id, "turn_id": turn.id,
                        "transcript": turn.user_text, "spoken_text": spoken_text, "interrupted": interrupted,
                        "tools": tools, "timings": timings, "error": turn.error})

    # ------------------------------------------------------------------ lifecycle
    async def reset(self) -> None:
        self._cancel_hold()
        turn = self.turn
        if turn is not None and turn.task is not None and not turn.task.done():
            turn.cancel.set()
            try:
                await turn.task
            except Exception:
                logger.exception("Turn failed while being cancelled")
        self.turn, self.pending_text, self.holds = None, "", 0
        self.agent.reset()
        await self.send({"type": "reset_done"})

    async def close(self) -> None:
        self._cancel_hold()
        turn = self.turn
        if turn is not None and turn.task is not None and not turn.task.done():
            turn.cancel.set()
            try:
                await turn.task
            except Exception:
                pass
