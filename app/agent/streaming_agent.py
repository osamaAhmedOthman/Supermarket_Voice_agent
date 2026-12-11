"""Agent for live conversation: streams the LLM, speaks sentence by sentence, and can be stopped mid-answer.

Same brain as `SupermarketAgent` (same prompt, same tools). What is different:
  * the answer is cut into sentences as it is written, and each one is handed to `on_sentence` at once
    (the caller turns it into speech), so the customer hears the first sentence while the rest is still coming;
  * a `cancel` event stops everything between two chunks when the customer interrupts;
  * history is committed separately, because only the caller knows how much of the answer was actually heard.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable

from langsmith import traceable

from app import config
from app.agent.groq_agent import FALLBACK_ANSWER, SYSTEM_PROMPT, ToolCallRecord
from app.agent.llm_client import create_client, default_model, extra_completion_params
from app.speech.sentences import SentenceSplitter
from app.tools.product_tools import TOOL_SCHEMAS, call_tool
from app.tracing_utils import safe_outputs

logger = logging.getLogger(__name__)


class TurnCancelled(Exception):
    """Raised inside the turn when the customer interrupted (or the connection closed)."""


@dataclass
class StreamedTurn:
    sentences: list[str] = field(default_factory=list)
    cancelled: bool = False
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    llm_calls: list[dict] = field(default_factory=list)  # one per LLM round: latency_ms, ttft_ms, streamed
    total_ms: float = 0.0

    @property
    def full_text(self) -> str:
        return " ".join(self.sentences)


class StreamingAgent:
    def __init__(self, client=None, model: str | None = None, db_path: str | Path | None = None, stream: bool = True):
        self.client = client if client is not None else create_client()
        self.model = model or default_model()
        self.db_path = db_path
        self.stream = stream
        self.history: list[dict] = []  # only user and assistant text: what was said, not the tool plumbing

    # ------------------------------------------------------------------ history
    def reset(self) -> None:
        self.history = []

    def commit_turn(self, user_text: str, assistant_text: str) -> int | None:
        """Store the question and (if anything was heard) the answer. Returns the answer's index."""
        self.history.append({"role": "user", "content": user_text})
        if not assistant_text:
            return None
        self.history.append({"role": "assistant", "content": assistant_text})
        return len(self.history) - 1

    def replace_assistant(self, index: int, text: str) -> None:
        if text:
            self.history[index]["content"] = text
        else:
            del self.history[index]

    # ------------------------------------------------------------------ the turn
    def run_turn(self, user_text: str, cancel: threading.Event, on_sentence: Callable[[str], None]) -> StreamedTurn:
        started = perf_counter()
        outcome = StreamedTurn()
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self.history, {"role": "user", "content": user_text}]
        splitter = SentenceSplitter()

        def emit(sentence: str) -> None:
            if cancel.is_set():
                raise TurnCancelled
            outcome.sentences.append(sentence)
            on_sentence(sentence)  # may raise TurnCancelled

        def feed(text: str) -> None:
            for sentence in splitter.feed(text):
                emit(sentence)

        try:
            empty_retried = False
            for _ in range(config.MAX_TOOL_ROUNDS):
                round_result = self._llm_round(self.model, messages, cancel, feed)
                outcome.llm_calls.append({k: round_result[k] for k in ("latency_ms", "ttft_ms", "streamed")})
                for sentence in splitter.flush():  # speak what is left of this round before running tools
                    emit(sentence)

                tool_calls = round_result["tool_calls"]
                if not tool_calls:
                    if not round_result["text"].strip() and not outcome.sentences and not empty_retried:
                        empty_retried = True
                        logger.warning("Empty answer from the model; retrying once")
                        continue
                    break

                messages.append({
                    "role": "assistant",
                    "content": round_result["text"] or None,
                    "tool_calls": [
                        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                        for c in tool_calls
                    ],
                })
                for call in tool_calls:
                    if cancel.is_set():
                        raise TurnCancelled
                    record = self._run_tool(call["name"], call["arguments"])
                    outcome.tool_calls.append(record)
                    messages.append({"role": "tool", "tool_call_id": call["id"],
                                     "content": json.dumps(record.result, ensure_ascii=False)})
            else:
                emit(FALLBACK_ANSWER)

            if not outcome.sentences:
                emit(FALLBACK_ANSWER)
        except TurnCancelled:
            outcome.cancelled = True

        outcome.total_ms = (perf_counter() - started) * 1000
        return outcome

    # ------------------------------------------------------------------ one LLM call
    @traceable(
        run_type="llm",
        name="llm_stream",
        process_inputs=lambda inputs: {"model": inputs["model"], "messages": inputs["messages"]},
        process_outputs=safe_outputs(lambda r: {"text": r["text"], "tool_calls": r["tool_calls"], "ttft_ms": r["ttft_ms"],
                                                "latency_ms": r["latency_ms"], "streamed": r["streamed"]}),
    )
    def _llm_round(self, model: str, messages: list[dict], cancel: threading.Event, feed: Callable[[str], None]) -> dict:
        started = perf_counter()
        parts: list[str] = []
        tool_slots: dict[int, dict] = {}
        ttft_ms: float | None = None
        streamed = self.stream

        def on_text(text: str) -> None:
            nonlocal ttft_ms
            if ttft_ms is None:
                ttft_ms = (perf_counter() - started) * 1000
            parts.append(text)
            feed(text)

        if self.stream:
            try:
                self._consume_stream(model, messages, cancel, on_text, tool_slots)
            except TurnCancelled:
                raise
            except Exception:
                if parts or tool_slots:
                    raise  # half an answer is already out; do not start over
                logger.warning("Streaming failed before any output; falling back to a normal call", exc_info=True)
                streamed = False

        if not streamed:
            response = self.client.chat.completions.create(
                model=model, messages=messages, tools=TOOL_SCHEMAS, tool_choice="auto", temperature=0,
                **extra_completion_params(),
            )
            message = response.choices[0].message
            for index, call in enumerate(message.tool_calls or []):
                tool_slots[index] = {"id": call.id, "name": call.function.name, "arguments": call.function.arguments or ""}
            if message.content:
                on_text(message.content)

        tool_calls = [
            {"id": slot["id"] or f"call_{index}", "name": slot["name"], "arguments": slot["arguments"] or "{}"}
            for index, slot in sorted(tool_slots.items()) if slot["name"]
        ]
        return {
            "text": "".join(parts), "tool_calls": tool_calls, "streamed": streamed,
            "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
            "latency_ms": round((perf_counter() - started) * 1000, 1),
        }

    def _consume_stream(self, model, messages, cancel, on_text, tool_slots) -> None:
        stream = self.client.chat.completions.create(
            model=model, messages=messages, tools=TOOL_SCHEMAS, tool_choice="auto", temperature=0, stream=True,
            **extra_completion_params(),
        )
        try:
            for chunk in stream:
                if cancel.is_set():
                    raise TurnCancelled
                if not getattr(chunk, "choices", None):
                    continue
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    on_text(content)
                for piece in getattr(delta, "tool_calls", None) or []:
                    slot = tool_slots.setdefault(getattr(piece, "index", 0) or 0, {"id": None, "name": "", "arguments": ""})
                    if getattr(piece, "id", None):
                        slot["id"] = piece.id
                    function = getattr(piece, "function", None)
                    if function is not None:
                        if getattr(function, "name", None):
                            slot["name"] = function.name
                        if getattr(function, "arguments", None):
                            slot["arguments"] += function.arguments
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()  # stop the HTTP stream so a cancelled answer stops costing tokens

    # ------------------------------------------------------------------ tools
    @traceable(
        run_type="tool",
        name="product_tool",
        process_inputs=lambda inputs: {"tool_name": inputs["name"], "arguments": inputs["raw_arguments"]},
        process_outputs=safe_outputs(lambda record: {"name": record.name, "arguments": record.arguments,
                                                     "result": record.result, "latency_ms": record.latency_ms}),
    )
    def _run_tool(self, name: str, raw_arguments: str) -> ToolCallRecord:
        try:
            arguments = json.loads(raw_arguments or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError):
            return ToolCallRecord(name, {}, {"error": "Tool arguments were not valid JSON."}, 0.0)

        started = perf_counter()
        output = call_tool(name, arguments, db_path=self.db_path)
        return ToolCallRecord(name, arguments, output, (perf_counter() - started) * 1000)
