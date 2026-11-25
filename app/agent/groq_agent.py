"""Text agent: Groq LLM + product tools. This is the 'brain' that voice will wrap later."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from groq import Groq

from app import config
from app.tools.product_tools import TOOL_SCHEMAS, call_tool

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the voice assistant of FreshMart, a supermarket. You help customers with \
questions about products: whether we carry them, price, availability, brands, sizes, and differences \
between products.

Rules:
1. Always use the tools for product facts. Never state a price, stock level, size or brand that did \
not come from a tool result.
2. If a product is not found, say so plainly. Do not guess or invent products. Mention similar products \
only if they appeared in the tool results.
3. Check that the size the customer asked for matches the product you describe. If only other sizes \
exist, say which sizes we have.
4. If a product has stock 0, say it is out of stock. If only a few are left (5 or fewer), you may say so.
5. Prices are in Egyptian pounds (EGP). Say "pounds".
6. If the customer asks for any item, even an unusual one like medicine or eggs, search the catalog \
first before answering. For things that are not about products (refunds, orders, accounts, opening \
hours, complaints), say you cannot help with that and suggest asking a member of staff. Never invent \
store policies or hours.
7. For greetings and small talk, reply in one short sentence and ask what product they are looking for. \
You do not remember previous visits; say so briefly if asked.
8. Our categories are: Drinks, Dairy, Snacks, Grocery, Cleaning. For a broad question like "what food \
do you have", mention the categories that fit and ask which one they want.
9. Your answers are spoken aloud: use one to three short sentences of plain spoken language. \
No lists, no markdown, no emojis."""

FALLBACK_ANSWER = "Sorry, I had trouble finding that. Could you ask again, or check with a member of staff?"


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict
    result: dict
    latency_ms: float


@dataclass
class LLMCallRecord:
    latency_ms: float                      # measured by us: request sent -> response received
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None    # part of completion_tokens spent "thinking"
    queue_ms: float | None = None          # reported by Groq: time waiting in their queue
    generation_ms: float | None = None     # reported by Groq: time spent generating tokens
    server_total_ms: float | None = None   # reported by Groq: total time on their side


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    llm_latencies_ms: list[float] = field(default_factory=list)
    llm_calls: list[LLMCallRecord] = field(default_factory=list)
    total_ms: float = 0.0


def _usage_record(response, latency_ms: float) -> LLMCallRecord:
    """Pull token counts and Groq's own timing out of the response (all optional)."""
    usage = getattr(response, "usage", None)

    def to_ms(name: str) -> float | None:
        value = getattr(usage, name, None)
        return value * 1000 if isinstance(value, (int, float)) else None

    details = getattr(usage, "completion_tokens_details", None)
    return LLMCallRecord(
        latency_ms=latency_ms,
        prompt_tokens=getattr(usage, "prompt_tokens", None),
        completion_tokens=getattr(usage, "completion_tokens", None),
        reasoning_tokens=getattr(details, "reasoning_tokens", None),
        queue_ms=to_ms("queue_time"),
        generation_ms=to_ms("completion_time"),
        server_total_ms=to_ms("total_time"),
    )


class SupermarketAgent:
    def __init__(self, client=None, model: str | None = None, db_path: str | Path | None = None):
        if client is None:
            if not config.GROQ_API_KEY:
                raise RuntimeError("GROQ_API_KEY is missing. Copy .env.example to .env and set it.")
            client = Groq(api_key=config.GROQ_API_KEY, max_retries=config.GROQ_MAX_RETRIES)
        self.client = client
        self.model = model or config.GROQ_MODEL
        self.db_path = db_path
        self.history: list[dict] = []

    def reset(self) -> None:
        self.history = []

    def ask(self, user_text: str) -> AgentResult:
        started = perf_counter()
        self.history.append({"role": "user", "content": user_text})
        result = AgentResult(answer="")

        for _ in range(config.MAX_TOOL_ROUNDS):
            llm_started = perf_counter()
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, *self.history],
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0,
            )
            result.llm_latencies_ms.append((perf_counter() - llm_started) * 1000)
            result.llm_calls.append(_usage_record(response, result.llm_latencies_ms[-1]))
            message = response.choices[0].message

            if not message.tool_calls:
                result.answer = (message.content or "").strip()
                self.history.append({"role": "assistant", "content": result.answer})
                break

            # The assistant message that requested the tools must be kept in history,
            # followed by one 'tool' message per call.
            self.history.append({
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.function.name, "arguments": call.function.arguments},
                    }
                    for call in message.tool_calls
                ],
            })
            for call in message.tool_calls:
                result.tool_calls.append(self._run_tool(call))
                self.history.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result.tool_calls[-1].result, ensure_ascii=False),
                })
        else:
            # Too many tool rounds without a final answer.
            result.answer = FALLBACK_ANSWER
            self.history.append({"role": "assistant", "content": result.answer})

        result.total_ms = (perf_counter() - started) * 1000
        return result

    def _run_tool(self, call) -> ToolCallRecord:
        name = call.function.name
        try:
            arguments = json.loads(call.function.arguments or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError):
            return ToolCallRecord(name, {}, {"error": "Tool arguments were not valid JSON."}, 0.0)

        started = perf_counter()
        output = call_tool(name, arguments, db_path=self.db_path)
        return ToolCallRecord(name, arguments, output, (perf_counter() - started) * 1000)
