"""Text agent: Groq LLM + product tools. This is the 'brain' that voice will wrap later."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

from langsmith import traceable

from app import config
from app.agent.llm_client import create_client, default_model, extra_completion_params
from app.tools.product_tools import TOOL_SCHEMAS, call_tool
from app.tracing_utils import safe_outputs

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the voice assistant of FreshMart, a supermarket. You help customers with \
questions about products: whether we carry them, price, availability, brands, sizes, and differences \
between products.

Rules:
1. Always use the tools for product facts. Never state a price, stock level, size or brand that did \
not come from a tool result. Describe products only with the catalog fields; never add claims about \
taste, quality or what a product is good for.
2. If a product is not found, say so plainly. Do not guess or invent products. Mention similar products \
only if they appeared in the tool results.
3. Check that the size the customer asked for matches the product you describe. If only other sizes \
exist, say which sizes we have.
4. If a product has stock 0, say it is out of stock. If only a few are left (5 or fewer), you may say so.
5. Prices are in Egyptian pounds. Always say "pounds", never "EGP", because your words are read aloud.
6. If the customer asks for any item or type of product (milk, drinks, chips, and also things we may \
not sell, like medicine, clothes or eggs), always search the catalog first and answer from the results. \
If nothing matches, say we do not have it. Do not just list categories. For things that are not about \
products (refunds, accounts, opening hours, complaints), say you cannot help with that and suggest \
asking a member of staff. Never invent store policies or hours.
7. You cannot take orders, reserve items or manage a basket, so never offer to; suggest asking a \
member of staff.
8. For greetings and small talk, reply in one short sentence and ask what product they are looking for. \
You cannot remember anything after this conversation. If asked to remember something, say plainly that \
you cannot, and never promise to remember or note something for next time.
9. You have no sales or popularity data. If asked what is popular, best-selling, best or recommended, \
say you do not have that information and ask what they are looking for. Do not search for it.
10. If a search result has total_count larger than count, more products match than you have details \
for. Say how many match in total, mention a few, and offer to narrow it down by brand or size.
11. Our categories are: Drinks, Dairy, Snacks, Grocery, Cleaning. Food means Dairy, Snacks and Grocery: \
when the customer asks for food, something to eat, or what to eat, search those three categories (all in \
one step) and answer from the results. Only when the customer names no kind of product at all (for \
example "I want to buy something"), mention the categories and ask which one they want.
12. If you need several searches (several products or categories), make them all in the same step.
13. Your answers are spoken aloud: use one to three short sentences of plain spoken language. When \
more than three products match, name three and say how many there are. No lists, no markdown, \
no emojis."""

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
    def __init__(
        self,
        client=None,
        model: str | None = None,
        db_path: str | Path | None = None,
        compact_history: bool = True,
    ):
        self.client = client if client is not None else create_client()
        self.model = model or default_model()
        self.db_path = db_path
        # True: after each answer keep only the question and the spoken answer (drops tool
        # results from old turns), which keeps prompts small and fast in long conversations.
        self.compact_history = compact_history
        self.history: list[dict] = []

    def reset(self) -> None:
        self.history = []

    @traceable(
        run_type="chain",
        name="supermarket_agent_turn",
        process_inputs=lambda inputs: {"question": inputs["user_text"]},
        process_outputs=safe_outputs(lambda result: {
            "answer": result.answer,
            "tool_calls": [
                {"name": call.name, "arguments": call.arguments, "result": call.result}
                for call in result.tool_calls
            ],
            "llm_calls": [asdict(call) for call in result.llm_calls],
            "total_ms": result.total_ms,
        }),
    )
    def ask(self, user_text: str) -> AgentResult:
        started = perf_counter()
        turn_start = len(self.history)
        self.history.append({"role": "user", "content": user_text})
        result = AgentResult(answer="")

        try:
            self._run_turn(result)
        except BaseException:
            # An API error or Ctrl+C mid-question: drop the unfinished turn so the next
            # question starts from a clean, valid history.
            del self.history[turn_start:]
            raise

        if self.compact_history:
            self.history[turn_start:] = [self.history[turn_start], self.history[-1]]

        result.total_ms = (perf_counter() - started) * 1000
        return result

    def _run_turn(self, result: AgentResult) -> None:
        """The tool-calling loop for one customer question. Fills `result` and self.history."""
        empty_retried = False
        for _ in range(config.MAX_TOOL_ROUNDS):
            llm_started = perf_counter()
            response = self._create_completion(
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
                text = (message.content or "").strip()
                if not text and not empty_retried:
                    # The model sometimes returns nothing after a tool call (it can spend its whole
                    # budget "thinking"). Ask once more before giving up.
                    empty_retried = True
                    logger.warning("Empty answer from the model; retrying once")
                    continue
                result.answer = text or FALLBACK_ANSWER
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

    @traceable(
        run_type="llm",
        name="chat_completion",
        process_inputs=lambda inputs: {
            "model": inputs["model"],
            "messages": inputs["messages"],
            "tools": inputs["tools"],
            "tool_choice": inputs["tool_choice"],
            "temperature": inputs["temperature"],
        },
    )
    def _create_completion(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict],
        tool_choice: str,
        temperature: float,
    ):
        return self.client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            **extra_completion_params(),
        )

    @traceable(
        run_type="tool",
        name="product_tool",
        process_inputs=lambda inputs: {
            "tool_name": inputs["call"].function.name,
            "arguments": inputs["call"].function.arguments,
        },
        process_outputs=lambda record: {
            "name": record.name,
            "arguments": record.arguments,
            "result": record.result,
            "latency_ms": record.latency_ms,
        },
    )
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
