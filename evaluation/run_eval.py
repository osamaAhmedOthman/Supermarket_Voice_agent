"""Run the golden test cases against the real agent (needs GROQ_API_KEY).

Run from the project root:
    python -m evaluation.run_eval
    python -m evaluation.run_eval --only pepsi_1l_price_stock
    python -m evaluation.run_eval --tpm 5000        # pace harder if you still get 429s

Checks per case:
  - tool_ok:   the expected tool was called (or no tool at all when expected_tool is null),
               and expected_args_contain substrings appear in that call's arguments
  - answer_ok: must_include (all), must_include_any (at least one),
               must_not_include_regex (none) - all case-insensitive
  - voice_ok:  spoken-style rules for every answer: no 'EGP', no markdown/lists, at most 60 words
Passing is a first-pass signal, not proof of quality: read the failures by hand.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

from langsmith import tracing_context

from app import config
from app.agent import SupermarketAgent
from app.agent.llm_client import create_client

EVAL_DIR = Path(__file__).resolve().parent
CASES_PATH = EVAL_DIR / "test_cases.json"
RESULTS_PATH = EVAL_DIR / "results" / "latest.json"


MAX_RATE_LIMIT_RETRIES = 3


def make_agent() -> SupermarketAgent:
    """Eval agent with SDK retries OFF, so a rate limit is visible here instead of a hidden wait
    that would inflate the latency numbers."""
    return SupermarketAgent(client=create_client(max_retries=0))


def is_rate_limit(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 429 or "rate_limit_exceeded" in str(exc)


def retry_after_seconds(exc: Exception) -> float:
    """Groq says e.g. 'Please try again in 2.415s' or '502.5ms'. Fall back to 5 s."""
    match = re.search(r"try again in ([\d.]+)\s*(ms|s)\b", str(exc))
    if not match:
        return 5.0
    seconds = float(match.group(1)) / (1000 if match.group(2) == "ms" else 1)
    return min(seconds + 0.5, 30.0)


class TokenPacer:
    """Keeps the eval under a tokens-per-minute budget using a rolling 60-second window."""

    def __init__(self, tokens_per_minute: int):
        self.limit = tokens_per_minute
        self.window: deque[tuple[float, int]] = deque()
        self.estimate = 2000  # tokens one case is expected to use; grows to the largest case seen

    def wait(self) -> float:
        """Sleep until the next case fits in the budget. Returns seconds waited."""
        waited = 0.0
        while self.limit > 0:
            now = time.monotonic()
            while self.window and now - self.window[0][0] >= 60:
                self.window.popleft()
            used = sum(tokens for _, tokens in self.window)
            if not self.window or used + self.estimate <= self.limit:
                break
            pause = self.window[0][0] + 60 - now + 0.05
            time.sleep(pause)
            waited += pause
        return waited

    def record(self, tokens: int) -> None:
        self.window.append((time.monotonic(), tokens))
        self.estimate = max(self.estimate, tokens)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(p / 100 * len(ordered)) - 1))
    return ordered[index]


def check_tool(case: dict, tool_calls: list) -> tuple[bool, str]:
    expected = case.get("expected_tool")
    if expected is None:
        return (not tool_calls, "no tool expected" if not tool_calls else f"unexpected tool call: {tool_calls[0].name}")

    calls = [c for c in tool_calls if c.name == expected]
    if not calls:
        return False, f"{expected} was not called"
    for key, needle in case.get("expected_args_contain", {}).items():
        if not any(needle.lower() in str(c.arguments.get(key, "")).lower() for c in calls):
            return False, f"no {expected} call had '{needle}' in '{key}'"
    return True, "ok"


def _clean(text: str) -> str:
    """Models emit curly quotes and non-breaking spaces; normalize before matching."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"[\u2010\u2011\u2012\u2013\u2014]", "-", text)
    text = re.sub(r"[\u00a0\u202f\u2009]", " ", text)
    return re.sub(r"\s+", " ", text).lower()


def check_answer(case: dict, answer: str) -> tuple[bool, str]:
    text = _clean(answer)
    for needle in case.get("must_include", []):
        if _clean(needle) not in text:
            return False, f"missing '{needle}'"
    any_of = case.get("must_include_any", [])
    if any_of and not any(_clean(n) in text for n in any_of):
        return False, f"none of {any_of} found"
    for pattern in case.get("must_not_include_regex", []):
        if re.search(pattern, text):
            return False, f"forbidden pattern matched: {pattern}"
    return True, "ok"


VOICE_MAX_WORDS = 60  # rough proxy for "one to three short sentences"


def check_voice_style(answer: str) -> tuple[bool, str]:
    """Answers are spoken aloud: no 'EGP' (TTS would spell it out), no markdown/lists, short."""
    if re.search(r"\begp\b", answer.lower()):
        return False, "says 'EGP' (should say 'pounds')"
    if re.search(r"[*#`|]", answer) or re.search(r"(?m)^\s*(?:[-\u2022]|\d+\.)\s", answer):
        return False, "contains markdown or list formatting"
    words = len(answer.split())
    if words > VOICE_MAX_WORDS:
        return False, f"{words} words (max {VOICE_MAX_WORDS})"
    return True, "ok"


def print_slowest(rows: list[dict], n: int = 6) -> None:
    """Show the slowest LLM calls with the numbers that explain WHY they were slow."""
    calls = [(c["latency_ms"], row["id"], c) for row in rows for c in row.get("llm_calls", [])]
    if not calls:
        return

    def cell(value, width):
        return f"{'-' if value is None else round(value):>{width}}"

    print("\nSlowest LLM calls:")
    print(f"{'total_ms':>8}  {'case':<26}{'prompt':>7}{'compl':>7}{'reason':>7}{'queue_ms':>9}{'gen_ms':>8}")
    for latency, case_id, c in sorted(calls, key=lambda item: -item[0])[:n]:
        print(f"{latency:8.0f}  {case_id:<26}{cell(c['prompt_tokens'], 7)}{cell(c['completion_tokens'], 7)}"
              f"{cell(c['reasoning_tokens'], 7)}{cell(c['queue_ms'], 9)}{cell(c['generation_ms'], 8)}")


def run(only: str | None, delay: float, tpm: int) -> None:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if only:
        cases = [c for c in cases if c["id"] == only]
    agent = make_agent()
    pacer = TokenPacer(tpm)
    paced_wait = 0.0
    total_retries = 0
    if config.LLM_PROVIDER == "ollama" and tpm:
        print("Local model: token pacing is not needed, so it is switched off.")
        tpm = 0
        pacer = TokenPacer(0)
    print(f"Provider: {config.LLM_PROVIDER} | Model: {agent.model} | cases: {len(cases)}\n")

    rows, llm_latencies, totals = [], [], []
    try:
        for case in cases:
            case_paced_wait = pacer.wait()
            paced_wait += case_paced_wait
            if case_paced_wait >= 1:
                print(f"  [pacing] waiting {case_paced_wait:.1f}s for the {tpm} tokens/min budget")
            retries = 0
            try:
                while True:
                    agent.reset()  # fresh history, also after a failed attempt
                    try:
                        with tracing_context(metadata={"evaluation_case_id": case["id"]}):
                            result = agent.ask(case["question"])
                        break
                    except Exception as exc:
                        if is_rate_limit(exc) and retries < MAX_RATE_LIMIT_RETRIES:
                            retries += 1
                            time.sleep(retry_after_seconds(exc))  # waiting is NOT counted in latency
                            continue
                        raise
                total_retries += retries
                pacer.record(sum((c.prompt_tokens or 0) + (c.completion_tokens or 0) for c in result.llm_calls))
                tool_ok, tool_msg = check_tool(case, result.tool_calls)
                answer_ok, answer_msg = check_answer(case, result.answer)
                voice_ok, voice_msg = check_voice_style(result.answer)
                llm_latencies += result.llm_latencies_ms
                totals.append(result.total_ms)
                row = {
                    "id": case["id"], "question": case["question"], "answer": result.answer,
                    "tool_calls": [{"name": c.name, "arguments": c.arguments, "latency_ms": round(c.latency_ms, 2)} for c in result.tool_calls],
                    "llm_latencies_ms": [round(x) for x in result.llm_latencies_ms],
                    "total_ms": round(result.total_ms),
                    "num_llm_calls": len(result.llm_calls),
                    "num_tool_calls": len(result.tool_calls),
                    "llm_calls": [asdict(c) for c in result.llm_calls],
                    "rate_limit_retries": retries,
                    "tool_ok": tool_ok, "tool_msg": tool_msg, "answer_ok": answer_ok, "answer_msg": answer_msg,
                    "voice_ok": voice_ok, "voice_msg": voice_msg,
                }
            except Exception as exc:  # keep going: one API error should not hide the other results
                row = {"id": case["id"], "question": case["question"], "answer": "", "error": str(exc),
                       "rate_limit_retries": retries,
                       "tool_ok": False, "answer_ok": False, "tool_msg": "error", "answer_msg": "error",
                       "voice_ok": False, "voice_msg": "error"}
            row["passed"] = row["tool_ok"] and row["answer_ok"] and row["voice_ok"]
            rows.append(row)

            status = "PASS" if row["passed"] else "FAIL"
            note = f"  (retried {row['rate_limit_retries']}x after 429)" if row["rate_limit_retries"] else ""
            took = f" ({row['total_ms'] / 1000:.1f}s)" if "total_ms" in row else ""
            print(f"[{status}] {case['id']}{took}{note}")
            if not row["passed"]:
                print(f"        tool:   {row['tool_msg']}\n        answer: {row['answer_msg']}\n        voice:  {row['voice_msg']}\n        said:   {row['answer'] or row.get('error')}")
            if delay:
                time.sleep(delay)
    except KeyboardInterrupt:
        print("\nInterrupted: summarising the cases that finished so far.")

    passed = sum(r["passed"] for r in rows)
    tools_ok = sum(r["tool_ok"] for r in rows)
    voice_ok_count = sum(r["voice_ok"] for r in rows)
    print(f"\nPassed {passed}/{len(rows)} | tool selection ok {tools_ok}/{len(rows)} | voice style ok {voice_ok_count}/{len(rows)}")
    if totals:
        def fmt(v):
            return f"{v:.0f} ms"

        print(f"LLM call latency   P50 {fmt(percentile(llm_latencies, 50))} | P90 {fmt(percentile(llm_latencies, 90))}")
        print(f"Question latency   P50 {fmt(percentile(totals, 50))} | P90 {fmt(percentile(totals, 90))}")

    print(f"Rate limits: {total_retries} retries after 429, {paced_wait:.0f} s spent pacing to stay under {tpm} tokens/min "
          "(waiting is not included in the latency numbers)")
    print_slowest(rows)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({"model": agent.model, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved details to {RESULTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run a single case id")
    parser.add_argument("--delay", type=float, default=0.0, help="extra fixed seconds to wait between cases")
    parser.add_argument("--tpm", type=int, default=6500,
                        help="tokens-per-minute budget to stay under (your Groq limit is lower-bounded by the 429 message); 0 = no pacing")
    args = parser.parse_args()
    run(args.only, args.delay, args.tpm)
