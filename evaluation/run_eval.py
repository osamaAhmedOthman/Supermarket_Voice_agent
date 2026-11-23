"""Run the golden test cases against the real agent (needs GROQ_API_KEY).

Run from the project root:
    python -m evaluation.run_eval
    python -m evaluation.run_eval --only pepsi_1l_price_stock --delay 2

Checks per case:
  - tool_ok:   the expected tool was called (or no tool at all when expected_tool is null),
               and expected_args_contain substrings appear in that call's arguments
  - answer_ok: must_include (all), must_include_any (at least one),
               must_not_include_regex (none) - all case-insensitive
Passing is a first-pass signal, not proof of quality: read the failures by hand.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

from app.agent import SupermarketAgent

EVAL_DIR = Path(__file__).resolve().parent
CASES_PATH = EVAL_DIR / "test_cases.json"
RESULTS_PATH = EVAL_DIR / "results" / "latest.json"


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


def run(only: str | None, delay: float) -> None:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if only:
        cases = [c for c in cases if c["id"] == only]
    agent = SupermarketAgent()
    print(f"Model: {agent.model} | cases: {len(cases)}\n")

    rows, llm_latencies, totals = [], [], []
    for case in cases:
        agent.reset()
        try:
            result = agent.ask(case["question"])
            tool_ok, tool_msg = check_tool(case, result.tool_calls)
            answer_ok, answer_msg = check_answer(case, result.answer)
            llm_latencies += result.llm_latencies_ms
            totals.append(result.total_ms)
            row = {
                "id": case["id"], "question": case["question"], "answer": result.answer,
                "tool_calls": [{"name": c.name, "arguments": c.arguments, "latency_ms": round(c.latency_ms, 2)} for c in result.tool_calls],
                "llm_latencies_ms": [round(x) for x in result.llm_latencies_ms],
                "total_ms": round(result.total_ms),
                "tool_ok": tool_ok, "tool_msg": tool_msg, "answer_ok": answer_ok, "answer_msg": answer_msg,
            }
        except Exception as exc:  # keep going: one API error should not hide the other results
            row = {"id": case["id"], "question": case["question"], "answer": "", "error": str(exc),
                   "tool_ok": False, "answer_ok": False, "tool_msg": "error", "answer_msg": "error"}
        row["passed"] = row["tool_ok"] and row["answer_ok"]
        rows.append(row)

        status = "PASS" if row["passed"] else "FAIL"
        print(f"[{status}] {case['id']}")
        if not row["passed"]:
            print(f"        tool:   {row['tool_msg']}\n        answer: {row['answer_msg']}\n        said:   {row['answer'] or row.get('error')}")
        if delay:
            time.sleep(delay)

    passed = sum(r["passed"] for r in rows)
    tools_ok = sum(r["tool_ok"] for r in rows)
    print(f"\nPassed {passed}/{len(rows)} | tool selection ok {tools_ok}/{len(rows)}")
    if totals:
        fmt = lambda v: f"{v:.0f} ms"
        print(f"LLM call latency   P50 {fmt(percentile(llm_latencies, 50))} | P90 {fmt(percentile(llm_latencies, 90))}")
        print(f"Question latency   P50 {fmt(percentile(totals, 50))} | P90 {fmt(percentile(totals, 90))}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({"model": agent.model, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved details to {RESULTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run a single case id")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to wait between cases (rate limits)")
    args = parser.parse_args()
    run(args.only, args.delay)
