"""Scores the end-of-turn detector on evaluation/turn_cases.json.

    uv run python -m evaluation.run_turn_eval            # rules + the three-word fallback (offline, instant)
    uv run python -m evaluation.run_turn_eval --llm      # rules, then a small LLM for the unclear ones (needs Groq)

Two kinds of mistake matter, and they cost different things:
  premature cut-in  the detector says "finished" but the customer was not -> the agent talks over them
  late response     the detector says "not finished" but they were       -> they wait for nothing (up to HOLD_SECONDS)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.turn.detector import HybridTurnDetector, LLMTurnClassifier

CASES_PATH = Path(__file__).resolve().parent / "turn_cases.json"


def evaluate(detector: HybridTurnDetector, cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        decision = detector.assess(case["text"])
        rows.append({"text": case["text"], "truth": case["truth"], "predicted": decision.complete,
                     "source": decision.source, "reason": decision.reason, "latency_ms": decision.latency_ms})
    wrong = [r for r in rows if r["predicted"] != r["truth"]]
    return {
        "n": len(rows),
        "accuracy": 1 - len(wrong) / len(rows),
        "premature_cut_ins": [r for r in wrong if r["predicted"] and not r["truth"]],
        "late_responses": [r for r in wrong if not r["predicted"] and r["truth"]],
        "by_source": {s: sum(1 for r in rows if r["source"] == s) for s in ("rules", "llm", "fallback")},
        "mean_latency_ms": sum(r["latency_ms"] for r in rows) / len(rows),
    }


def report(name: str, result: dict) -> None:
    print(f"\n{name}: {result['accuracy']:.0%} of {result['n']} correct "
          f"(decided by {result['by_source']}, {result['mean_latency_ms']:.1f} ms on average)")
    print(f"  premature cut-ins (agent would interrupt): {len(result['premature_cut_ins'])}")
    for row in result["premature_cut_ins"]:
        print(f"    {row['text']!r}  [{row['source']}: {row['reason']}]")
    print(f"  late responses (customer waits needlessly): {len(result['late_responses'])}")
    for row in result["late_responses"]:
        print(f"    {row['text']!r}  [{row['source']}: {row['reason']}]")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="also score the hybrid detector with a small LLM")
    args = parser.parse_args()

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    report("rules + fallback", evaluate(HybridTurnDetector(None), cases))

    if args.llm:
        from app.agent.llm_client import create_client, default_model
        from app.speech import settings

        classifier = LLMTurnClassifier(create_client(max_retries=0), settings.TURN_MODEL or default_model())
        report(f"hybrid (rules + {classifier.model})", evaluate(HybridTurnDetector(classifier), cases))


if __name__ == "__main__":
    main()
