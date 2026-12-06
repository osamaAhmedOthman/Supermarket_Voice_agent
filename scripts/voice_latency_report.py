"""Latency table from the voice server's log.   Run: uv run python -m scripts.voice_latency_report

Reads evaluation/results/voice_requests.jsonl (one line per spoken question). Failed requests and
silence are left out. 'perceived' is what the user felt: Stop pressed -> first sound of the answer.
"""
from __future__ import annotations

import json
import math

from app.speech import settings


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(p / 100 * len(ordered)) - 1))
    return ordered[index]


def summarise(label: str, values: list[float]) -> None:
    if not values:
        print(f"{label:<28}{'-':>6}")
        return
    print(
        f"{label:<28}{len(values):>6}{percentile(values, 50):>9.0f}{percentile(values, 90):>9.0f}"
        f"{percentile(values, 95):>9.0f}{max(values):>9.0f}"
    )


def main() -> None:
    path = settings.VOICE_LOG_PATH
    if not path.exists():
        print(f"No voice log yet ({path}). Talk to the assistant first.")
        return

    requests: list[dict] = []
    perceived: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("type") == "request" and not record.get("error") and not record.get("no_speech"):
            requests.append(record)
        elif record.get("type") == "client":
            perceived[record["request_id"]] = record["perceived_ms"]

    print(f"{len(requests)} successful voice requests\n")
    print(f"{'metric (ms)':<28}{'n':>6}{'P50':>9}{'P90':>9}{'P95':>9}{'max':>9}")
    for key, label in [("stt_ms", "speech-to-text"), ("agent_ms", "agent (LLM + tools)"),
                       ("tts_ms", "text-to-speech"), ("server_total_ms", "server total")]:
        summarise(label, [r["timings"][key] for r in requests])

    user_waits = [perceived[r["request_id"]] for r in requests if r["request_id"] in perceived]
    summarise("perceived (Stop -> sound)", user_waits)

    with_tool = [perceived[r["request_id"]] for r in requests if r["tools"] and r["request_id"] in perceived]
    without_tool = [perceived[r["request_id"]] for r in requests if not r["tools"] and r["request_id"] in perceived]
    summarise("  perceived, with a tool", with_tool)
    summarise("  perceived, without tool", without_tool)
    print("\nWith few requests P90/P95 are just the slowest ones; record at least 20 before trusting them.")


if __name__ == "__main__":
    main()
