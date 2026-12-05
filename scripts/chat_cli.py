"""Chat with the agent in the terminal.   Run from the project root:  python -m scripts.chat_cli"""
from app.agent import SupermarketAgent


def main() -> None:
    agent = SupermarketAgent()
    print(f"FreshMart assistant (model: {agent.model}). Type 'reset' to clear history, 'quit' to exit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            break
        if question.lower() == "reset":
            agent.reset()
            print("(history cleared)\n")
            continue

        try:
            result = agent.ask(question)
        except KeyboardInterrupt:
            print("\n(cancelled)\n")
            continue
        except Exception as exc:  # e.g. rate limit or Ollama not running; history is already rolled back
            print(f"(error: {exc})\n")
            continue
        for call in result.tool_calls:
            print(f"  [tool] {call.name}({call.arguments}) -> {call.result.get('count', 'n/a')} result(s), {call.latency_ms:.1f} ms")
        print(f"Agent: {result.answer}")
        llm = ", ".join(f"{ms:.0f}" for ms in result.llm_latencies_ms)
        print(f"  [timing] LLM calls: {llm} ms | total: {result.total_ms:.0f} ms\n")


if __name__ == "__main__":
    main()
