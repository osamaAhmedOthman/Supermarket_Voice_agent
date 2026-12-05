"""Tests the agent's tool-calling loop with a fake LLM client (no network, no API key)."""
import json
from types import SimpleNamespace as NS

import pytest

from app import config
from app.agent.groq_agent import FALLBACK_ANSWER, SupermarketAgent
from scripts.init_db import build_database


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def tool_call(name, arguments, call_id="call_1"):
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    message = NS(content=None, tool_calls=[NS(id=call_id, function=NS(name=name, arguments=raw))])
    return NS(choices=[NS(message=message)])


def text(content):
    return NS(choices=[NS(message=NS(content=content, tool_calls=None))])


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "test.db"
    build_database(path)
    return path


def make_agent(responses, db, **kwargs):
    client = FakeClient(responses)
    return SupermarketAgent(client=client, model="fake", db_path=db, **kwargs), client


def test_tool_call_then_answer(db):
    agent, client = make_agent([
        tool_call("search_products", {"query": "Pepsi 1 liter"}),
        text("Yes, Pepsi 1 liter is 25 pounds."),
    ], db)

    result = agent.ask("Do you have Pepsi 1 liter, and how much does it cost?")

    assert result.answer == "Yes, Pepsi 1 liter is 25 pounds."
    assert [c.name for c in result.tool_calls] == ["search_products"]
    assert result.tool_calls[0].result["matches"][0]["price"] == 25.0
    assert len(result.llm_latencies_ms) == 2 and result.total_ms > 0
    # after the answer, the turn is compacted to the question and the spoken answer
    assert [m["role"] for m in agent.history] == ["user", "assistant"]

    second_request_roles = [m["role"] for m in client.requests[1]["messages"]]
    assert second_request_roles == ["system", "user", "assistant", "tool"]
    tool_message = client.requests[1]["messages"][-1]
    assert tool_message["tool_call_id"] == "call_1"


def test_full_history_is_kept_when_compaction_is_off(db):
    agent, _ = make_agent([
        tool_call("search_products", {"query": "Pepsi 1 liter"}),
        text("It is 25 pounds."),
    ], db, compact_history=False)
    agent.ask("Pepsi 1 liter?")
    assert [m["role"] for m in agent.history] == ["user", "assistant", "tool", "assistant"]


def test_old_tool_results_are_not_resent_on_later_turns(db):
    agent, client = make_agent([
        tool_call("search_products", {"query": "Pepsi 1 liter"}),
        text("Pepsi 1 liter is 25 pounds."),
        text("Anything else?"),
    ], db)
    agent.ask("Pepsi 1 liter?")
    agent.ask("thanks")
    roles = [m["role"] for m in client.requests[2]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_failed_turn_is_rolled_back(db):
    agent, _ = make_agent([RuntimeError("API down"), text("Hello!")], db)
    with pytest.raises(RuntimeError):
        agent.ask("hi")
    assert agent.history == []          # the unfinished question is gone
    assert agent.ask("hi again").answer == "Hello!"
    assert [m["role"] for m in agent.history] == ["user", "assistant"]


def test_failure_after_a_tool_call_also_rolls_back(db):
    agent, _ = make_agent([tool_call("search_products", {"query": "milk"}), RuntimeError("429")], db)
    with pytest.raises(RuntimeError):
        agent.ask("milk?")
    assert agent.history == []


def test_answer_without_tools(db):
    agent, _ = make_agent([text("I can only help with product questions.")], db)
    result = agent.ask("What's your refund policy?")
    assert result.tool_calls == []
    assert len(result.llm_latencies_ms) == 1


def test_history_carries_over_between_turns(db):
    agent, client = make_agent([text("Hello!"), text("Sure.")], db)
    agent.ask("Hi")
    agent.ask("Thanks")
    roles = [m["role"] for m in client.requests[1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    agent.reset()
    assert agent.history == []


def test_invalid_tool_arguments_do_not_crash(db):
    agent, _ = make_agent([tool_call("search_products", "{not json"), text("Let me try again.")], db)
    result = agent.ask("milk?")
    assert "error" in result.tool_calls[0].result
    assert result.answer == "Let me try again."


def test_unknown_tool_is_reported_to_the_model(db):
    agent, _ = make_agent([tool_call("drop_table", {}), text("Sorry.")], db)
    result = agent.ask("hi")
    assert "error" in result.tool_calls[0].result


def test_tool_round_limit_gives_fallback(db):
    rounds = config.MAX_TOOL_ROUNDS
    agent, _ = make_agent([tool_call("search_products", {"query": "milk"}, f"c{i}") for i in range(rounds)], db)
    result = agent.ask("milk")
    assert result.answer == FALLBACK_ANSWER
    assert agent.history[-1] == {"role": "assistant", "content": FALLBACK_ANSWER}


def test_missing_api_key_gives_clear_error(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        SupermarketAgent()
