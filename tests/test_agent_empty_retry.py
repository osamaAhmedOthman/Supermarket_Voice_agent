"""An empty answer after a tool call (seen live: 'Sorry, I'm having trouble right now') is retried once."""
import json
from types import SimpleNamespace as NS

import pytest
from langsmith import tracing_context

from app.agent.groq_agent import FALLBACK_ANSWER, SupermarketAgent
from scripts.init_db import build_database


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        return self._responses.pop(0)


def text(content):
    return NS(choices=[NS(message=NS(content=content, tool_calls=None))])


def tool_call(args):
    message = NS(content=None, tool_calls=[NS(id="c1", function=NS(name="search_products", arguments=json.dumps(args)))])
    return NS(choices=[NS(message=message)])


@pytest.fixture(autouse=True)
def no_tracing():
    with tracing_context(enabled=False):
        yield


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "t.db"
    build_database(path)
    return path


def agent_with(responses, db):
    client = FakeClient(responses)
    return SupermarketAgent(client=client, model="fake", db_path=db), client


def test_empty_answer_after_a_tool_call_is_retried_once(db):
    agent, client = agent_with([tool_call({"query": "chips"}), text(""), text("We have two kinds of chips.")], db)
    result = agent.ask("chips?")
    assert result.answer == "We have two kinds of chips."
    assert client.calls == 3


def test_none_content_counts_as_empty(db):
    agent, client = agent_with([text(None), text("Hello!")], db)
    assert agent.ask("hi").answer == "Hello!" and client.calls == 2


def test_two_empty_answers_give_a_spoken_fallback_not_silence(db):
    agent, client = agent_with([text(""), text("   ")], db)
    result = agent.ask("hi")
    assert result.answer == FALLBACK_ANSWER and client.calls == 2
    assert agent.history[-1]["content"] == FALLBACK_ANSWER


def test_a_normal_answer_is_not_retried(db):
    agent, client = agent_with([text("Hello!")], db)
    assert agent.ask("hi").answer == "Hello!" and client.calls == 1
