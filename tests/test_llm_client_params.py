import pytest

from app import config
from app.agent.llm_client import extra_completion_params


@pytest.mark.parametrize("value, expected", [
    ("low", {"reasoning_effort": "low"}), ("LOW ", {"reasoning_effort": "low"}),
    ("high", {"reasoning_effort": "high"}), ("", {}), ("turbo", {}),
])
def test_reasoning_effort_comes_from_the_environment(monkeypatch, value, expected):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_REASONING_EFFORT", value)
    assert extra_completion_params() == expected


def test_it_is_never_sent_to_a_local_model(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    assert extra_completion_params() == {}


def test_nothing_is_sent_when_unset(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    assert extra_completion_params() == {}
