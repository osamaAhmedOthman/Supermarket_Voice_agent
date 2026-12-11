import json
import threading
from types import SimpleNamespace as NS

import pytest
from langsmith import tracing_context

from app.agent.groq_agent import FALLBACK_ANSWER
from app.agent.streaming_agent import StreamingAgent, TurnCancelled
from scripts.init_db import build_database


# ---- fake LLM that speaks the OpenAI/Groq streaming chunk format ---------------------------------
def text_chunks(*pieces):
    return [NS(choices=[NS(delta=NS(content=piece, tool_calls=None))]) for piece in pieces]


def tool_chunks(name, args, call_id="call_1", split=7):
    raw = json.dumps(args)
    pieces = [raw[i:i + split] for i in range(0, len(raw), split)]
    first = NS(choices=[NS(delta=NS(content=None, tool_calls=[
        NS(index=0, id=call_id, function=NS(name=name, arguments=pieces[0]))]))])
    rest = [NS(choices=[NS(delta=NS(content=None, tool_calls=[NS(index=0, id=None, function=NS(name=None, arguments=p))]))])
            for p in pieces[1:]]
    usage_only = NS(choices=[])  # some servers end the stream with a chunk that has no choices
    return [first, *rest, usage_only]


class FakeStream:
    def __init__(self, chunks, on_chunk=None):
        self._chunks, self.closed, self._on_chunk = chunks, False, on_chunk

    def __iter__(self):
        for chunk in self._chunks:
            if self._on_chunk:
                self._on_chunk()
            yield chunk

    def close(self):
        self.closed = True


class FakeClient:
    def __init__(self, rounds, on_chunk=None, fail_streaming=False):
        self.rounds, self.requests, self.streams = list(rounds), [], []
        self.on_chunk, self.fail_streaming = on_chunk, fail_streaming
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if kwargs.get("stream"):
            if self.fail_streaming:
                raise RuntimeError("streaming not supported")
            stream = FakeStream(self.rounds.pop(0), self.on_chunk)
            self.streams.append(stream)
            return stream
        chunks = self.rounds.pop(0)  # non-streaming call: join the same chunks into one message
        content = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        calls = []
        for chunk in chunks:
            for piece in (chunk.choices[0].delta.tool_calls or []) if chunk.choices else []:
                if piece.id:
                    calls.append(NS(id=piece.id, function=NS(name=piece.function.name, arguments="")))
                calls[-1].function.arguments += piece.function.arguments or ""
        return NS(choices=[NS(message=NS(content=content or None, tool_calls=calls or None))])


@pytest.fixture(autouse=True)
def no_tracing():
    with tracing_context(enabled=False):
        yield


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "t.db"
    build_database(path)
    return path


def make(rounds, db, **kwargs):
    client = FakeClient(rounds, **{k: v for k, v in kwargs.items() if k in ("on_chunk", "fail_streaming")})
    agent = StreamingAgent(client=client, model="fake", db_path=db, stream=kwargs.get("stream", True))
    return agent, client


def run(agent, text="hi", cancel=None, on_sentence=None):
    spoken = []
    outcome = agent.run_turn(text, cancel or threading.Event(), on_sentence or spoken.append)
    return outcome, spoken


# ---- tests -----------------------------------------------------------------------------------------
def test_sentences_are_handed_over_while_the_answer_is_still_streaming(db):
    pieces = ["Yes, we have Pepsi. ", "The 1 liter bottle ", "is 25 pounds. ", "Anything else?"]
    agent, client = make([text_chunks(*pieces)], db)
    events = []
    outcome, _ = run(agent, on_sentence=lambda s: events.append(("sentence", s)))
    assert [e[1] for e in events] == ["Yes, we have Pepsi.", "The 1 liter bottle is 25 pounds.", "Anything else?"]
    assert outcome.sentences == [e[1] for e in events] and not outcome.cancelled
    assert outcome.llm_calls[0]["streamed"] is True and outcome.llm_calls[0]["ttft_ms"] is not None
    assert client.streams[0].closed


def test_tool_call_arguments_arriving_in_pieces_are_reassembled(db):
    agent, client = make([tool_chunks("search_products", {"query": "Pepsi 1 liter"}),
                          text_chunks("Pepsi 1 liter is 25 pounds.")], db)
    outcome, spoken = run(agent)
    assert [c.name for c in outcome.tool_calls] == ["search_products"]
    assert outcome.tool_calls[0].arguments == {"query": "Pepsi 1 liter"}
    assert outcome.tool_calls[0].result["matches"][0]["price"] == 25.0
    assert spoken == ["Pepsi 1 liter is 25 pounds."]
    roles = [m["role"] for m in client.requests[1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert client.requests[1]["messages"][-1]["tool_call_id"] == "call_1"


def test_two_tool_calls_in_one_round_are_both_run(db):
    first = NS(choices=[NS(delta=NS(content=None, tool_calls=[
        NS(index=0, id="a", function=NS(name="search_products", arguments='{"category": "Dairy"}')),
        NS(index=1, id="b", function=NS(name="search_products", arguments='{"category": "Snacks"}'))]))])
    agent, client = make([[first], text_chunks("We have dairy and snacks.")], db)
    outcome, _ = run(agent)
    assert [c.arguments["category"] for c in outcome.tool_calls] == ["Dairy", "Snacks"]
    assert len(outcome.llm_calls) == 2
    tool_messages = [m for m in client.requests[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["a", "b"]


def test_text_spoken_before_a_tool_call_is_not_lost(db):
    agent, _ = make([text_chunks("Let me check") + tool_chunks("search_products", {"query": "milk"}),
                     text_chunks("We have three kinds of milk.")], db)
    _, spoken = run(agent)
    assert spoken == ["Let me check", "We have three kinds of milk."]


def test_cancel_stops_the_stream_between_chunks(db):
    cancel = threading.Event()
    seen = []

    def on_sentence(sentence):
        seen.append(sentence)
        cancel.set()  # the customer interrupts right after the first sentence is spoken

    agent, client = make([text_chunks("First sentence is here. ", "Second sentence follows. ", "Third one.")], db)
    outcome = agent.run_turn("hi", cancel, on_sentence)
    assert outcome.cancelled and seen == ["First sentence is here."]
    assert client.streams[0].closed


def test_cancel_before_the_start_speaks_nothing(db):
    cancel = threading.Event()
    cancel.set()
    agent, _ = make([text_chunks("Never heard. ")], db)
    outcome, spoken = run(agent, cancel=cancel)
    assert outcome.cancelled and spoken == []


def test_cancel_raised_by_the_speech_callback_ends_the_turn(db):
    def on_sentence(_):
        raise TurnCancelled

    agent, _ = make([text_chunks("One sentence here. Another one.")], db)
    outcome = agent.run_turn("hi", threading.Event(), on_sentence)
    assert outcome.cancelled


def test_failed_streaming_falls_back_to_a_normal_call(db):
    agent, client = make([text_chunks("Hello there, how can I help?")], db, fail_streaming=True)
    outcome, spoken = run(agent)
    assert spoken == ["Hello there, how can I help?"] and outcome.llm_calls[0]["streamed"] is False
    assert [bool(r.get("stream")) for r in client.requests] == [True, False]


def test_stream_false_never_streams_but_still_speaks_sentence_by_sentence(db):
    agent, client = make([text_chunks("First sentence is here. Second one follows.")], db, stream=False)
    _, spoken = run(agent)
    assert spoken == ["First sentence is here.", "Second one follows."]
    assert not any(r.get("stream") for r in client.requests)


def test_an_error_after_output_started_is_not_hidden(db):
    class Boom(FakeStream):
        def __iter__(self):
            yield from text_chunks("Half an answer here. ")
            raise ConnectionError("dropped")

    agent, client = make([[]], db)
    client.chat.completions.create = lambda **kw: Boom([])
    with pytest.raises(ConnectionError):
        run(agent)


def test_empty_answer_is_retried_then_replaced_by_the_fallback(db):
    agent, client = make([[], text_chunks("We have milk and cheese.")], db)
    _, spoken = run(agent)
    assert spoken == ["We have milk and cheese."] and len(client.requests) == 2

    agent, _ = make([[], []], db)
    _, spoken = run(agent)
    assert spoken == [FALLBACK_ANSWER]


def test_history_is_committed_by_the_caller_and_can_be_corrected(db):
    agent, _ = make([text_chunks("We have milk and cheese today.")], db)
    outcome, _ = run(agent)
    assert agent.history == []                       # nothing is stored until the caller says what was heard
    index = agent.commit_turn("what do you have?", outcome.full_text)
    assert [m["role"] for m in agent.history] == ["user", "assistant"] and index == 1

    agent.replace_assistant(index, "We have milk …")
    assert agent.history[1]["content"] == "We have milk …"
    agent.replace_assistant(index, "")               # nothing was heard after all
    assert [m["role"] for m in agent.history] == ["user"]
    assert agent.commit_turn("hello?", "") is None


def test_the_next_turn_sees_only_what_was_committed(db):
    agent, client = make([text_chunks("Hello there my friend."), text_chunks("Sure thing, anything else?")], db)
    agent.commit_turn("hi", "Hello there")
    run(agent, "do you have milk")
    roles = [m["role"] for m in client.requests[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert client.requests[0]["messages"][2]["content"] == "Hello there"


def test_invalid_tool_arguments_do_not_crash_the_turn(db):
    broken = NS(choices=[NS(delta=NS(content=None, tool_calls=[NS(index=0, id="x", function=NS(name="search_products", arguments="{oops"))]))])
    agent, _ = make([[broken], text_chunks("Sorry, could you repeat that?")], db)
    outcome, spoken = run(agent)
    assert "error" in outcome.tool_calls[0].result and spoken == ["Sorry, could you repeat that?"]


def test_reasoning_effort_reaches_both_the_streaming_and_the_fallback_request(db, monkeypatch):
    from app import config

    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    agent, client = make([text_chunks("Hello there, how can I help?")], db)
    run(agent)
    assert client.requests[0]["reasoning_effort"] == "low" and client.requests[0]["stream"] is True

    agent, client = make([text_chunks("Hello there, how can I help?")], db, fail_streaming=True)
    run(agent)
    assert [r.get("reasoning_effort") for r in client.requests] == ["low", "low"]
