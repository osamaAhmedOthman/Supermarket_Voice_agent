import asyncio
import base64
import json
import threading
import time

import pytest
from langsmith import tracing_context

from app.agent.streaming_agent import StreamedTurn, StreamingAgent, TurnCancelled
from app.conversation import ConversationSession, heard_text
from app.speech.stt import Transcript
from app.speech.tts import SpeechResult
from app.turn.detector import HybridTurnDetector


@pytest.fixture(autouse=True)
def no_tracing():
    with tracing_context(enabled=False):
        yield


# ---------------------------------------------------------------- fakes
class FakeSTT:
    def __init__(self, *texts, error=None):
        self.texts, self.error, self.calls = list(texts), error, 0

    def transcribe(self, audio, filename="x.wav"):
        self.calls += 1
        if self.error:
            raise self.error
        return Transcript(text=self.texts.pop(0), latency_ms=50.0)


class FakeTTS:
    def __init__(self):
        self.spoken = []

    def synthesize(self, text):
        self.spoken.append(text)
        return SpeechResult(audio_wav=b"RIFF....WAVE", latency_ms=10.0, audio_seconds=1.0)


class ScriptedAgent:
    """Same interface as StreamingAgent, with a script instead of an LLM."""

    def __init__(self, sentences, hold_after=None, error=None):
        self.sentences, self.hold_after, self.error = sentences, hold_after, error
        self.questions, self.history = [], []

    def run_turn(self, user_text, cancel, on_sentence):
        self.questions.append(user_text)
        if self.error:
            raise self.error
        outcome = StreamedTurn()
        try:
            for index, sentence in enumerate(self.sentences):
                if cancel.is_set():
                    raise TurnCancelled
                outcome.sentences.append(sentence)
                on_sentence(sentence)
                if self.hold_after == index:  # pause here until the customer interrupts
                    deadline = time.time() + 5
                    while not cancel.is_set() and time.time() < deadline:
                        time.sleep(0.005)
        except TurnCancelled:
            outcome.cancelled = True
        return outcome

    commit_turn = StreamingAgent.commit_turn
    replace_assistant = StreamingAgent.replace_assistant

    def reset(self):
        self.history = []


class Harness:
    def __init__(self, stt, agent, tts=None, **kwargs):
        self.sent = []
        self.stt, self.agent, self.tts = stt, agent, tts or FakeTTS()
        self.session = ConversationSession(self._send, self.stt, self.tts, agent, HybridTurnDetector(), **kwargs)

    async def _send(self, message):
        self.sent.append(message)

    def of(self, kind):
        return [m for m in self.sent if m["type"] == kind]

    async def utterance(self, **extra):
        await self.session.handle_message({"type": "utterance", "audio_b64": base64.b64encode(b"wav").decode(), **extra})

    async def wait_for(self, kind, count=1, timeout=3.0):
        deadline = time.time() + timeout
        while len(self.of(kind)) < count:
            assert time.time() < deadline, f"timed out waiting for {kind}; got {[m['type'] for m in self.sent]}"
            await asyncio.sleep(0.005)

    async def finish_turn(self):
        if self.session.turn and self.session.turn.task:
            await self.session.turn.task


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- heard_text
def test_heard_text_full_partial_and_nothing():
    sentences = ["We have milk.", "It costs thirty eight pounds today.", "Want some?"]
    assert heard_text(sentences, [{"seq": 0, "fraction": 1}, {"seq": 1, "fraction": 1}, {"seq": 2, "fraction": 1}], False) == " ".join(sentences)
    assert heard_text(sentences, [{"seq": 0, "fraction": 1.0}, {"seq": 1, "fraction": 0.5}], True) == "We have milk. It costs thirty \u2026"
    assert heard_text(sentences, [{"seq": 0, "fraction": 0.99}], True) == "We have milk. \u2026"
    assert heard_text(sentences, [{"seq": 0, "fraction": 0.02}], True) == ""
    assert heard_text(sentences, None, True) == ""
    assert heard_text(sentences, [{"seq": 0, "fraction": 1}, {"seq": 2, "fraction": 1}], False).endswith("milk. \u2026")  # a gap ends the heard text


def test_heard_text_ignores_nonsense_and_keeps_at_least_one_word():
    assert heard_text(["Hello there friend."], [{"seq": "x"}, "junk", {"seq": 0, "fraction": "0.1"}], True) == "Hello \u2026"
    assert heard_text(["Hello there friend."], [{"seq": 0, "fraction": 7}], False) == "Hello there friend."


# ---------------------------------------------------------------- a normal turn
def test_a_complete_utterance_runs_a_turn_and_streams_audio():
    async def scenario():
        h = Harness(FakeSTT("Do you have Pepsi 1L?"), ScriptedAgent(["Yes, we have Pepsi 1L.", "It is 25 EGP."]))
        await h.utterance()
        await h.finish_turn()
        return h

    h = run(scenario())
    kinds = [m["type"] for m in h.sent]
    assert kinds[:2] == ["transcript", "turn_decision"] and kinds.count("audio") == 2 and kinds[-1] == "turn_done"
    audio = h.of("audio")
    assert [a["seq"] for a in audio] == [0, 1] and audio[0]["text"] == "Yes, we have Pepsi 1L."
    assert h.tts.spoken == ["Yes, we have Pepsi 1 liter.", "It is 25 pounds."]       # speech is cleaned, display is not
    done = h.of("turn_done")[0]
    assert done["interrupted"] is False and done["spoken_text"] == "Yes, we have Pepsi 1L. It is 25 EGP."
    assert done["timings"]["first_audio_ms"] is not None and done["timings"]["stt_ms"] >= 0
    assert [m["role"] for m in h.agent.history] == ["user", "assistant"]
    assert h.agent.history[0]["content"] == "Do you have Pepsi 1L?"


def test_silence_and_stt_errors_do_not_start_a_turn():
    async def scenario():
        quiet = Harness(FakeSTT(""), ScriptedAgent(["x"]))
        await quiet.utterance()
        broken = Harness(FakeSTT(error=RuntimeError("groq down")), ScriptedAgent(["x"]))
        await broken.utterance()
        return quiet, broken

    quiet, broken = run(scenario())
    assert [m["type"] for m in quiet.sent] == ["no_speech"] and quiet.agent.questions == []
    assert broken.of("error")[0]["stage"] == "stt_failed" and broken.agent.questions == []


# ---------------------------------------------------------------- unfinished sentences
def test_an_unfinished_sentence_waits_and_the_pieces_are_joined():
    async def scenario():
        h = Harness(FakeSTT("I want two", "salted chips, please."), ScriptedAgent(["Two salted chips are 20 pounds."]), hold_seconds=5)
        await h.utterance()
        first = list(h.sent)
        await h.utterance()
        await h.finish_turn()
        await h.session.close()
        return h, first

    h, first = run(scenario())
    assert [m["type"] for m in first] == ["transcript", "turn_decision", "listening_more"]
    assert first[-1]["text"] == "I want two" and h.agent.questions == ["I want two salted chips, please."]
    assert h.of("transcript")[1]["combined"] == "I want two salted chips, please."
    assert h.stt.calls == 2


def test_it_does_not_wait_forever():
    async def scenario():
        h = Harness(FakeSTT("I want two"), ScriptedAgent(["Which product would you like?"]), hold_seconds=0.05)
        await h.utterance()
        await h.wait_for("turn_done")
        return h

    h = run(scenario())
    assert h.agent.questions == ["I want two"]
    assert h.of("turn_decision")[-1]["reason"] == "waited_long_enough"


def test_after_max_holds_it_answers_anyway():
    async def scenario():
        h = Harness(FakeSTT("I want", "and", "the"), ScriptedAgent(["Which product?"]), hold_seconds=5, max_holds=2)
        for _ in range(3):
            await h.utterance()
        await h.finish_turn()
        await h.session.close()
        return h

    h = run(scenario())
    assert len(h.of("listening_more")) == 2 and h.agent.questions == ["I want and the"]


# ---------------------------------------------------------------- interruption
def test_barge_in_while_the_agent_is_still_writing_keeps_only_what_was_heard():
    async def scenario():
        agent = ScriptedAgent(["We have milk from Delta Farms.", "It costs thirty eight pounds.", "Anything else?"], hold_after=0)
        h = Harness(FakeSTT("Do you have milk?"), agent)
        await h.utterance()
        await h.wait_for("audio")
        await h.session.handle_message({"type": "barge_in", "played": [{"seq": 0, "fraction": 0.5}]})
        return h

    h = run(scenario())
    assert len(h.of("audio")) == 1                                     # nothing was sent after the interruption
    done = h.of("turn_done")[0]
    assert done["interrupted"] is True and done["spoken_text"] == "We have milk \u2026"
    assert [m["role"] for m in h.agent.history] == ["user", "assistant"]
    assert h.agent.history[1]["content"] == "We have milk \u2026"


def test_barge_in_before_anything_was_heard_keeps_only_the_question():
    async def scenario():
        h = Harness(FakeSTT("Do you have milk?"), ScriptedAgent(["We have milk today.", "More?"], hold_after=0))
        await h.utterance()
        await h.wait_for("audio")
        await h.session.handle_message({"type": "barge_in", "played": [{"seq": 0, "fraction": 0.0}]})
        return h

    h = run(scenario())
    assert [m["role"] for m in h.agent.history] == ["user"] and h.of("turn_done")[0]["spoken_text"] == ""


def test_barge_in_after_the_answer_was_written_trims_the_history():
    async def scenario():
        h = Harness(FakeSTT("What do you have?"), ScriptedAgent(["We have milk and cheese.", "Also yogurt and chips today."]))
        await h.utterance()
        await h.finish_turn()
        assert h.agent.history[1]["content"] == "We have milk and cheese. Also yogurt and chips today."
        await h.session.handle_message({"type": "barge_in", "played": [{"seq": 0, "fraction": 1.0}, {"seq": 1, "fraction": 0.4}]})
        return h

    h = run(scenario())
    assert h.agent.history[1]["content"] == "We have milk and cheese. Also yogurt \u2026"
    assert [m["interrupted"] for m in h.of("turn_done")] == [False, True]


def test_barge_in_after_everything_was_heard_changes_nothing():
    async def scenario():
        h = Harness(FakeSTT("Hi."), ScriptedAgent(["Hello there, how can I help?"]))
        await h.utterance()
        await h.finish_turn()
        await h.session.handle_message({"type": "barge_in", "played": [{"seq": 0, "fraction": 1.0}]})
        return h

    h = run(scenario())
    assert h.agent.history[1]["content"] == "Hello there, how can I help?" and len(h.of("turn_done")) == 1


def test_a_second_barge_in_for_the_same_turn_is_ignored():
    async def scenario():
        h = Harness(FakeSTT("Do you have milk?"), ScriptedAgent(["We have milk today.", "More?"], hold_after=0))
        await h.utterance()
        await h.wait_for("audio")
        for _ in range(2):
            await h.session.handle_message({"type": "barge_in", "played": [{"seq": 0, "fraction": 1.0}]})
        return h

    h = run(scenario())
    assert len(h.of("turn_done")) == 1 and [m["role"] for m in h.agent.history] == ["user", "assistant"]


def test_speaking_over_the_agent_without_a_barge_in_message_still_stops_it():
    async def scenario():
        agent = ScriptedAgent(["We have milk today for you.", "And cheese too."], hold_after=0)
        h = Harness(FakeSTT("Do you have milk?", "No, thank you."), agent)
        await h.utterance()
        await h.wait_for("audio")
        agent.hold_after = None
        agent.sentences = ["You are welcome."]
        await h.utterance(played=[{"seq": 0, "fraction": 0.5}])
        await h.finish_turn()
        return h

    h = run(scenario())
    first_done, second_done = h.of("turn_done")
    assert first_done["interrupted"] is True and first_done["spoken_text"] == "We have milk \u2026"
    assert second_done["interrupted"] is False
    assert [m["content"] for m in h.agent.history] == ["Do you have milk?", "We have milk \u2026", "No, thank you.", "You are welcome."]


def test_barge_in_with_nothing_to_interrupt_is_harmless():
    async def scenario():
        h = Harness(FakeSTT(), ScriptedAgent(["x"]))
        await h.session.handle_message({"type": "barge_in", "played": []})
        return h

    assert run(scenario()).sent == []


# ---------------------------------------------------------------- failures and housekeeping
def test_agent_failure_is_spoken_and_not_remembered():
    async def scenario():
        h = Harness(FakeSTT("Do you have milk?"), ScriptedAgent([], error=RuntimeError("429")))
        await h.utterance()
        await h.finish_turn()
        return h

    h = run(scenario())
    assert "having trouble" in h.of("audio")[0]["text"]
    assert "agent_failed" in h.of("turn_done")[0]["error"] and h.agent.history == []


def test_reset_stops_the_turn_and_forgets_everything():
    async def scenario():
        h = Harness(FakeSTT("I want", "Do you have milk?"), ScriptedAgent(["a b c d e f g h i j."]), hold_seconds=5)
        await h.utterance()
        await h.session.reset()
        assert h.session.pending_text == "" and h.agent.history == []
        await h.session.close()
        return h

    assert run(scenario()).of("reset_done")


def test_unknown_messages_get_an_error_and_pings_get_a_pong():
    async def scenario():
        h = Harness(FakeSTT(), ScriptedAgent(["x"]))
        await h.session.handle_message({"type": "dance"})
        await h.session.handle_message({"type": "ping"})
        return h

    h = run(scenario())
    assert h.of("error")[0]["stage"] == "protocol" and h.of("pong")


def test_turns_and_client_metrics_are_logged(tmp_path):
    async def scenario():
        h = Harness(FakeSTT("Hi."), ScriptedAgent(["Hello there, how can I help?"]), log_path=tmp_path / "log.jsonl")
        await h.utterance()
        await h.finish_turn()
        await h.session.handle_message({"type": "metrics", "turn": 1, "perceived_ms": 1234})

    run(scenario())
    lines = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [line["type"] for line in lines] == ["turn", "client"]
    assert lines[0]["timings"]["first_audio_ms"] is not None and lines[1]["perceived_ms"] == 1234


# ---------------------------------------------------------------- with the real streaming agent
def test_end_to_end_with_the_real_streaming_agent(tmp_path):
    from types import SimpleNamespace as NS

    from scripts.init_db import build_database

    db = tmp_path / "t.db"
    build_database(db)

    def chunks(*pieces):
        return [NS(choices=[NS(delta=NS(content=p, tool_calls=None))]) for p in pieces]

    tool = [NS(choices=[NS(delta=NS(content=None, tool_calls=[NS(index=0, id="c1", function=NS(
        name="search_products", arguments=json.dumps({"query": "Pepsi 1 liter"})))]))])]
    rounds = [tool, chunks("Yes, Pepsi 1 liter is 25 pounds. ", "Anything else?")]
    client = NS(chat=NS(completions=NS(create=lambda **kw: iter(rounds.pop(0)))))

    async def scenario():
        agent = StreamingAgent(client=client, model="fake", db_path=db)
        h = Harness(FakeSTT("Do you have Pepsi 1 liter?"), agent)
        await h.utterance()
        await h.finish_turn()
        return h

    h = run(scenario())
    done = h.of("turn_done")[0]
    assert done["tools"] == ["search_products"] and done["spoken_text"] == "Yes, Pepsi 1 liter is 25 pounds. Anything else?"
    assert [a["text"] for a in h.of("audio")] == ["Yes, Pepsi 1 liter is 25 pounds.", "Anything else?"]
    assert len(done["timings"]["llm_ms"]) == 2


def test_a_barge_in_and_a_new_utterance_arriving_together_commit_the_turn_once():
    async def scenario():
        agent = ScriptedAgent(["We have milk today for you.", "More?"], hold_after=0)
        h = Harness(FakeSTT("Do you have milk?", "No thanks."), agent)
        await h.utterance()
        await h.wait_for("audio")
        agent.hold_after, agent.sentences = None, ["Okay."]
        await asyncio.gather(
            h.session.handle_message({"type": "barge_in", "played": [{"seq": 0, "fraction": 0.5}]}),
            h.utterance(),
        )
        await h.finish_turn()
        return h

    h = run(scenario())
    assert [m["content"] for m in h.agent.history] == ["Do you have milk?", "We have milk \u2026", "No thanks.", "Okay."]
    assert len([m for m in h.of("turn_done") if m["interrupted"]]) == 1


def test_utterances_can_be_saved_for_debugging_the_microphone(tmp_path):
    async def scenario():
        h = Harness(FakeSTT("Do you have Pepsi?", ""), ScriptedAgent(["Yes, we have Pepsi."]), audio_dump_dir=tmp_path / "dump")
        await h.utterance()
        await h.finish_turn()
        await h.utterance()
        return h

    h = run(scenario())
    files = sorted((tmp_path / "dump").glob("*.wav"))
    assert [f.read_bytes() for f in files] == [b"wav", b"wav"]
    rows = [json.loads(line) for line in (tmp_path / "dump" / "transcripts.jsonl").read_text().splitlines()]
    assert [r["text"] for r in rows] == ["Do you have Pepsi?", ""] and rows[0]["file"] == files[0].name
    assert files[0].name.startswith(h.session.conversation_id)


def test_nothing_is_saved_unless_asked(tmp_path):
    async def scenario():
        h = Harness(FakeSTT("Hi."), ScriptedAgent(["Hello there, how can I help?"]))
        await h.utterance()
        await h.finish_turn()

    run(scenario())
    assert list(tmp_path.iterdir()) == []


def test_every_turn_leaves_a_timing_line_in_the_terminal(caplog):
    import logging

    caplog.set_level(logging.INFO, logger="conversation")

    async def scenario():
        h = Harness(FakeSTT("Hi."), ScriptedAgent(["Hello there, how can I help?"]))
        await h.utterance()
        await h.finish_turn()

    run(scenario())
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("turn 1"))
    assert "stt=" in line and "first_audio=" in line and "'Hi.'" in line and "INTERRUPTED" not in line
