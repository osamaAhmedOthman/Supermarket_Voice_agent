"""The /ws/conversation endpoint, driven like a browser would, with a fake agent behind it."""
import base64
import json

import pytest
from langsmith import tracing_context

from app.conversation import ConversationSession
from app.main import create_app
from app.turn.detector import HybridTurnDetector
from tests.test_conversation import FakeSTT, FakeTTS, ScriptedAgent


@pytest.fixture(autouse=True)
def no_tracing():
    with tracing_context(enabled=False):
        yield


def client_for(stt, agent, sessions=None):
    try:
        import httpx2  # noqa: F401
    except ImportError:
        pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    def factory(send):
        session = ConversationSession(send, stt, FakeTTS(), agent, HybridTurnDetector(), hold_seconds=5)
        if sessions is not None:
            sessions.append(session)
        return session

    return TestClient(create_app(session_factory=factory))


def utterance(**extra):
    return json.dumps({"type": "utterance", "audio_b64": base64.b64encode(b"wav").decode(), **extra})


def receive_until(ws, kind, limit=20):
    seen = []
    for _ in range(limit):
        message = ws.receive_json()
        seen.append(message)
        if message["type"] == kind:
            return seen
    raise AssertionError(f"never got {kind}: {[m['type'] for m in seen]}")


def test_the_browser_gets_its_settings_then_a_full_spoken_turn():
    client = client_for(FakeSTT("Do you have Pepsi?"), ScriptedAgent(["Yes, we have Pepsi.", "It is 25 pounds."]))
    with client.websocket_connect("/ws/conversation") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["vad_silence_ms"] > 0 and ready["barge_in_ms"] > 0 and ready["conversation_id"]
        ws.send_text(utterance())
        seen = receive_until(ws, "turn_done")
    assert [m["type"] for m in seen] == ["transcript", "turn_decision", "audio", "audio", "turn_done"]
    assert seen[2]["text"] == "Yes, we have Pepsi." and seen[-1]["spoken_text"] == "Yes, we have Pepsi. It is 25 pounds."


def test_bad_messages_get_an_error_and_the_conversation_goes_on():
    client = client_for(FakeSTT("Hi."), ScriptedAgent(["Hello there, how can I help?"]))
    with client.websocket_connect("/ws/conversation") as ws:
        ws.receive_json()
        ws.send_text("this is not json")
        assert ws.receive_json()["stage"] == "protocol"
        ws.send_text("[1, 2]")
        assert ws.receive_json()["stage"] == "protocol"
        ws.send_text(json.dumps({"type": "ping"}))
        assert ws.receive_json()["type"] == "pong"
        ws.send_text(utterance())
        assert receive_until(ws, "turn_done")


def test_a_barge_in_over_the_socket_ends_the_turn_with_what_was_heard():
    client = client_for(FakeSTT("Do you have milk?"), ScriptedAgent(["We have milk from Delta Farms today.", "Anything else?"], hold_after=0))
    with client.websocket_connect("/ws/conversation") as ws:
        ws.receive_json()
        ws.send_text(utterance())
        receive_until(ws, "audio")
        ws.send_text(json.dumps({"type": "barge_in", "played": [{"seq": 0, "fraction": 0.5}]}))
        done = receive_until(ws, "turn_done")[-1]
    assert done["interrupted"] is True and done["spoken_text"].endswith("\u2026")


def test_closing_the_socket_closes_the_session():
    sessions = []
    client = client_for(FakeSTT(), ScriptedAgent(["x"]), sessions)
    with client.websocket_connect("/ws/conversation") as ws:
        ws.receive_json()
    assert len(sessions) == 1


def test_without_a_session_factory_the_socket_explains_itself():
    try:
        import httpx2  # noqa: F401
    except ImportError:
        pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    with TestClient(create_app()).websocket_connect("/ws/conversation") as ws:
        assert ws.receive_json()["stage"] == "not_ready"
