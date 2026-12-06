import base64
import io
import json
import wave
from types import SimpleNamespace as NS

import pytest

from app.speech.stt import GroqWhisperSTT, Transcript, build_vocabulary_prompt
from app.speech.text import clean_for_speech
from app.speech.tts import PiperTTS, SpeechResult
from app.voice_service import NO_SPEECH_REPLY, TROUBLE_REPLY, VoiceError, VoiceService
from scripts.init_db import build_database


def make_wav(seconds: float = 0.1, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(b"\x00\x00" * int(rate * seconds))
    return buffer.getvalue()


class FakeSTT:
    model = "fake-whisper"

    def __init__(self, text="do you have pepsi 1 liter", error=None):
        self.text, self.error, self.calls = text, error, []

    def transcribe(self, audio, filename="recording.webm"):
        self.calls.append((audio, filename))
        if self.error:
            raise self.error
        return Transcript(text=self.text, latency_ms=120.0)


class FakeTTS:
    def __init__(self, error=None):
        self.error, self.spoken = error, []

    def synthesize(self, text):
        self.spoken.append(text)
        if self.error:
            raise self.error
        return SpeechResult(audio_wav=make_wav(0.5), latency_ms=80.0, audio_seconds=0.5)


class FakeAgent:
    model = "fake-llm"

    def __init__(self, answer="Yes, Pepsi 1 liter is 25 pounds.", error=None):
        self.answer, self.error, self.questions, self.resets = answer, error, [], 0

    def ask(self, text):
        self.questions.append(text)
        if self.error:
            raise self.error
        return NS(
            answer=self.answer,
            tool_calls=[NS(name="search_products", arguments={"query": "Pepsi 1 liter"}, latency_ms=1.9)],
            llm_latencies_ms=[450.0, 380.0],
            total_ms=860.0,
        )

    def reset(self):
        self.resets += 1


def service(tmp_path, stt=None, tts=None, agent=None):
    return VoiceService(stt or FakeSTT(), tts or FakeTTS(), agent or FakeAgent(), log_path=tmp_path / "voice.jsonl")


# ---------------------------------------------------------------- VoiceService
def test_happy_path(tmp_path):
    stt, tts, agent = FakeSTT(), FakeTTS(), FakeAgent()
    reply = service(tmp_path, stt, tts, agent).handle(b"audio-bytes", "rec.webm")

    assert stt.calls == [(b"audio-bytes", "rec.webm")]
    assert agent.questions == ["do you have pepsi 1 liter"]
    assert reply["transcript"] == "do you have pepsi 1 liter"
    assert reply["answer"] == "Yes, Pepsi 1 liter is 25 pounds."
    assert reply["tool_calls"] == [{"name": "search_products", "arguments": {"query": "Pepsi 1 liter"}}]
    assert reply["error"] is None and reply["no_speech"] is False

    wav = base64.b64decode(reply["audio_b64"])
    with wave.open(io.BytesIO(wav)) as wav_file:
        assert wav_file.getnframes() > 0

    t = reply["timings"]
    assert (t["stt_ms"], t["agent_ms"], t["tts_ms"]) == (120, 860, 80)
    assert t["llm_ms"] == [450, 380] and t["tool_ms"] == [1.9] and t["audio_seconds"] == 0.5
    assert t["server_total_ms"] >= 0


def test_tts_receives_cleaned_text(tmp_path):
    tts = FakeTTS()
    service(tmp_path, tts=tts, agent=FakeAgent("It\u2019s 25 EGP for 1L.")).handle(b"x")
    assert tts.spoken == ["It's 25 pounds for 1 liter."]


def test_silence_skips_the_agent_and_still_speaks(tmp_path):
    agent = FakeAgent()
    reply = service(tmp_path, stt=FakeSTT(text=""), agent=agent).handle(b"x")
    assert agent.questions == []
    assert reply["no_speech"] is True and reply["answer"] == NO_SPEECH_REPLY
    assert reply["audio_b64"]


def test_stt_failure_raises_voice_error(tmp_path):
    with pytest.raises(VoiceError) as info:
        service(tmp_path, stt=FakeSTT(error=RuntimeError("groq down"))).handle(b"x")
    assert info.value.stage == "stt_failed" and "groq down" in info.value.message


def test_agent_failure_is_spoken_as_a_fallback(tmp_path):
    reply = service(tmp_path, agent=FakeAgent(error=RuntimeError("429 rate limit"))).handle(b"x")
    assert reply["answer"] == TROUBLE_REPLY
    assert "agent_failed" in reply["error"] and "429" in reply["error"]
    assert reply["audio_b64"]


def test_tts_failure_still_returns_the_text(tmp_path):
    reply = service(tmp_path, tts=FakeTTS(error=RuntimeError("no voice"))).handle(b"x")
    assert reply["audio_b64"] is None
    assert reply["answer"] == "Yes, Pepsi 1 liter is 25 pounds."
    assert "tts_failed" in reply["error"]


def test_requests_and_client_timing_are_logged(tmp_path):
    svc = service(tmp_path)
    reply = svc.handle(b"x")
    svc.log_client_timing(reply["request_id"], 1234.4)

    lines = [json.loads(line) for line in (tmp_path / "voice.jsonl").read_text().splitlines()]
    assert [line["type"] for line in lines] == ["request", "client"]
    assert lines[0]["request_id"] == lines[1]["request_id"] == reply["request_id"]
    assert lines[0]["tools"] == ["search_products"] and lines[1]["perceived_ms"] == 1234


def test_reset_and_describe(tmp_path):
    agent = FakeAgent()
    svc = service(tmp_path, agent=agent)
    svc.reset()
    assert agent.resets == 1
    assert svc.describe() == {"llm_model": "fake-llm", "stt_model": "fake-whisper"}


# ---------------------------------------------------------------- Groq Whisper wrapper
def fake_groq(response):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return response

    return NS(audio=NS(transcriptions=NS(create=create))), calls


def test_stt_sends_the_expected_request():
    client, calls = fake_groq(NS(text="  hello there  ", segments=[{"no_speech_prob": 0.01}]))
    stt = GroqWhisperSTT(client=client, model="whisper-large-v3-turbo", language="en", prompt="Names: Pepsi.")
    transcript = stt.transcribe(b"abc", "recording.webm")

    assert transcript.text == "hello there" and transcript.latency_ms >= 0
    call = calls[0]
    assert call["file"] == ("recording.webm", b"abc")
    assert (call["model"], call["language"], call["prompt"]) == ("whisper-large-v3-turbo", "en", "Names: Pepsi.")
    assert call["temperature"] == 0.0


def test_stt_without_prompt_omits_it():
    client, calls = fake_groq(NS(text="hi", segments=[]))
    GroqWhisperSTT(client=client).transcribe(b"abc")
    assert "prompt" not in calls[0]


@pytest.mark.parametrize("segments, expected", [
    ([{"no_speech_prob": 0.95}], ""),                                   # silence: dropped
    ([NS(no_speech_prob=0.97), NS(no_speech_prob=0.9)], ""),            # objects work too
    ([{"no_speech_prob": 0.95}, {"no_speech_prob": 0.05}], "text"),     # one real segment: kept
    ([], "text"),                                                       # no info: keep
])
def test_stt_drops_non_speech(segments, expected):
    client, _ = fake_groq(NS(text="text", segments=segments))
    assert GroqWhisperSTT(client=client).transcribe(b"abc").text == expected


def test_vocabulary_prompt_lists_brands_and_stays_short(tmp_path):
    db = tmp_path / "t.db"
    build_database(db)
    prompt = build_vocabulary_prompt(db)
    assert "Pepsi" in prompt and "Delta Farms" in prompt and "Green Valley" in prompt
    assert prompt.endswith(".") and len(prompt) <= 620
    terms = prompt.split("Names: ")[1].rstrip(".").split(", ")
    assert len(terms) == len(set(terms))  # no duplicate terms


# ---------------------------------------------------------------- Piper wrapper
class FakeVoice:
    def synthesize_wav(self, text, wav_file):
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * 22050)  # one second


def test_piper_wrapper_returns_a_valid_wav():
    speech = PiperTTS(voice=FakeVoice()).synthesize("Hello.")
    assert speech.audio_wav[:4] == b"RIFF"
    assert speech.audio_seconds == pytest.approx(1.0)
    assert speech.latency_ms >= 0


def test_missing_voice_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="scripts.download_voice"):
        PiperTTS(voice_name="nope", voices_dir=tmp_path)


# ---------------------------------------------------------------- HTTP layer (skipped without httpx)
def http_client(svc):
    """FastAPI's test client needs httpx2 (newer) or httpx (older); skip these tests if neither is installed."""
    try:
        import httpx2  # noqa: F401
    except ImportError:
        pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from app.main import create_app

    return TestClient(create_app(svc))


def test_http_endpoints(tmp_path):
    client = http_client(service(tmp_path))

    assert "FreshMart" in client.get("/").text
    assert client.get("/api/health").json() == {"ok": True, "llm_model": "fake-llm", "stt_model": "fake-whisper"}

    ok = client.post("/api/voice", files={"audio": ("recording.webm", b"123", "audio/webm")})
    body = ok.json()
    assert ok.status_code == 200 and body["answer"].startswith("Yes") and body["audio_b64"]

    assert client.post("/api/voice", files={"audio": ("recording.webm", b"", "audio/webm")}).status_code == 400
    assert client.post("/api/reset").json() == {"ok": True}
    assert client.post("/api/client-timing", json={"request_id": body["request_id"], "perceived_ms": 900}).json() == {"ok": True}


def test_http_stt_failure_is_a_502(tmp_path):
    client = http_client(service(tmp_path, stt=FakeSTT(error=RuntimeError("groq down"))))
    response = client.post("/api/voice", files={"audio": ("recording.webm", b"123", "audio/webm")})
    assert response.status_code == 502
    assert response.json() == {"error": "stt_failed", "message": "groq down"}
