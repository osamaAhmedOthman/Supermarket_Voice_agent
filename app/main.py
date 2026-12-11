"""FastAPI app: serves the browser page and the voice API.

Run from the project root:   uv run uvicorn app.main:app --port 8000
Then open http://localhost:8000
"""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.catalog import list_products
from app.conversation import ConversationSession
from app.speech import settings
from app.voice_service import VoiceError, VoiceService

STATIC_DIR = Path(__file__).parent / "static"


class ClientTiming(BaseModel):
    request_id: str
    perceived_ms: float


def build_default_service() -> VoiceService:
    """Loads everything once at startup: Groq Whisper client, Piper voice, the agent."""
    from app.agent import SupermarketAgent
    from app.speech.stt import GroqWhisperSTT, build_vocabulary_prompt
    from app.speech.tts import PiperTTS

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    stt = GroqWhisperSTT(prompt=build_vocabulary_prompt())
    tts = PiperTTS()
    tts.synthesize("Hello.")  # warm-up, so the first real answer is not slower
    agent = SupermarketAgent()
    logging.getLogger("voice").info("Ready. LLM=%s STT=%s TTS=%s", agent.model, stt.model, settings.TTS_VOICE)
    return VoiceService(stt=stt, tts=tts, agent=agent, log_path=settings.VOICE_LOG_PATH)


def build_session_factory(service: VoiceService):
    """Returns factory(send) -> ConversationSession. One session (and one history) per browser connection."""
    from app.agent.streaming_agent import StreamingAgent
    from app.turn.detector import HybridTurnDetector, LLMTurnClassifier

    def make_detector() -> HybridTurnDetector:
        if settings.TURN_DETECTOR == "rules":
            return HybridTurnDetector(None)
        model = settings.TURN_MODEL or service.agent.model
        return HybridTurnDetector(LLMTurnClassifier(service.agent.client, model))

    def factory(send) -> ConversationSession:
        agent = StreamingAgent(stream=settings.STREAMING_LLM)
        return ConversationSession(
            send, service.stt, service.tts, agent, make_detector(),
            hold_seconds=settings.HOLD_SECONDS, max_holds=settings.MAX_HOLDS, log_path=settings.VOICE_LOG_PATH,
            audio_dump_dir=settings.AUDIO_DUMP_DIR or None,
        )

    return factory


def create_app(service: VoiceService | None = None, db_path: str | Path | None = None, session_factory=None) -> FastAPI:
    state = {"service": service, "session_factory": session_factory}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["service"] is None:
            state["service"] = build_default_service()
            if state["session_factory"] is None:
                state["session_factory"] = build_session_factory(state["service"])
        yield

    app = FastAPI(title="FreshMart Voice Assistant", lifespan=lifespan)

    def get_service() -> VoiceService:
        if state["service"] is None:
            raise HTTPException(status_code=503, detail="The voice service is not ready yet.")
        return state["service"]

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/products")
    def products():
        try:
            return list_products(db_path)
        except sqlite3.OperationalError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Product database not ready ({exc}). Run: uv run python -m scripts.init_db",
            )

    @app.get("/api/health")
    def health():
        return {"ok": True, **get_service().describe()}

    @app.post("/api/voice")
    def voice(audio: UploadFile = File(...)):
        data = audio.file.read()
        if not data:
            raise HTTPException(status_code=400, detail="The recording is empty.")
        if len(data) > settings.MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="The recording is too large.")
        try:
            return get_service().handle(data, audio.filename or "recording.webm")
        except VoiceError as exc:
            return JSONResponse(status_code=502, content={"error": exc.stage, "message": exc.message})

    @app.websocket("/ws/conversation")
    async def conversation(websocket: WebSocket):
        await websocket.accept()
        factory = state["session_factory"]
        if factory is None:
            await websocket.send_json({"type": "error", "stage": "not_ready", "message": "The voice service is not ready yet."})
            await websocket.close()
            return

        session = factory(websocket.send_json)
        await websocket.send_json({
            "type": "ready", "conversation_id": session.conversation_id,
            "vad_silence_ms": settings.VAD_SILENCE_MS, "barge_in_ms": settings.BARGE_IN_MS,
        })

        async def guarded(message: dict) -> None:
            try:
                await session.handle_message(message)
            except Exception as exc:  # never let one bad message kill the conversation
                logging.getLogger("conversation").exception("Message handling failed")
                try:
                    await websocket.send_json({"type": "error", "stage": "internal", "message": str(exc)})
                except Exception:
                    pass

        background: set[asyncio.Task] = set()
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    message = json.loads(raw)
                    if not isinstance(message, dict):
                        raise ValueError("a message must be a JSON object")
                except ValueError as exc:
                    await websocket.send_json({"type": "error", "stage": "protocol", "message": f"Bad message: {exc}"})
                    continue
                if message.get("type") == "utterance":
                    # Processed in the background, in order, so a barge-in can still be handled while we transcribe.
                    task = asyncio.create_task(guarded(message))
                    background.add(task)
                    task.add_done_callback(background.discard)
                else:
                    await guarded(message)
        except WebSocketDisconnect:
            pass
        finally:
            for task in background:
                task.cancel()
            await session.close()

    @app.post("/api/reset")
    def reset():
        get_service().reset()
        return {"ok": True}

    @app.post("/api/client-timing")
    def client_timing(timing: ClientTiming):
        get_service().log_client_timing(timing.request_id, timing.perceived_ms)
        return {"ok": True}

    # The page's stylesheet and scripts: /static/css/style.css, /static/js/app.js, /static/js/catalog.js
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


app = create_app()
