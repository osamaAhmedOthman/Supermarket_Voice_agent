"""FastAPI app: serves the browser page and the voice API.

Run from the project root:   uv run uvicorn app.main:app --port 8000
Then open http://localhost:8000
"""
from __future__ import annotations

import logging
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.catalog import list_products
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


def create_app(service: VoiceService | None = None, db_path: str | Path | None = None) -> FastAPI:
    state = {"service": service}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["service"] is None:
            state["service"] = build_default_service()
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
