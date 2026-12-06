"""Download the Piper voice once (about 60 MB).   Run: uv run python -m scripts.download_voice

Change the voice with TTS_VOICE in .env (names: https://github.com/OHF-voice/piper1-gpl/blob/main/docs/VOICES.md).
"""
from app.speech import settings

from piper_tts.download_voices import download_voice


def main() -> None:
    settings.VOICES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading voice '{settings.TTS_VOICE}' into {settings.VOICES_DIR} ...")
    download_voice(settings.TTS_VOICE, settings.VOICES_DIR)

    model = settings.VOICES_DIR / f"{settings.TTS_VOICE}.onnx"
    config_file = settings.VOICES_DIR / f"{settings.TTS_VOICE}.onnx.json"
    missing = [str(path) for path in (model, config_file) if not path.exists()]
    if missing:
        raise SystemExit(f"Download incomplete, missing: {', '.join(missing)}")
    print(f"Voice ready: {model}")


if __name__ == "__main__":
    main()
