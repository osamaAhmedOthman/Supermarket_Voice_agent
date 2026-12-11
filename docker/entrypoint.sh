#!/bin/sh
set -eu

: "${DB_PATH:=/state/supermarket.db}"
: "${VOICES_DIR:=/state/voices}"
: "${VOICE_LOG_PATH:=/state/results/voice_requests.jsonl}"
: "${TTS_VOICE:=en_US-lessac-medium}"
export DB_PATH VOICES_DIR VOICE_LOG_PATH TTS_VOICE

mkdir -p "$(dirname "$DB_PATH")" "$VOICES_DIR" "$(dirname "$VOICE_LOG_PATH")"

if [ ! -s "$DB_PATH" ]; then
    if [ -s /app/data/supermarket.db ]; then
        echo "Copying the bundled product database..."
        cp /app/data/supermarket.db "$DB_PATH"
    else
        echo "Initializing the product database..."
        python -m scripts.init_db
    fi
fi

if [ ! -s "$VOICES_DIR/$TTS_VOICE.onnx" ] || [ ! -s "$VOICES_DIR/$TTS_VOICE.onnx.json" ]; then
    echo "Downloading Piper voice '$TTS_VOICE'..."
    python -m scripts.download_voice
fi

exec uvicorn app.main:app --host 0.0.0.0 --port 8000
