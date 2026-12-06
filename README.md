# FreshMart Supermarket Voice Assistant

FreshMart is a turn-based supermarket assistant. A customer records a question in
the browser and presses Stop; the app transcribes the recording, answers product
questions using the local catalog, and plays a spoken response. The browser also
includes a searchable product catalog panel.

Speech recognition uses Groq Whisper. Speech synthesis runs locally with Piper.
The LLM provider can be Groq or an OpenAI-compatible Ollama endpoint.

## Features

- Voice question -> speech-to-text -> LLM agent -> text-to-speech workflow.
- Product search and details backed by SQLite, with fuzzy matching, aliases,
  product-size matching, stock, and category/brand filters.
- A browser UI for recording questions, playing answers, and browsing products.
- Conversation reset, health endpoint, upload validation, and stage-by-stage
  voice latency measurements.
- Live model evaluation and an uploader for a 28-example LangSmith
  `product-catalog-eval` dataset.
- Optional LangSmith tracing for agent turns, model calls, tools, and evaluation
  case IDs.

## Requirements

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/)
- A Groq API key for speech recognition; also needed for the LLM when using
  `LLM_PROVIDER=groq`
- [Ollama](https://ollama.com/) and the configured model if using
  `LLM_PROVIDER=ollama`

## Setup

From the repository root, install dependencies and create your environment file:

```powershell
uv sync
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`. This is required for Whisper speech recognition
even when the LLM provider is Ollama. The default LLM provider is Groq. For
Ollama, set `LLM_PROVIDER=ollama`, ensure Ollama is running, and make the model
in `OLLAMA_MODEL` available locally.

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | LLM provider: `groq` or `ollama` |
| `GROQ_API_KEY` | (unset) | Groq API key for Whisper and, when selected, the LLM |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq chat model |
| `GROQ_MAX_RETRIES` | `2` | SDK retries for Groq requests |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Ollama OpenAI-compatible endpoint |
| `OLLAMA_MODEL` | `qwen2.5:3b-instruct-q3_K_S` | Local chat model |
| `STT_MODEL` | `whisper-large-v3-turbo` | Groq speech-to-text model |
| `STT_LANGUAGE` | `en` | Whisper language code |
| `TTS_VOICE` | `en_US-lessac-medium` | Piper voice name |
| `VOICES_DIR` | `data/voices` | Location of downloaded Piper voice files |
| `DB_PATH` | `data/supermarket.db` | SQLite database path |
| `VOICE_LOG_PATH` | `evaluation/results/voice_requests.jsonl` | Voice request and latency log |
| `LANGSMITH_TRACING` | `false` | Set to `true` to enable LangSmith traces |
| `LANGSMITH_API_KEY` | (unset) | LangSmith API key |
| `LANGSMITH_PROJECT` | `supermarket-voice-agent` | LangSmith project name |

## Prepare the product database and voice

Create the SQLite database from the seed catalog:

```powershell
uv run python -m scripts.init_db
```

This command drops and recreates the products table. Re-running it replaces
database changes with the rows in `data/products.json`.

Download the default Piper voice (about 60 MB):

```powershell
uv run python -m scripts.download_voice
```

The downloaded model is kept under `data/voices/` and ignored by Git.

## Run the voice app

Start the FastAPI server from the repository root:

```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [http://localhost:8000](http://localhost:8000). Record a question and press
Stop to submit it; responses are turn-based rather than streaming.

Available routes:

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/` | Browser app |
| `GET` | `/api/health` | Service and model status |
| `GET` | `/api/products` | Product catalog for the browser |
| `POST` | `/api/voice` | Transcribe audio and return answer/audio |
| `POST` | `/api/reset` | Clear conversation history |
| `POST` | `/api/client-timing` | Record browser-perceived response latency |

The voice endpoint accepts an audio file up to 10 MiB. The database must be
initialized and the Piper voice downloaded before starting the server.

## Run the text chat

```powershell
uv run python -m scripts.chat_cli
```

Type `reset` to clear the conversation or `quit` to exit.

## Evaluation and observability

Run the local automated tests:

```powershell
uv run pytest
```

Run the 21-case live Groq evaluation (requires a Groq API key):

```powershell
uv run python -m evaluation.run_eval
uv run python -m evaluation.run_eval --only pepsi_1l_price_stock
uv run python -m evaluation.run_eval --tpm 5000
```

The default 6,500-token/minute budget intentionally pauses between cases to
reduce Groq rate-limit errors. Use `--tpm 0` to disable pacing if your quota
allows it; this can result in HTTP 429 responses. Results are saved to
`evaluation/results/latest.json`.

Upload or refresh the product catalog evaluation dataset:

```powershell
uv run python -m evaluation.upload_product_dataset
```

This requires `LANGSMITH_API_KEY`. The uploader creates or updates the
`product-catalog-eval` dataset with product cases, stock edge cases, alias
queries, and duplicate-name coverage.

LangSmith tracing is off by default. To enable it, set
`LANGSMITH_TRACING=true` and provide `LANGSMITH_API_KEY` in `.env`. Traces
include customer questions, answers, and tool inputs/outputs, and are uploaded
to LangSmith.

After using the voice app, summarize its latency log:

```powershell
uv run python -m scripts.voice_latency_report
```

The report includes P50/P90/P95 and maximum values for speech-to-text, agent,
text-to-speech, server total, and browser-perceived latency when available.

## Project layout

```text
app/
  agent/       LLM provider selection and conversational agent
  database/    SQLite schema and connection helpers
  speech/      Groq Whisper STT, Piper TTS, speech text cleanup and settings
  static/      Browser voice assistant and catalog UI
  catalog.py   Product listing for the browser
  main.py      FastAPI routes and application startup
  voice_service.py
data/
  products.json  Seed product catalog
scripts/
  chat_cli.py
  download_voice.py
  init_db.py
  voice_latency_report.py
evaluation/
  run_eval.py
  upload_product_dataset.py
  test_cases.json
tests/
  Product, agent, speech-text, dataset, and voice-service tests
```
