# FreshMart Supermarket Voice Assistant

FreshMart is a voice-first supermarket assistant with two ways to talk: a
hands-free live conversation, or push-to-talk recording. It transcribes customer
speech, answers product questions using the local catalog, and speaks its
response. The browser also includes a searchable product catalog panel.

Speech recognition uses Groq Whisper and speech synthesis runs locally with
Piper. The product agent can use Groq or an OpenAI-compatible Ollama endpoint.
The live conversation streams spoken sentences as they are generated and can be
interrupted while speaking.

## Features

- Hands-free, full-duplex conversation over a WebSocket, with streamed
  sentence-by-sentence speech and immediate barge-in.
- Push-to-talk upload-and-response voice workflow remains available.
- Browser-side voice activity detection (VAD) splits speech at pauses; server-side
  turn detection distinguishes a completed thought from an unfinished phrase.
- Conversation history is kept per live WebSocket connection. On interruption,
  only the portion of the answer the customer heard is retained.
- Product agent with streamed or regular LLM completions and product-search tools.
- Product search and details backed by SQLite, with fuzzy matching, aliases,
  product-size matching, stock, and category/brand filters.
- Browser UI for live conversation, push-to-talk, playback, timings, and product
  browsing, with a live microphone-level meter and raw-capture option for
  troubleshooting.
- Conversation reset, health endpoint, upload validation, and stage-by-stage
  voice latency measurements.
- Live model evaluation and an uploader for a 28-example LangSmith
  `product-catalog-eval` dataset.
- Optional LangSmith tracing for agent turns, model calls, tools, and evaluation
  case IDs. Groq reasoning effort can be configured to trade reasoning depth
  for response speed.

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
| `TURN_DETECTOR` | `hybrid` | End-of-turn strategy: `hybrid` uses rules then an LLM; `rules` stays offline |
| `TURN_MODEL` | (main chat model) | Optional model for ambiguous end-of-turn decisions |
| `HOLD_SECONDS` | `2.0` | How long to wait for more speech after an unfinished phrase |
| `MAX_HOLDS` | `2` | Maximum consecutive waits for the rest of an utterance |
| `VAD_SILENCE_MS` | `400` | Browser silence duration that ends a speech chunk |
| `BARGE_IN_MS` | `250` | Speech duration while the assistant talks that triggers interruption |
| `STREAMING_LLM` | `true` | Stream LLM output in live mode; `false` uses a regular completion |
| `LLM_REASONING_EFFORT` | (unset) | Optional Groq reasoning effort: `low`, `medium`, or `high`; ignored by Ollama |
| `AUDIO_DUMP_DIR` | (unset) | Optional directory for saving received utterance audio and transcript metadata |
| `LANGSMITH_TRACING` | `false` | Set to `true` to enable LangSmith traces |
| `LANGSMITH_API_KEY` | (unset) | LangSmith API key |
| `LANGSMITH_PROJECT` | `supermarket-voice-agent` | LangSmith project name |

## Prepare the product database and voice

The repository includes `data/supermarket.db`, prebuilt from the product
catalog in `data/products.json`. A fresh clone can use it without creating the
database manually. To regenerate it from the seed catalog:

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

## Run with Docker Compose

Create `.env` from the example and set `GROQ_API_KEY` (required for Whisper):

```powershell
Copy-Item .env.example .env
```

Build and start the app:

```powershell
docker compose up --build -d
docker compose logs -f
```

Open [http://localhost:8000](http://localhost:8000). On first startup, the
container copies the bundled product database into the persistent volume and
downloads the configured Piper voice. Both are reused on subsequent starts.
Stop the app with `docker compose down`; this keeps the volume and its data.
The host `.env` file is passed to the container at runtime and excluded from
the Docker build context.

If using Ollama on the host instead of Groq for the LLM, set
`LLM_PROVIDER=ollama` and `OLLAMA_BASE_URL=http://host.docker.internal:11434/v1`
in `.env`. Groq is still required for speech recognition.

## Run the voice app

Start the FastAPI server from the repository root:

```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [http://localhost:8000](http://localhost:8000). Choose **Start
conversation** to talk hands-free: pauses submit speech automatically, the
assistant speaks as it generates its answer, and you can interrupt it by
speaking. Choose **Record** for push-to-talk: record a complete question and
press Stop to submit it and wait for the full response.

Hands-free mode requires browser support for WebSockets, microphone capture,
and AudioWorklet. Use a recent Chrome, Edge, or Firefox, and open the app on
`localhost` or over HTTPS so the browser permits microphone access.

The microphone meter appears while live conversation is running; its marker
shows the current speech threshold. To compare microphone processing, open the
app with `?mic=raw` (for example, `http://localhost:8000/?mic=raw`). This asks
the browser to disable echo cancellation, noise suppression, and automatic gain
control. For server-side speech debugging, set `AUDIO_DUMP_DIR` to a directory
path; each transcribed utterance is saved there as a WAV file alongside a
`transcripts.jsonl` file. These files contain customer audio and transcripts,
so keep them private and remove them when they are no longer needed.

## Voice interaction architecture

In hands-free mode, each browser connection has its own conversation session:

1. The browser captures microphone audio in an AudioWorklet, converts it to
   16 kHz mono frames, and uses adaptive loudness-based VAD to detect speech,
   pauses, and interruptions. A short pre-roll preserves the beginning of a
   spoken phrase.
2. At a pause, the browser sends the audio chunk to `/ws/conversation`.
   Groq Whisper transcribes it. The server checks whether the words form a
   complete turn using rules first, then an optional LLM for ambiguous text.
   If the phrase appears unfinished, it waits for more speech up to the
   configured hold limit; if the classifier is unavailable, a three-word
   fallback is used.
3. `StreamingAgent` uses the product agent's prompt and tools. With
   `STREAMING_LLM=true`, generated text is split into sentences, synthesized
   locally with Piper, and sent to the browser as individual WAV chunks. The
   browser queues them in order and plays them back-to-back.
4. If the customer speaks over the assistant, the browser stops playback and
   reports how much of each sentence played. The server cancels the active
   answer and commits only the portion heard to that connection's conversation
   history.

Push-to-talk remains a separate request/response path: the browser uploads one
recording to `/api/voice`, and the server returns the transcript, complete
answer, audio, tool calls, and timings.

Available routes:

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/` | Browser app |
| `GET` | `/api/health` | Service and model status |
| `GET` | `/api/products` | Product catalog for the browser |
| `POST` | `/api/voice` | Push-to-talk: transcribe an uploaded recording and return the complete answer/audio |
| `POST` | `/api/reset` | Reset history for the push-to-talk agent |
| `POST` | `/api/client-timing` | Record push-to-talk browser-perceived response latency |
| `WS` | `/ws/conversation` | Hands-free live conversation, streamed audio, interruption, reset, and client metrics |

The push-to-talk voice endpoint accepts an audio file up to 10 MiB. The bundled
database is ready to use after cloning. For local runs, download the Piper voice
before starting the server; Docker Compose downloads it automatically on first
startup.

## Run the text chat

```powershell
uv run python -m scripts.chat_cli
```

Type `reset` to clear the conversation or `quit` to exit.

## Evaluation and observability

Run linting and the local automated tests:

```powershell
uv run ruff check .
uv run python -m pytest
```

### Test file guide

The Python tests run with `uv run python -m pytest`. The JavaScript unit tests
run when Node.js 18 or newer is installed; `tests/test_js_modules.py` skips
them when Node.js is unavailable.

| Test file | What it covers |
| --- | --- |
| [`tests/test_agent_empty_retry.py`](tests/test_agent_empty_retry.py) | Retries empty model answers and returns a spoken fallback rather than silence. |
| [`tests/test_agent_loop.py`](tests/test_agent_loop.py) | Non-streaming agent tool cycles, conversation history, rollback, and tool-call failures. |
| [`tests/test_agent_prompt.py`](tests/test_agent_prompt.py) | Required product-answer rules and voice-friendly prompt constraints. |
| [`tests/test_conversation.py`](tests/test_conversation.py) | Live-session turn handling, unfinished speech, interruptions, history, audio dumps, and timing logs. |
| [`tests/test_js_modules.py`](tests/test_js_modules.py) | Runs the browser JavaScript unit-test files when Node.js is installed. |
| [`tests/test_llm_client_params.py`](tests/test_llm_client_params.py) | Validates the optional reasoning-effort setting and ensures it is only sent to Groq. |
| [`tests/test_product_dataset.py`](tests/test_product_dataset.py) | Checks evaluation examples and searches, and verifies the bundled database matches the seed catalog. |
| [`tests/test_product_tools.py`](tests/test_product_tools.py) | Product query normalization, search filters, product lookup, and tool dispatch/error handling. |
| [`tests/test_search_truncation.py`](tests/test_search_truncation.py) | Verifies result limits preserve the true match count and report truncated results. |
| [`tests/test_sentences.py`](tests/test_sentences.py) | Sentence splitting across streamed chunks, including short, long, and punctuation edge cases. |
| [`tests/test_speech_text.py`](tests/test_speech_text.py) | Cleans text for speech, including units, currency, punctuation, and markup. |
| [`tests/test_static_files.py`](tests/test_static_files.py) | Checks browser assets, local references, served content types, and HTML element IDs. |
| [`tests/test_streaming_agent.py`](tests/test_streaming_agent.py) | Streaming responses, tool calls, cancellation, fallback behavior, history, and reasoning settings. |
| [`tests/test_tracing_utils.py`](tests/test_tracing_utils.py) | Ensures tracing output hooks handle normal results and failed-call `None` results. |
| [`tests/test_turn_detector.py`](tests/test_turn_detector.py) | Rule-based and LLM turn detection, fallback decisions, and labeled-case evaluation. |
| [`tests/test_voice_service.py`](tests/test_voice_service.py) | Push-to-talk STT/agent/TTS flow, error handling, logging, and HTTP endpoints. |
| [`tests/test_ws_endpoint.py`](tests/test_ws_endpoint.py) | WebSocket setup, messages, interruptions, and session cleanup. |
| [`tests/js/audio.test.js`](tests/js/audio.test.js) | Browser audio resampling, framing, WAV encoding, and base64 conversion. |
| [`tests/js/player.test.js`](tests/js/player.test.js) | Audio playback ordering, heard-audio tracking, interruption, and queue cleanup. |
| [`tests/js/vad.test.js`](tests/js/vad.test.js) | Browser speech detection, pause splitting, barge-in, noise adaptation, and mic-meter values. |

### Continuous integration

GitHub Actions runs on pushes to `main`, pull requests targeting `main`, and
manual dispatches. The `CI` workflow installs the locked dependencies, sets up
Python 3.10 and Node.js 20, runs Ruff (`uv run ruff check .`), and runs the test
suite (`uv run python -m pytest`), including the JavaScript tests. A separate
Gitleaks job scans the full Git history for secrets. The container job validates
the Compose configuration and builds the Docker image only after both tests and
secret scanning pass. Documentation-only changes to `main` or a pull request
targeting `main` also run these checks. To block merging when checks fail,
configure the `CI` checks as required in the repository's branch protection or
ruleset for `main`. GitHub also prevents merging a pull request with unresolved
merge conflicts; this workflow checks the code but does not resolve conflicts
or deploy the app.

Run the 27-case live product-agent evaluation (requires the configured LLM
provider to be available):

```powershell
uv run python -m evaluation.run_eval
uv run python -m evaluation.run_eval --only pepsi_1l_price_stock
uv run python -m evaluation.run_eval --tpm 5000
```

The default 6,500-token/minute budget intentionally pauses between cases to
reduce Groq rate-limit errors. Use `--tpm 0` to disable pacing if your quota
allows it; this can result in HTTP 429 responses. Results are saved to
`evaluation/results/latest.json`.

Evaluate the end-of-turn detector on its 41 labeled utterances:

```powershell
uv run python -m evaluation.run_turn_eval
uv run python -m evaluation.run_turn_eval --llm
```

The default evaluation is offline and reports accuracy, premature cut-ins,
late responses, decision sources, and mean latency. `--llm` also evaluates the
hybrid path on ambiguous utterances using the configured chat model.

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

The report includes P50/P90/P95 and maximum values for push-to-talk speech
recognition, agent, synthesis, server total, and browser-perceived latency. For
hands-free turns it also reports turn-detection time, time to first audio,
server total, interruption counts, and perceived time from the customer's last
spoken word to the first sound.

## Project layout

```text
app/
  agent/       LLM provider selection, product agent, and streaming agent
  turn/        Rule-based and hybrid end-of-turn detection
  database/    SQLite schema and connection helpers
  speech/      Groq Whisper STT, Piper TTS, sentence splitting, and settings
  static/      Browser UI, VAD, audio capture, playback, and catalog
  conversation.py  Per-WebSocket conversation lifecycle and barge-in handling
  catalog.py   Product listing for the browser
  main.py      FastAPI routes and application startup
  voice_service.py
data/
  supermarket.db  Bundled SQLite product catalog
  products.json  Seed product catalog
scripts/
  chat_cli.py
  download_voice.py
  init_db.py
  voice_latency_report.py
docker/
  entrypoint.sh  Container initialization and app startup
.github/
  workflows/ci.yml  Test and container-build checks
Dockerfile
compose.yaml
.dockerignore
.gitattributes
evaluation/
  run_eval.py
  run_turn_eval.py
  upload_product_dataset.py
  test_cases.json
  turn_cases.json
tests/
  Backend, WebSocket, turn-detection, sentence-splitting, and voice-service tests
  js/             Node.js unit tests for browser audio, VAD, and playback
```

The JavaScript unit tests run as part of `uv run python -m pytest` when Node.js
18 or newer is installed; they are skipped when Node.js is unavailable.
