# FreshMart Supermarket Assistant

A text-based supermarket assistant prototype that uses a Groq chat model to answer
questions about FreshMart's product catalog. The model can call local tools for
catalog searches; voice input and speech output are not implemented yet.

## What is implemented

- Groq-powered conversational agent with a bounded tool-calling loop and
  conversation history.
- SQLite product catalog seeded from `data/products.json`, with search by
  product, category, or brand.
- Fuzzy, size-aware matching that handles common speech-to-text variations,
  spelling mistakes, and product aliases.
- Product search and product-detail tools that provide the agent with prices,
  stock, sizes, and descriptions.
- Configurable Groq model and retry count, plus per-call token and latency
  measurements.
- A 21-case evaluation suite covering tool selection, answer content, and
  spoken-answer style, with latency and rate-limit reporting.
- Automated tests for product matching, database setup, and the agent's
  tool-calling loop.

## Requirements

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/)
- A Groq API key to run the interactive assistant or live evaluation

## Setup

From the repository root, install the locked dependencies:

```powershell
uv sync
```

Create a local environment file and add your Groq API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and replace `your_groq_api_key_here` with your key. The available
settings are:

| Variable | Default | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | (required to call Groq) | API key used by the assistant |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model name |
| `GROQ_MAX_RETRIES` | `2` | SDK retries for failed requests |
| `DB_PATH` | `data/supermarket.db` | Optional SQLite database path |
| `LANGSMITH_TRACING` | `false` | Set to `true` to send traces to LangSmith |
| `LANGSMITH_API_KEY` | (unset) | LangSmith API key, required when tracing is enabled |
| `LANGSMITH_PROJECT` | `supermarket-voice-agent` | LangSmith project for traces |

### LangSmith tracing

Tracing is off by default. To enable it, set `LANGSMITH_TRACING=true` and add
your LangSmith API key to `.env`. Agent turns, model requests/responses, product
tool calls, and evaluation case IDs will appear as nested traces in the
configured project. **These traces include customer questions, model answers,
and product lookup data, and are uploaded to LangSmith.** Enable tracing only
when that data sharing is appropriate for your use case.

## Initialize the database

```powershell
uv run python -m scripts.init_db
```

This creates `data/supermarket.db` and loads the product seed data. **Running
this command again drops and recreates the products table**, replacing any
changes made directly to the database with the contents of
`data/products.json`.

## Run the assistant

```powershell
uv run python -m scripts.chat_cli
```

Enter product questions at the prompt. Type `reset` to clear conversation
history or `quit` to exit.

## Run tests

```powershell
uv run pytest
```

## Run the live evaluation

The evaluation makes real Groq API requests and requires `GROQ_API_KEY`:

```powershell
uv run python -m evaluation.run_eval
```

Run one case or set a tokens-per-minute pacing budget:

```powershell
uv run python -m evaluation.run_eval --only pepsi_1l_price_stock
uv run python -m evaluation.run_eval --tpm 5000
```

The default 6,500-token/minute budget intentionally pauses between cases to
avoid Groq rate limits. Use `--tpm 0` to disable pacing if your Groq plan allows
it; this can lead to HTTP 429 responses.

Evaluation details are written to `evaluation/results/latest.json`, which is
ignored by Git. Passing checks are a first-pass signal; review failed cases and
answers manually as well.

## Upload the product catalog as a LangSmith dataset

The uploader converts each row in `data/products.json` into a direct
`search_products` input and expected product match. It also adds alias examples
for `coke`, `zabadi`, and `washing up liquid`, plus a duplicate-name case for
the two Full Cream Milk brands. Stock expectations include out-of-stock and
low-stock products.

Set `LANGSMITH_API_KEY` in `.env`, then run:

```powershell
uv run python -m evaluation.upload_product_dataset
```

The dataset is named `product-catalog-eval`. Re-running the command updates
generated examples by their stable source keys instead of duplicating them.
Examples are structured for product-search evaluation: inputs can be passed
directly to `search_products`, and `reference_outputs.matches` contains the
expected catalog records.

## Project layout

```text
app/
  agent/       Groq conversational agent and tool-calling loop
  database/    SQLite schema and connection helpers
  tools/       Product search and detail tools
data/
  products.json  Seed product catalog
scripts/
  chat_cli.py    Interactive terminal chat
  init_db.py     Build/reset the SQLite database from the seed catalog
evaluation/
  run_eval.py    Live evaluation runner
  upload_product_dataset.py  Sync catalog cases to LangSmith
  test_cases.json
tests/           Automated tests (no API key or network required)

```