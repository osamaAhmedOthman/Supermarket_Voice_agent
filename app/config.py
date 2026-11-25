"""Central settings. Everything configurable lives here or in .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
# The SDK silently retries failed calls (e.g. rate limits) with waits. Set to 0 while diagnosing latency.
GROQ_MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "2"))

DB_PATH = Path(os.getenv("DB_PATH", PROJECT_ROOT / "data" / "supermarket.db"))
SEED_PATH = PROJECT_ROOT / "data" / "products.json"

CURRENCY = "EGP"

# Safety limit: max LLM <-> tool round trips for one customer question.
MAX_TOOL_ROUNDS = 4
