"""Builds the chat client for the configured provider.

Both clients expose the same `client.chat.completions.create(...)` call and return the
same response shape, so the agent does not care which one it gets:
  - groq:   hosted models, fast, but has token-per-minute limits on the free tier
  - ollama: local model through Ollama's OpenAI-compatible endpoint, no request limits
"""
from __future__ import annotations

import os

from groq import Groq

from app import config

LOCAL_TIMEOUT_S = 120  # a small model on CPU can take a while, especially on the first call


def default_model() -> str:
    return config.OLLAMA_MODEL if config.LLM_PROVIDER == "ollama" else config.GROQ_MODEL


def create_client(max_retries: int | None = None):
    """max_retries=None uses the configured default; evaluation passes 0 to see rate limits."""
    retries = config.GROQ_MAX_RETRIES if max_retries is None else max_retries

    if config.LLM_PROVIDER == "ollama":
        from openai import OpenAI  # imported here so Groq-only setups never need it

        return OpenAI(
            base_url=config.OLLAMA_BASE_URL,
            api_key="ollama",  # required by the SDK, ignored by Ollama
            max_retries=retries,
            timeout=LOCAL_TIMEOUT_S,
        )

    if config.LLM_PROVIDER == "groq":
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is missing. Copy .env.example to .env and set it.")
        return Groq(api_key=config.GROQ_API_KEY, max_retries=retries)

    raise ValueError(f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}'. Use 'groq' or 'ollama'.")


def extra_completion_params() -> dict:
    """Optional per-request settings from .env.

    LLM_REASONING_EFFORT=low makes Groq's gpt-oss models think less before answering, which is the
    quickest way to a faster first word. Only sent to Groq, and only when set.
    """
    effort = os.getenv("LLM_REASONING_EFFORT", "").strip().lower()
    if config.LLM_PROVIDER == "groq" and effort in {"low", "medium", "high"}:
        return {"reasoning_effort": effort}
    return {}
