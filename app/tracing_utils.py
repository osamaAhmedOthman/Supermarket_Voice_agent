"""Small helpers for LangSmith's `process_outputs` hooks."""
from __future__ import annotations

from typing import Callable


def safe_outputs(build: Callable) -> Callable:
    """When a traced function raises (a cancelled turn, an API error) LangSmith calls the hook with None.
    Without this guard the hook itself fails and logs a warning every time."""

    def hook(result):
        return build(result) if result is not None else {}

    return hook
