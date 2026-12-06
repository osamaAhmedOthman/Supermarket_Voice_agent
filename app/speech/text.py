"""Turns the LLM's text into something a speech engine reads well."""
from __future__ import annotations

import re

_SPACES = re.compile(r"[\u00a0\u2009\u202f\u200b]")
_HYPHENS = re.compile(r"[\u2010\u2011\u2012]")           # look-alike hyphens -> "-"
_LONG_DASHES = re.compile(r"\s*[\u2013\u2014]\s*")        # en/em dash -> pause
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")
_LIST_MARKERS = re.compile(r"(?m)^\s*(?:[-\u2022*]|\d+\.)\s+")
_MARKDOWN = re.compile(r"[*_`#|~]")
_EGP = re.compile(r"\bEGP\b")
_AMOUNT_WITH_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(ml|kg|g|l)\b", re.IGNORECASE)

_UNIT_WORDS = {
    "ml": ("milliliter", "milliliters"),
    "kg": ("kilogram", "kilograms"),
    "g": ("gram", "grams"),
    "l": ("liter", "liters"),
}


def _spell_unit(match: re.Match) -> str:
    number, unit = match.group(1), match.group(2).lower()
    singular, plural = _UNIT_WORDS[unit]
    return f"{number} {singular if number == '1' else plural}"


def clean_for_speech(text: str) -> str:
    """Normalise characters, drop markdown/emoji and spell out units ('1L' -> '1 liter')."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = _SPACES.sub(" ", text)
    text = _HYPHENS.sub("-", text)
    text = _LONG_DASHES.sub(", ", text)
    text = _EMOJI.sub("", text)
    text = _LIST_MARKERS.sub("", text)
    text = _MARKDOWN.sub("", text)
    text = _EGP.sub("pounds", text)
    text = _AMOUNT_WITH_UNIT.sub(_spell_unit, text)
    return re.sub(r"\s+", " ", text).strip()
