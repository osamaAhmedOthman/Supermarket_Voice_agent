"""Has the customer finished their turn?  The 'semantic' half of turn detection.

The browser's voice detector only knows about silence. Silence is not the same as being done:
"I want... (pause) two salted chips" has a pause in the middle. So after every pause we look at
the words themselves:

  1. Rules (free, instant): a sentence that ends in "and", "the", "do you have", "..." is unfinished;
     one that ends with a full stop or question mark is finished (Whisper adds that punctuation).
  2. If the rules cannot tell, a small LLM call decides (optional, `HybridTurnDetector`).
  3. If that fails or is not configured, a plain fallback: three or more words counts as finished.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from time import perf_counter

from app.agent.llm_client import extra_completion_params


logger = logging.getLogger(__name__)

_TRAILING = re.compile(r"[\s.,;:!?\u2026\-\u2013\u2014\"')]+$")
_TERMINAL = re.compile(r"[.!?]['\")]*\s*$")
_ELLIPSIS_OR_DASH = re.compile(r"(\.\.\.|\u2026|[,;:\u2013\u2014-])\s*$")

FILLERS = {"um", "uh", "hmm", "erm", "er", "ah", "uhm", "mm"}

# A turn that ends on one of these words cannot be finished ("... and", "... the", "... with").
UNFINISHED_LAST_WORDS = {
    "and", "but", "or", "so", "because", "cause", "with", "without", "to", "for", "of", "the", "a", "an",
    "my", "your", "our", "his", "her", "their", "i", "i'd", "i'll", "i'm", "id", "ill", "im",
    "do", "does", "did", "can", "could", "would", "will", "should", "is", "are", "was", "were",
    "if", "when", "which", "where", "what", "what's", "whats", "how", "then", "also", "than",
    "looking", "about", "from", "in", "on", "at", "by",
}

# ...and so cannot one that ends on one of these phrases.
UNFINISHED_ENDINGS = re.compile(
    r"\b(i want|i need|i would like|i'd like|do you have|have you got|can i have|can i get|could i have|"
    r"how much (is|are|does|do|for)|is there|are there|tell me|show me|give me|get me|help me|what is|what are|"
    r"how many|i am looking for|i'm looking for|i want to|i need to|a bottle of|a pack of|a kilo of)$"
)

# "I want two" / "give me a" : a quantity with nothing after it.
UNFINISHED_QUANTITY = re.compile(
    r"\b(want|need|like|take|get|have|buy|give me|got)\s+(a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+)$"
)

_QUESTION_OR_EXCLAMATION = re.compile(r"[?!]['\")]*\s*$")


@dataclass
class TurnDecision:
    complete: bool
    reason: str
    source: str           # "rules" | "llm" | "fallback"
    latency_ms: float = 0.0


def _last_word(text: str) -> str:
    words = _TRAILING.sub("", text.lower()).split()
    return words[-1] if words else ""


def _word_count(text: str) -> int:
    return len(re.findall(r"[\w']+", text))


class RuleTurnDetector:
    """Decides from the words alone. Returns None when it genuinely cannot tell."""

    def decide(self, text: str) -> TurnDecision | None:
        text = text.strip()
        if not text:
            return TurnDecision(False, "empty", "rules")

        if _ELLIPSIS_OR_DASH.search(text):
            return TurnDecision(False, "trailing_ellipsis_or_comma", "rules")
        last = _last_word(text)
        if last in FILLERS:
            return TurnDecision(False, "ends_on_filler", "rules")
        if _QUESTION_OR_EXCLAMATION.search(text):  # questions can end on any word ("how are you?")
            return TurnDecision(True, "terminal_punctuation", "rules")

        stripped = _TRAILING.sub("", text.lower())
        if last in UNFINISHED_LAST_WORDS:
            return TurnDecision(False, "ends_on_connector_word", "rules")
        if UNFINISHED_ENDINGS.search(stripped):
            return TurnDecision(False, "ends_on_unfinished_phrase", "rules")
        if UNFINISHED_QUANTITY.search(stripped):
            return TurnDecision(False, "ends_on_bare_quantity", "rules")
        if _TERMINAL.search(text):
            return TurnDecision(True, "terminal_punctuation", "rules")
        return None


def fallback_decision(text: str) -> TurnDecision:
    complete = _word_count(text) >= 3
    return TurnDecision(complete, "three_or_more_words" if complete else "fewer_than_three_words", "fallback")


CLASSIFIER_PROMPT = (
    "You listen to a customer talking to a supermarket assistant. Decide whether the customer has "
    "finished their turn, or is still in the middle of a sentence and will continue after a pause.\n"
    "Answer with exactly one word: COMPLETE or INCOMPLETE.\n\n"
    "Examples:\n"
    "\"Do you have Pepsi\" -> COMPLETE\n"
    "\"I want two\" -> INCOMPLETE\n"
    "\"How much is the\" -> INCOMPLETE\n"
    "\"No thank you\" -> COMPLETE\n"
    "\"Can I get some of the\" -> INCOMPLETE\n"
    "\"Tell me about the milk\" -> COMPLETE"
)


class LLMTurnClassifier:
    """Asks a small chat model. Returns True (complete), False (incomplete) or None (no usable answer)."""

    def __init__(self, client, model: str, timeout_s: float = 2.0):
        self.client = client
        self.model = model
        self.timeout_s = timeout_s

    def classify(self, text: str) -> bool | None:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": CLASSIFIER_PROMPT},
                    {"role": "user", "content": f"\"{text}\""},
                ],
                temperature=0,
                max_tokens=64,  # reasoning models spend part of this before the one-word answer
                timeout=self.timeout_s,
                **extra_completion_params(),
            )
            answer = (response.choices[0].message.content or "").strip().upper()
        except Exception:
            logger.warning("Turn classifier call failed", exc_info=True)
            return None
        if answer.startswith("INCOMPLETE"):
            return False
        if answer.startswith("COMPLETE"):
            return True
        return None


class HybridTurnDetector:
    def __init__(self, classifier: LLMTurnClassifier | None = None):
        self.rules = RuleTurnDetector()
        self.classifier = classifier

    def assess(self, text: str) -> TurnDecision:
        started = perf_counter()
        decision = self.rules.decide(text)
        if decision is None and self.classifier is not None:
            verdict = self.classifier.classify(text)
            if verdict is not None:
                decision = TurnDecision(verdict, "llm_says_complete" if verdict else "llm_says_incomplete", "llm")
        if decision is None:
            decision = fallback_decision(text)
        decision.latency_ms = (perf_counter() - started) * 1000
        return decision
