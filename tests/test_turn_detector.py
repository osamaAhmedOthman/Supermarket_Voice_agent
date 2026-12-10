import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from app.turn.detector import (HybridTurnDetector, LLMTurnClassifier, RuleTurnDetector, fallback_decision)

CASES = json.loads((Path(__file__).resolve().parent.parent / "evaluation" / "turn_cases.json").read_text())


@pytest.mark.parametrize("case", [c for c in CASES if c["complete"] is not None], ids=lambda c: c["text"])
def test_rules_get_every_labeled_case_right(case):
    decision = RuleTurnDetector().decide(case["text"])
    assert decision is not None and decision.complete is case["complete"], decision


@pytest.mark.parametrize("case", [c for c in CASES if c["complete"] is None], ids=lambda c: c["text"])
def test_rules_admit_when_they_cannot_tell(case):
    assert RuleTurnDetector().decide(case["text"]) is None


def test_reasons_are_reported():
    rules = RuleTurnDetector()
    assert rules.decide("I want...").reason == "trailing_ellipsis_or_comma"
    assert rules.decide("Do you have the").reason == "ends_on_connector_word"
    assert rules.decide("Can I have").reason == "ends_on_unfinished_phrase"
    assert rules.decide("Do you have milk?").reason == "terminal_punctuation"
    assert rules.decide("Um").reason == "ends_on_filler"
    assert rules.decide("I want two").reason == "ends_on_bare_quantity"
    assert rules.decide("").complete is False


def test_fallback_is_three_words():
    assert fallback_decision("do you have pepsi").complete is True
    assert fallback_decision("two chips").complete is False


class FakeClassifierClient:
    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.calls = answer, error, []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return NS(choices=[NS(message=NS(content=self.answer))])


def test_llm_is_only_asked_when_the_rules_cannot_tell():
    client = FakeClassifierClient("INCOMPLETE")
    detector = HybridTurnDetector(LLMTurnClassifier(client, "small"))

    assert detector.assess("Do you have Pepsi?").source == "rules"
    assert detector.assess("I want two").source == "rules"
    assert client.calls == []

    decision = detector.assess("two chips please")
    assert (decision.complete, decision.source) == (False, "llm")
    assert len(client.calls) == 1 and client.calls[0]["model"] == "small"


@pytest.mark.parametrize("answer, expected", [("COMPLETE", True), ("complete.", True), ("INCOMPLETE", False), ("Incomplete - it ends", False)])
def test_llm_answers_are_parsed(answer, expected):
    detector = HybridTurnDetector(LLMTurnClassifier(FakeClassifierClient(answer), "m"))
    assert detector.assess("how much is rice").complete is expected


@pytest.mark.parametrize("client", [
    FakeClassifierClient(error=TimeoutError("slow")),
    FakeClassifierClient(answer=""),                 # reasoning model ran out of tokens
    FakeClassifierClient(answer="maybe?"),
])
def test_llm_trouble_falls_back_to_the_word_count(client):
    decision = HybridTurnDetector(LLMTurnClassifier(client, "m")).assess("how much is rice")
    assert (decision.source, decision.complete) == ("fallback", True)


def test_without_a_classifier_the_fallback_is_used():
    assert HybridTurnDetector().assess("two chips").source == "fallback"


def test_questions_may_end_on_any_word_but_unfinished_statements_may_not():
    rules = RuleTurnDetector()
    assert rules.decide("Hello, how are you?").complete is True      # ends on 'you'
    assert rules.decide("No, thank you.").complete is True
    assert rules.decide("I want the one with").complete is False
    assert rules.decide("And.").complete is False


def test_the_evaluation_script_scores_the_rules_perfectly_on_the_labeled_cases():
    from evaluation.run_turn_eval import evaluate

    result = evaluate(HybridTurnDetector(None), CASES)
    assert result["n"] == len(CASES) and result["accuracy"] == 1.0
    assert result["premature_cut_ins"] == [] and result["late_responses"] == []
    assert result["by_source"]["fallback"] == 4          # the four utterances the rules cannot tell
