"""The prompt is behaviour: pin the rules that came from real conversations so nobody deletes them by accident."""
from app.agent.groq_agent import SYSTEM_PROMPT

PROMPT = " ".join(SYSTEM_PROMPT.split())


def test_no_popularity_or_recommendation_claims():
    assert "no sales or popularity data" in PROMPT


def test_no_promises_to_remember():
    assert "cannot remember anything after this conversation" in PROMPT


def test_partial_lists_are_called_out():
    assert "total_count larger than count" in PROMPT


def test_prices_are_spoken_as_pounds_not_egp():
    assert 'never "EGP"' in PROMPT


def test_item_requests_are_searched_before_refusing():
    assert "search the catalog first" in PROMPT


def test_orders_and_baskets_are_a_separate_rule():
    rules = [line for line in SYSTEM_PROMPT.replace("\\\n", " ").split("\n") if line[:2].strip().rstrip(".").isdigit()]
    basket = [r for r in rules if "basket" in r]
    assert len(basket) == 1 and "search the catalog" not in basket[0]
