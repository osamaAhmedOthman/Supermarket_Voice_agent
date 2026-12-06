import pytest

from app.speech.text import clean_for_speech


@pytest.mark.parametrize("text, expected", [
    ("Pepsi 1L is 25 pounds.", "Pepsi 1 liter is 25 pounds."),
    ("The can is 330 ml.", "The can is 330 milliliters."),
    ("We have 1.5L water.", "We have 1.5 liters water."),
    ("Rice, 1 kg, costs 32 pounds.", "Rice, 1 kilogram, costs 32 pounds."),
    ("Peanuts 200g.", "Peanuts 200 grams."),
    ("Laundry powder 3 kg.", "Laundry powder 3 kilograms."),
])
def test_units_are_spelled_out(text, expected):
    assert clean_for_speech(text) == expected


@pytest.mark.parametrize("text", [
    "I have 2 large ones.",          # 'l' inside a word is not a unit
    "Only 3 left in stock.",
    "That is 5 grams of sugar.",     # already a word
])
def test_ordinary_text_is_untouched(text):
    assert clean_for_speech(text) == text


def test_egp_becomes_pounds():
    assert clean_for_speech("It costs 12 EGP each.") == "It costs 12 pounds each."


def test_curly_quotes_and_lookalike_characters_are_normalised():
    text = "We don\u2019t have the 1\u2011liter Coca\u2011Cola\u202fright now."
    assert clean_for_speech(text) == "We don't have the 1-liter Coca-Cola right now."


def test_markdown_emoji_and_lists_are_removed():
    assert clean_for_speech("**Yes!** \U0001F600") == "Yes!"
    assert clean_for_speech("- Pepsi\n- Coke") == "Pepsi Coke"
    assert clean_for_speech("1. Milk\n2. Cheese") == "Milk Cheese"


def test_long_dash_becomes_a_pause():
    assert clean_for_speech("Milk \u2014 38 pounds") == "Milk, 38 pounds"
