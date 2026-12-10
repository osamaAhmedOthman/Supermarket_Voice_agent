import pytest

from app.speech.sentences import SentenceSplitter


def run(chunks):
    splitter = SentenceSplitter()
    out = []
    for chunk in chunks:
        out += splitter.feed(chunk)
    return out, splitter.flush()


def test_sentences_come_out_as_soon_as_they_are_complete():
    splitter = SentenceSplitter()
    assert splitter.feed("We have milk from Delta Farms") == []
    assert splitter.feed(". It costs 36.5 pounds") == ["We have milk from Delta Farms."]
    assert splitter.feed(". Anything else?") == ["It costs 36.5 pounds."]
    assert splitter.flush() == ["Anything else?"]


def test_decimals_and_sizes_do_not_split():
    done, rest = run(["The water is 1.5 L and costs 8.5 pounds. ", "Want some?"])
    assert done == ["The water is 1.5 L and costs 8.5 pounds."]
    assert rest == ["Want some?"]


def test_text_split_across_many_tiny_chunks_gives_the_same_result():
    text = "Yes, we have Pepsi. The 1 liter bottle is 25 pounds! Would you like anything else?"
    done, rest = run(list(text))
    assert done + rest == ["Yes, we have Pepsi.", "The 1 liter bottle is 25 pounds!", "Would you like anything else?"]


def test_short_sentences_are_merged_with_the_next_one():
    done, rest = run(["Sure. We have milk and cheese today. ", "Ok."])
    assert done == ["Sure. We have milk and cheese today."]
    assert rest == ["Ok."]


def test_a_very_short_answer_is_flushed_at_the_end():
    assert run(["Hi!"]) == ([], ["Hi!"])


def test_a_final_sentence_without_a_trailing_space_needs_the_flush():
    splitter = SentenceSplitter()
    assert splitter.feed("Everything is in stock.") == []
    assert splitter.flush() == ["Everything is in stock."]


def test_long_text_without_punctuation_is_cut_at_a_comma_then_a_space():
    splitter = SentenceSplitter(max_chars=40)
    out = splitter.feed("we carry milk, cheese, yogurt and also plenty of other dairy things")
    assert out and out[0].endswith(",") and len(out[0]) <= 40
    nospace = SentenceSplitter(max_chars=30).feed("word " * 20)
    assert nospace and all(len(s) <= 30 for s in nospace)


def test_nothing_is_lost_or_duplicated():
    text = "First sentence here. Second one is a bit longer, with a comma. Third! Fourth?"
    done, rest = run([text[i:i + 7] for i in range(0, len(text), 7)])
    assert " ".join(done + rest).split() == text.split()


@pytest.mark.parametrize("empty", ["", "   ", "\n"])
def test_empty_input(empty):
    splitter = SentenceSplitter()
    assert splitter.feed(empty) == [] and splitter.flush() == []
