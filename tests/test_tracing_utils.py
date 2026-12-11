from app.tracing_utils import safe_outputs


def test_the_hook_works_normally():
    assert safe_outputs(lambda r: {"text": r["text"]})({"text": "hi"}) == {"text": "hi"}


def test_the_hook_survives_the_none_langsmith_passes_when_the_function_raised():
    assert safe_outputs(lambda r: {"text": r["text"]})(None) == {}
