"""A partial list must never look like a complete one (the 'why did you not mention Pepsi?' bug)."""
import pytest

from app.tools.product_tools import MAX_LIMIT, call_tool, search_products
from scripts.init_db import build_database


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "test.db"
    build_database(path)
    return path


def test_cut_list_reports_the_real_total(db):
    result = search_products(category="Drinks", db_path=db)
    assert result["count"] == len(result["matches"]) == 5
    assert result["total_count"] == 7
    assert "5 of 7" in result["note"]


def test_complete_list_has_no_truncation_note(db):
    result = search_products(category="Drinks", limit=MAX_LIMIT, db_path=db)
    assert result["count"] == result["total_count"] == 7
    assert "note" not in result


def test_small_result_sets_are_not_flagged(db):
    result = search_products("pepsi", db_path=db)
    assert result["count"] == result["total_count"] == 2
    assert "note" not in result


def test_no_match_has_zero_total(db):
    result = search_products("Sprite 2 liter", db_path=db)
    assert result["count"] == result["total_count"] == 0
    assert result["note"] == "No matching products in the catalog."


def test_total_count_is_independent_of_limit(db):
    totals = {search_products(category="Dairy", limit=limit, db_path=db)["total_count"] for limit in (1, 3, 10)}
    assert totals == {5}


def test_total_count_survives_the_dispatcher(db):
    result = call_tool("search_products", {"category": "Drinks"}, db_path=db)
    assert result["total_count"] == 7


def test_tool_description_tells_the_model_about_total_count():
    from app.tools.product_tools import TOOL_SCHEMAS

    description = TOOL_SCHEMAS[0]["function"]["description"]
    assert "total_count" in description
