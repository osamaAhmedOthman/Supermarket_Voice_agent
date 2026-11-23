import pytest

from app.tools.product_tools import call_tool, get_product, normalize, search_products
from scripts.init_db import build_database


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "test.db"
    build_database(path)
    return path


def top(result):
    return result["matches"][0]


# --- normalisation ---------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("Pepsi 1 liter", "pepsi 1l"),
    ("Pepsi one litre", "pepsi 1l"),
    ("Pepsi 330 ML", "pepsi 330ml"),
    ("rice 1 kilo", "rice 1kg"),
    ("Coca-Cola", "coca cola"),
])
def test_normalize(text, expected):
    assert normalize(text) == expected


# --- search ----------------------------------------------------------------

def test_search_exact_size(db):
    result = search_products("Pepsi 1 liter", db_path=db)
    best = top(result)
    assert (best["name"], best["size"], best["price"]) == ("Pepsi", "1 L", 25.0)
    assert best["in_stock"] is True


@pytest.mark.parametrize("query", ["pepsi 1l", "Pepsi one litre", "pepsi 1 L", "Pepsy one liter"])
def test_search_spoken_and_typo_variants(db, query):
    best = top(search_products(query, db_path=db))
    assert (best["name"], best["size"]) == ("Pepsi", "1 L")


def test_size_picks_the_right_pack(db):
    best = top(search_products("Pepsi 330 ml", db_path=db))
    assert best["name"] == "Pepsi Can"


def test_out_of_stock_is_reported(db):
    best = top(search_products("Coca-Cola 1 liter", db_path=db))
    assert best["brand"] == "Coca-Cola" and best["size"] == "1 L"
    assert best["stock"] == 0 and best["in_stock"] is False


def test_alias_matches(db):
    result = search_products("coke", db_path=db)
    assert {m["brand"] for m in result["matches"]} == {"Coca-Cola"}
    assert result["count"] == 2


def test_lookalike_word_does_not_match(db):
    # 'cake' is one letter from the alias 'coke'; it must not return Coca-Cola
    assert search_products("cake", db_path=db)["count"] == 0


def test_unknown_product_returns_nothing(db):
    result = search_products("Sprite 2 liter", db_path=db)
    assert result["count"] == 0 and result["matches"] == []


def test_milk_returns_only_milk_from_both_brands(db):
    result = search_products("milk", db_path=db)
    assert {m["brand"] for m in result["matches"]} == {"Green Valley", "Delta Farms"}
    assert all("Milk" in m["name"] for m in result["matches"])
    assert result["count"] == 3


def test_category_listing(db):
    result = search_products(category="Dairy", limit=10, db_path=db)
    assert result["count"] == 5
    assert all(m["category"] == "Dairy" for m in result["matches"])


def test_brand_filter(db):
    result = search_products(brand="Delta Farms", limit=10, db_path=db)
    assert result["count"] == 3
    assert all(m["brand"] == "Delta Farms" for m in result["matches"])


def test_limit_is_respected_and_capped(db):
    assert search_products(category="Drinks", limit=2, db_path=db)["count"] == 2
    assert search_products(category="Drinks", limit=1000, db_path=db)["count"] <= 10


def test_invalid_category_gives_error_with_valid_options(db):
    result = search_products("x", category="Electronics", db_path=db)
    assert "error" in result and "Dairy" in result["valid_categories"]


def test_empty_search_is_an_error(db):
    assert "error" in search_products(db_path=db)
    assert "error" in search_products("do you have", db_path=db)  # only stopwords


# --- get_product -----------------------------------------------------------

def test_get_product(db):
    product_id = top(search_products("Pepsi 1 liter", db_path=db))["product_id"]
    product = get_product(product_id, db_path=db)
    assert product["name"] == "Pepsi" and product["price"] == 25.0
    assert get_product(str(product_id), db_path=db)["product_id"] == product_id


def test_get_product_errors(db):
    assert "error" in get_product(9999, db_path=db)
    assert "error" in get_product("abc", db_path=db)


# --- dispatcher ------------------------------------------------------------

def test_call_tool_dispatch(db):
    result = call_tool("search_products", {"query": "Pepsi 1 liter"}, db_path=db)
    assert top(result)["name"] == "Pepsi"


def test_call_tool_never_raises(db):
    assert "error" in call_tool("does_not_exist", {}, db_path=db)
    assert "error" in call_tool("search_products", {"bogus": 1}, db_path=db)
