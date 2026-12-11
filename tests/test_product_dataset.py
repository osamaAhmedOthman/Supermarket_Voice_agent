import json
import sqlite3
from pathlib import Path

import pytest

from evaluation.upload_product_dataset import build_examples
from scripts.init_db import build_database
from app.tools.product_tools import search_products

PRODUCTS_PATH = Path(__file__).resolve().parents[1] / "data" / "products.json"
DATABASE_PATH = Path(__file__).resolve().parents[1] / "data" / "supermarket.db"


@pytest.fixture(scope="module")
def products():
    return json.loads(PRODUCTS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "catalog.db"
    build_database(path)
    return path


def test_dataset_covers_catalog_and_edge_cases(products):
    examples = build_examples(products)

    assert len(examples) == len(products) + 4
    assert sum(example["metadata"]["example_type"] == "product" for example in examples) == len(products)

    by_key = {example["metadata"]["source_key"]: example for example in examples}
    assert by_key["product:coca-cola|coca-cola|1 l"]["reference_outputs"]["matches"][0]["in_stock"] is False
    assert by_key["product:delta farms|white cheese|500 g"]["metadata"]["stock_status"] == "low_stock"
    assert by_key["alias:coke"]["reference_outputs"]["matches"][0]["name"] == "Coca-Cola"
    assert by_key["alias:zabadi"]["reference_outputs"]["matches"][0]["name"] == "Plain Yogurt"
    assert by_key["alias:washing up liquid"]["reference_outputs"]["matches"][0]["name"] == "Dish Soap Lemon"
    assert len(by_key["duplicate-name:full-cream-milk"]["reference_outputs"]["matches"]) == 2


def test_bundled_database_matches_the_seed_catalog(products):
    columns = ("name", "brand", "category", "size", "price", "stock", "description", "aliases")
    conn = sqlite3.connect(f"{DATABASE_PATH.as_uri()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            f"SELECT {', '.join(columns)} FROM products ORDER BY product_id"
        ).fetchall()
    finally:
        conn.close()

    assert rows == [tuple(product[column] for column in columns) for product in products]


@pytest.mark.parametrize("example_type", ["product", "alias", "duplicate_name"])
def test_dataset_examples_match_catalog_search(products, db, example_type):
    examples = [
        example for example in build_examples(products)
        if example["metadata"]["example_type"] == example_type
    ]

    for example in examples:
        result = search_products(**example["inputs"], db_path=db)
        actual = [
            (match["name"], match["brand"], match["size"], match["price"], match["stock"])
            for match in result["matches"]
        ]
        expected = [
            (match["name"], match["brand"], match["size"], match["price"], match["stock"])
            for match in example["reference_outputs"]["matches"]
        ]
        assert actual == expected, example["metadata"]["source_key"]
