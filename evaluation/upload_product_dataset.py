"""Create or update the LangSmith dataset used to check product catalog search."""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client

from app import config

DATASET_NAME = "product-catalog-eval"
ALIAS_QUERIES = ("coke", "zabadi", "washing up liquid")
PRODUCTS_PATH = config.SEED_PATH


def _expected_product(product: dict) -> dict:
    return {
        "name": product["name"],
        "brand": product["brand"],
        "category": product["category"],
        "size": product["size"],
        "price": product["price"],
        "currency": config.CURRENCY,
        "stock": product["stock"],
        "in_stock": product["stock"] > 0,
        "description": product["description"],
    }


def _aliases(product: dict) -> list[str]:
    return [alias.strip() for alias in product["aliases"].split(",") if alias.strip()]


def build_examples(products: list[dict]) -> list[dict]:
    examples = []

    for product in products:
        stock = product["stock"]
        stock_status = "out_of_stock" if stock == 0 else "low_stock" if stock <= 5 else "in_stock"
        examples.append({
            "inputs": {
                "query": f"{product['name']} {product['size']}",
                "brand": product["brand"],
                "category": product["category"],
                "limit": 1,
            },
            "reference_outputs": {"matches": [_expected_product(product)]},
            "metadata": {
                "source_key": f"product:{product['brand']}|{product['name']}|{product['size']}".casefold(),
                "example_type": "product",
                "stock_status": stock_status,
                "aliases": _aliases(product),
            },
        })

    for alias in ALIAS_QUERIES:
        expected = [product for product in products if alias.casefold() in {a.casefold() for a in _aliases(product)}]
        if not expected:
            raise ValueError(f"Alias {alias!r} is not present in {PRODUCTS_PATH}.")
        examples.append({
            "inputs": {"query": alias, "limit": 10},
            "reference_outputs": {"matches": [_expected_product(product) for product in expected]},
            "metadata": {
                "source_key": f"alias:{alias.casefold()}",
                "example_type": "alias",
                "alias": alias,
            },
        })

    duplicate_name = "Full Cream Milk"
    duplicate_products = [
        product for product in products
        if product["name"].casefold() == duplicate_name.casefold()
    ]
    if len(duplicate_products) < 2:
        raise ValueError(f"Expected multiple catalog entries named {duplicate_name!r}.")
    duplicate_products.sort(key=lambda product: (product["name"].casefold(), product["brand"].casefold()))
    examples.append({
        "inputs": {
            "query": f"{duplicate_name} 1 L",
            "category": "Dairy",
            "limit": 10,
        },
        "reference_outputs": {
            "matches": [_expected_product(product) for product in duplicate_products]
        },
        "metadata": {
            "source_key": "duplicate-name:full-cream-milk",
            "example_type": "duplicate_name",
            "expected_brands": [product["brand"] for product in duplicate_products],
        },
    })

    keys = [example["metadata"]["source_key"] for example in examples]
    if len(keys) != len(set(keys)):
        raise ValueError("Generated dataset examples contain duplicate source keys.")
    return examples


def sync_dataset(client: Client, examples: list[dict]) -> tuple[str, int, int]:
    dataset = next(client.list_datasets(dataset_name=DATASET_NAME), None)
    if dataset is None:
        dataset = client.create_dataset(
            DATASET_NAME,
            description="Reference cases for product catalog search, including stock, aliases, and duplicate names.",
            metadata={"source": "data/products.json"},
        )

    existing = {
        example.metadata["source_key"]: example
        for example in client.list_examples(dataset_id=dataset.id)
        if example.metadata and example.metadata.get("source_key")
    }
    creates = []
    updates = []
    for example in examples:
        existing_example = existing.get(example["metadata"]["source_key"])
        if existing_example is None:
            creates.append(example)
        else:
            updates.append({
                "id": existing_example.id,
                "inputs": example["inputs"],
                "outputs": example["reference_outputs"],
                "metadata": example["metadata"],
            })

    if creates:
        client.create_examples(dataset_id=dataset.id, examples=creates)
    if updates:
        client.update_examples(dataset_id=dataset.id, updates=updates)

    return dataset.name, len(creates), len(updates)


def main() -> None:
    load_dotenv(config.PROJECT_ROOT / ".env")
    if not os.getenv("LANGSMITH_API_KEY"):
        raise RuntimeError("LANGSMITH_API_KEY is missing. Add it to .env before uploading the dataset.")

    products = json.loads(Path(PRODUCTS_PATH).read_text(encoding="utf-8"))
    examples = build_examples(products)
    client = Client()
    dataset_name, created, updated = sync_dataset(client, examples)
    uploaded_count = sum(1 for _ in client.list_examples(dataset_name=dataset_name))
    print(
        f"Synced {uploaded_count} examples to LangSmith dataset {dataset_name!r} "
        f"({created} created, {updated} updated)."
    )


if __name__ == "__main__":
    main()
