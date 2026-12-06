"""Read-only product catalog for the browser's 'what do we sell?' panel."""
from __future__ import annotations

from pathlib import Path

from app import config
from app.database import get_connection

CATEGORY_ORDER = ["Drinks", "Dairy", "Snacks", "Grocery", "Cleaning"]


def _category_rank(category: str) -> tuple[int, str]:
    known = CATEGORY_ORDER.index(category) if category in CATEGORY_ORDER else len(CATEGORY_ORDER)
    return known, category


def list_products(db_path: str | Path | None = None) -> dict:
    """Every product, grouped in a sensible order, plus the list of categories."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT product_id, name, brand, category, size, price, stock, description FROM products"
        ).fetchall()
    finally:
        conn.close()

    products = [
        {
            "product_id": row["product_id"],
            "name": row["name"],
            "brand": row["brand"],
            "category": row["category"],
            "size": row["size"],
            "price": row["price"],
            "stock": row["stock"],
            "in_stock": row["stock"] > 0,
            "description": row["description"],
        }
        for row in rows
    ]
    products.sort(key=lambda p: (_category_rank(p["category"]), p["name"].lower(), p["brand"].lower()))
    categories = sorted({p["category"] for p in products}, key=_category_rank)
    return {
        "currency": getattr(config, "CURRENCY", "EGP"),
        "categories": categories,
        "count": len(products),
        "products": products,
    }
