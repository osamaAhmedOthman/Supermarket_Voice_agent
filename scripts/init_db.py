"""Create data/supermarket.db from data/products.json.

Run from the project root:  python -m scripts.init_db
Running it again resets the database to the seed data.
"""
from __future__ import annotations

import json
from pathlib import Path

from app import config
from app.database import create_schema, get_connection

INSERT_SQL = """
INSERT INTO products (name, brand, category, size, price, stock, description, aliases)
VALUES (:name, :brand, :category, :size, :price, :stock, :description, :aliases)
"""


def build_database(db_path: str | Path | None = None, seed_path: str | Path | None = None) -> int:
    db_path = Path(db_path or config.DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    products = json.loads(Path(seed_path or config.SEED_PATH).read_text(encoding="utf-8"))

    conn = get_connection(db_path)
    try:
        create_schema(conn)
        conn.executemany(INSERT_SQL, products)
        conn.commit()
    finally:
        conn.close()
    return len(products)


def main() -> None:
    count = build_database()
    print(f"Created {config.DB_PATH} with {count} products.")


if __name__ == "__main__":
    main()
