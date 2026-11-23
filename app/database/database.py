"""SQLite access: connection helper and schema."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from app import config

SCHEMA = """
DROP TABLE IF EXISTS products;

CREATE TABLE products (
    product_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL,
    brand       TEXT    NOT NULL,
    category    TEXT    NOT NULL,
    size        TEXT    NOT NULL,          -- e.g. '1 L', '330 ml', '500 g'
    price       REAL    NOT NULL CHECK (price >= 0),
    stock       INTEGER NOT NULL CHECK (stock >= 0),
    description TEXT    NOT NULL,
    aliases     TEXT    NOT NULL DEFAULT ''  -- comma-separated alternative names
);

CREATE INDEX idx_products_category ON products (category);
"""


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else config.DB_PATH
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    """Drops and recreates the products table."""
    conn.executescript(SCHEMA)
