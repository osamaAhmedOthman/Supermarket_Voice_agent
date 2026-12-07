"""Product tools: the ONLY way the LLM can read the supermarket database.

Two tools on purpose (every extra tool call is another LLM round trip):
  - search_products: find products by keywords/category/brand, with price and stock
  - get_product:     full details for one product_id

Matching is fuzzy and size-aware because speech-to-text output is messy
("Pepsy one litre" must still find Pepsi 1 L).
"""
from __future__ import annotations

import logging
import re
import sqlite3
from pathlib import Path

from rapidfuzz import fuzz

from app.config import CURRENCY
from app.database import get_connection

logger = logging.getLogger(__name__)

CATEGORIES = ["Drinks", "Dairy", "Snacks", "Grocery", "Cleaning"]
DEFAULT_LIMIT = 5
MAX_LIMIT = 10

MIN_MATCH_SCORE = 50      # products scoring below this are not returned
TOKEN_MATCH_FLOOR = 80    # a word must be at least this similar to count as a match
SIZE_WEIGHT = 0.5         # size words ("1l") count half as much as name words
BRAND_FILTER_MIN = 80

# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

_NUMBER_WORDS = {"half": "0.5", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5"}

_UNITS = {
    "ml": r"(?:milliliters?|millilitres?|mls?)",
    "l": r"(?:liters?|litres?|ltrs?|l)",
    "kg": r"(?:kilograms?|kilos?|kgs?)",
    "g": r"(?:grams?|gms?|g)",
}
_ALL_UNITS = "|".join(_UNITS.values())

# "one litre" -> "1 litre" (only when a unit follows, so product names are safe)
_NUMBER_WORD_RE = re.compile(rf"\b({'|'.join(_NUMBER_WORDS)})\b(?=\s*(?:{_ALL_UNITS})\b)")
# "1 liter" / "1 L" / "1litre" -> "1l"
_UNIT_RES = [
    (re.compile(rf"\b(\d+(?:\.\d+)?)\s*{pattern}\b"), rf"\1{canon}")
    for canon, pattern in _UNITS.items()
]
_SIZE_TOKEN = re.compile(r"^\d+(?:\.\d+)?(?:ml|l|kg|g)$")

_STOPWORDS = {
    "a", "an", "the", "do", "you", "have", "any", "some", "of", "for", "is", "it", "how",
    "much", "does", "cost", "price", "available", "in", "stock", "product", "products",
    "item", "items", "please", "i", "me", "want", "need", "got", "what", "brands", "brand",
    "kind", "kinds", "type", "types",
}


def normalize(text: str) -> str:
    text = text.lower().replace("-", " ")
    text = _NUMBER_WORD_RE.sub(lambda m: _NUMBER_WORDS[m.group(1)], text)
    for pattern, replacement in _UNIT_RES:
        text = pattern.sub(replacement, text)
    text = re.sub(r"[^\w.\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return [t for t in (tok.strip(".") for tok in normalize(text).split()) if t]


def _query_tokens(query: str | None) -> list[str]:
    if not query:
        return []
    return [t for t in tokenize(query) if t not in _STOPWORDS]


def _score(query_tokens: list[str], doc_tokens: set[str]) -> float:
    """0-100: weighted average of how well each query word is found in the product."""
    total = weight_sum = 0.0
    for token in query_tokens:
        if _SIZE_TOKEN.match(token):
            weight = SIZE_WEIGHT
            similarity = 100.0 if token in doc_tokens else 0.0
        else:
            weight = 1.0
            best = max((fuzz.ratio(token, d) for d in doc_tokens), default=0.0)
            similarity = best if best >= TOKEN_MATCH_FLOOR else 0.0
        total += similarity * weight
        weight_sum += weight
    return total / weight_sum if weight_sum else 0.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _row_to_dict(row: sqlite3.Row, score: float | None = None) -> dict:
    product = {
        "product_id": row["product_id"],
        "name": row["name"],
        "brand": row["brand"],
        "category": row["category"],
        "size": row["size"],
        "price": row["price"],
        "currency": CURRENCY,
        "stock": row["stock"],
        "in_stock": row["stock"] > 0,
        "description": row["description"],
    }
    if score is not None:
        product["match_score"] = round(score, 1)
    return product


def _clean_limit(limit) -> int:
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        return DEFAULT_LIMIT
    return max(1, min(limit, MAX_LIMIT))


def _canonical_category(category: str) -> str | None:
    for known in CATEGORIES:
        if known.lower() == category.strip().lower():
            return known
    return None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def search_products(
    query: str | None = None,
    category: str | None = None,
    brand: str | None = None,
    limit: int = DEFAULT_LIMIT,
    db_path: str | Path | None = None,
) -> dict:
    limit = _clean_limit(limit)

    canonical_category = None
    if category:
        canonical_category = _canonical_category(category)
        if canonical_category is None:
            return {"error": f"Unknown category '{category}'.", "valid_categories": CATEGORIES}

    query_tokens = _query_tokens(query)
    if not query_tokens and not canonical_category and not brand:
        return {"error": "Provide at least a query, a category or a brand."}

    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM products").fetchall()
    finally:
        conn.close()

    brand_norm = normalize(brand) if brand else None
    scored: list[tuple[float, sqlite3.Row]] = []
    for row in rows:
        if canonical_category and row["category"] != canonical_category:
            continue
        if brand_norm and fuzz.token_set_ratio(brand_norm, normalize(row["brand"])) < BRAND_FILTER_MIN:
            continue
        if query_tokens:
            haystack = f"{row['brand']} {row['name']} {row['size']} {row['category']} {row['aliases']}"
            score = _score(query_tokens, set(tokenize(haystack)))
            if score < MIN_MATCH_SCORE:
                continue
        else:
            score = 100.0
        scored.append((score, row))

    scored.sort(key=lambda item: (-item[0], item[1]["name"].lower(), item[1]["brand"].lower()))
    matches = [_row_to_dict(row, score) for score, row in scored[:limit]]

    # total_count is how many products match; count is how many are returned. They differ when the
    # list was cut by `limit`, and the model must know, or it will present a partial list as complete.
    total = len(scored)
    result = {"query": query, "count": len(matches), "total_count": total, "matches": matches}
    if not matches:
        result["note"] = "No matching products in the catalog."
    elif total > len(matches):
        result["note"] = (
            f"Showing {len(matches)} of {total} matching products. Tell the customer how many match in total "
            "and offer to narrow down by brand or size, or search again with a higher limit."
        )
    return result


def get_product(product_id: int, db_path: str | Path | None = None) -> dict:
    try:
        product_id = int(product_id)
    except (TypeError, ValueError):
        return {"error": f"Invalid product_id '{product_id}'."}

    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM products WHERE product_id = ?", (product_id,)).fetchone()
    finally:
        conn.close()

    if row is None:
        return {"error": f"No product with id {product_id}."}
    return _row_to_dict(row)


# ---------------------------------------------------------------------------
# What the LLM sees + dispatcher
# ---------------------------------------------------------------------------

TOOL_FUNCTIONS = {
    "search_products": search_products,
    "get_product": get_product,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": (
                "Search the supermarket catalog. Use it for ANY question about whether we carry a "
                "product, its price, stock, size or brand, to compare products, or to list products "
                "in a category. Put only the product keywords in 'query' (brand, product, size), "
                "for example 'Pepsi 1 liter'. Returns matches ranked by relevance, each with price, "
                "stock, size and description. The result has total_count: if it is larger than count, "
                "more products match than are shown."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Product keywords, e.g. 'Pepsi 1 liter' or 'milk'."},
                    "category": {"type": "string", "enum": CATEGORIES, "description": "Optional category filter."},
                    "brand": {"type": "string", "description": "Optional brand filter, e.g. 'Delta Farms'."},
                    "limit": {"type": "integer", "description": f"Max results (default {DEFAULT_LIMIT}, max {MAX_LIMIT})."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product",
            "description": "Get the full details of one product by its product_id (from a previous search).",
            "parameters": {
                "type": "object",
                "properties": {"product_id": {"type": "integer", "description": "The product_id."}},
                "required": ["product_id"],
            },
        },
    },
]


def call_tool(name: str, arguments: dict, db_path: str | Path | None = None) -> dict:
    """Run a tool by name. Never raises: errors come back as {'error': ...} for the LLM."""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"error": f"Unknown tool '{name}'."}
    try:
        return function(**arguments, db_path=db_path)
    except TypeError as exc:
        return {"error": f"Invalid arguments for {name}: {exc}"}
    except Exception:  # a broken tool must not crash a live call
        logger.exception("Tool %s failed", name)
        return {"error": f"Tool {name} failed."}
