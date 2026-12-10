"""The page is split into HTML + CSS + JS files; make sure every reference resolves and no code crept back inline."""
import re

import pytest

from app.main import STATIC_DIR, create_app


def http_client():
    try:
        import httpx2  # noqa: F401
    except ImportError:
        pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    return TestClient(create_app())


def index_html() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


def test_index_has_no_inline_style_or_script_code():
    html = index_html()
    assert "<style" not in html
    for tag in re.findall(r"<script\b[^>]*>(.*?)</script>", html, flags=re.S):
        assert tag.strip() == "", "inline JavaScript found; put it in app/static/js/"
    for opening in re.findall(r"<script\b[^>]*>", html):
        assert "src=" in opening


def test_every_local_reference_exists_on_disk():
    refs = re.findall(r'(?:href|src)="(/static/[^"]+)"', index_html())
    assert {"/static/css/style.css", "/static/js/app.js", "/static/js/catalog.js", "/static/js/conversation.js",
            "/static/js/vad.js", "/static/js/audio-utils.js", "/static/js/player.js"} <= set(refs)
    for ref in refs:
        assert (STATIC_DIR / ref.removeprefix("/static/")).is_file(), ref


def test_static_files_are_served_with_the_right_types():
    client = http_client()
    assert "FreshMart" in client.get("/").text
    expected = {
        "/static/css/style.css": "text/css",
        "/static/js/app.js": "javascript",
        "/static/js/catalog.js": "javascript",
        "/static/js/conversation.js": "javascript",
        "/static/js/worklet.js": "javascript",
    }
    for path, content_type in expected.items():
        response = client.get(path)
        assert response.status_code == 200, path
        assert content_type in response.headers["content-type"], path


def test_every_element_id_used_by_the_scripts_exists_in_the_html():
    html = index_html()
    ids = set(re.findall(r'\sid="([^"]+)"', html))
    used = set()
    for name in ("app.js", "catalog.js", "conversation.js"):
        code = (STATIC_DIR / "js" / name).read_text(encoding="utf-8")
        used |= set(re.findall(r"getElementById\('([^']+)'\)", code))
    assert used - ids == set()
