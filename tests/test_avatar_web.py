"""Tests for the web-search avatar source (no network — everything stubbed)."""

from __future__ import annotations

import io
import json
import os

import pytest
from PIL import Image

from app.services import avatar, avatar_web


def _png(w: int, h: int, color: tuple = (10, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _isolate_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(avatar_web, "_DIR", str(tmp_path / "avatar_web"))
    monkeypatch.setattr(avatar_web, "_MISS_PATH", str(tmp_path / "avatar_web" / "_misses.json"))
    monkeypatch.setattr(avatar_web, "_misses", {})
    monkeypatch.delenv("AVATAR_CACHE", raising=False)


def test_bing_search_parses_escaped_html(monkeypatch):
    html = 'x m="{&quot;murl&quot;:&quot;https://e.com/a.jpg&quot;}" y'

    class _R:
        text = html

        def raise_for_status(self):
            pass

    class _C:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, **kw):
            return _R()

    monkeypatch.setattr(avatar_web.httpx, "Client", _C)
    assert avatar_web._bing_urls("someone") == ["https://e.com/a.jpg"]


def test_baidu_search_prefers_baidu_hosted_urls(monkeypatch):
    payload = {
        "data": [
            {"middleURL": "https://img.baidu.com/1.jpg", "hoverURL": "https://origin/1.jpg"},
            {"thumbURL": "https://img.baidu.com/2.jpg"},
            {},  # Baidu pads the array with an empty trailing object
        ]
    }

    class _R:
        # Baidu emits invalid JSON: backslash-escaped single quotes in titles.
        text = json.dumps(payload)[:-1] + r''', "extra": "it\'s here"}'''

        def raise_for_status(self):
            pass

    class _C:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, **kw):
            return _R()

    monkeypatch.setattr(avatar_web.httpx, "Client", _C)
    assert avatar_web._baidu_urls("someone") == [
        "https://img.baidu.com/1.jpg",
        "https://img.baidu.com/2.jpg",
    ]


def test_search_falls_back_to_bing_when_baidu_fails(monkeypatch):
    monkeypatch.setattr(
        avatar_web, "_baidu_urls", lambda q, limit=20: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    monkeypatch.setattr(avatar_web, "_bing_urls", lambda q, limit=20: ["https://b.com/x.jpg"])
    assert avatar_web.search_image_urls("someone") == ["https://b.com/x.jpg"]


def test_search_skips_bing_when_baidu_satisfies_limit(monkeypatch):
    monkeypatch.setattr(avatar_web, "_baidu_urls", lambda q, limit=20: [f"u{i}" for i in range(limit)])
    monkeypatch.setattr(avatar_web, "_bing_urls", lambda q, limit=20: pytest.fail("bing called"))
    assert len(avatar_web.search_image_urls("someone", limit=5)) == 5


def test_web_avatar_returns_square_png_and_caches(monkeypatch):
    calls = []
    monkeypatch.setattr(avatar_web, "search_image_urls", lambda q, limit=8: (calls.append(q), ["u1"])[1])
    monkeypatch.setattr(avatar_web, "_fetch", lambda u: _png(600, 900))

    data = avatar_web.web_avatar("林深", 128)
    assert Image.open(io.BytesIO(data)).size == (128, 128)

    # second call is served from disk cache: no new search
    monkeypatch.setattr(avatar_web, "search_image_urls", lambda q, limit=8: pytest.fail("re-searched"))
    assert avatar_web.web_avatar("林深", 128) == data
    assert len(calls) == 1


def test_skips_unusable_candidates(monkeypatch):
    monkeypatch.setattr(avatar_web, "search_image_urls", lambda q, limit=8: ["bad", "tiny", "good"])
    monkeypatch.setattr(
        avatar_web,
        "_fetch",
        lambda u: {"bad": None, "tiny": _png(16, 16), "good": _png(400, 400)}[u],
    )
    assert Image.open(io.BytesIO(avatar_web.web_avatar("阿true", 64))).size == (64, 64)


def test_negative_cache_prevents_repeat_search(monkeypatch):
    n = {"c": 0}

    def _search(q, limit=8):
        n["c"] += 1
        return []

    monkeypatch.setattr(avatar_web, "search_image_urls", _search)
    for _ in range(3):
        with pytest.raises(Exception):
            avatar_web.web_avatar("查无此人", 64)
    assert n["c"] == 1


def test_query_template_default_and_override(monkeypatch):
    monkeypatch.delenv("AVATAR_QUERY_TEMPLATE", raising=False)
    assert avatar_web._query_for("林深") == "林深 写真 美图"

    monkeypatch.setenv("AVATAR_QUERY_TEMPLATE", "{name} 高清 壁纸")
    assert avatar_web._query_for("林深") == "林深 高清 壁纸"

    # a template without {name} (or with a bad key) must not crash
    monkeypatch.setenv("AVATAR_QUERY_TEMPLATE", "{nope}")
    assert avatar_web._query_for("林深") == "林深 写真 美图"


def test_query_template_change_invalidates_cache(monkeypatch):
    monkeypatch.setenv("AVATAR_QUERY_TEMPLATE", "{name} A")
    first = avatar_web._cache_path("林深", 256)
    monkeypatch.setenv("AVATAR_QUERY_TEMPLATE", "{name} B")
    assert avatar_web._cache_path("林深", 256) != first


def test_uncached_mode_researches_and_varies(monkeypatch):
    monkeypatch.setenv("AVATAR_CACHE", "0")
    searches = []
    monkeypatch.setattr(
        avatar_web,
        "search_image_urls",
        lambda q, limit=20: (searches.append(q), ["u1", "u2", "u3"])[1],
    )
    seen = {"u1": _png(300, 300, (1, 2, 3)), "u2": _png(300, 300, (9, 9, 9)), "u3": _png(300, 300, (7, 0, 7))}
    monkeypatch.setattr(avatar_web, "_fetch", lambda u: seen[u])
    # force a deterministic but non-first pick
    monkeypatch.setattr(avatar_web.random, "shuffle", lambda lst: lst.reverse())

    first = avatar_web.web_avatar("林深", 64)
    second = avatar_web.web_avatar("林深", 64)

    assert len(searches) == 2, "uncached mode must re-search every call"
    assert first == second == avatar_web._to_square_png(seen["u3"], 64)
    # nothing written to disk
    assert not os.path.exists(avatar_web._cache_path("林深", 64))


def test_uncached_mode_skips_negative_cache(monkeypatch):
    monkeypatch.setenv("AVATAR_CACHE", "0")
    n = {"c": 0}

    def _search(q, limit=20):
        n["c"] += 1
        return []

    monkeypatch.setattr(avatar_web, "search_image_urls", _search)
    for _ in range(3):
        with pytest.raises(Exception):
            avatar_web.web_avatar("查无此人", 64)
    assert n["c"] == 3, "uncached mode must retry, not honour the miss cache"
    assert not os.path.exists(avatar_web._MISS_PATH)


def test_image_key_cache_disabled_when_uncached(monkeypatch):
    monkeypatch.setenv("AVATAR_CACHE", "0")
    monkeypatch.setattr(avatar, "render_avatar", lambda n, s=256: b"PNGBYTES")
    saved = []
    monkeypatch.setattr(avatar, "_save_cache", lambda: saved.append(1))

    uploads = []

    def _upload(data):
        uploads.append(data)
        return f"key{len(uploads)}"

    assert avatar.get_image_key("林深", _upload) == "key1"
    assert avatar.get_image_key("林深", _upload) == "key2", "must re-upload, not reuse"
    assert saved == [], "must not grow avatar_keys.json"


def test_render_avatar_falls_back_to_text(monkeypatch):
    monkeypatch.setattr(avatar, "_source", avatar.web_search_avatar)
    monkeypatch.setattr(avatar_web, "search_image_urls", lambda q, limit=8: [])

    data = avatar.render_avatar("无网之人", 96)
    assert Image.open(io.BytesIO(data)).size == (96, 96)
    assert data == avatar.text_avatar("无网之人", 96)
