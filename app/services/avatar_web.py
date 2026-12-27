"""Web image search avatar source.

Given a character name, scrape the first usable Bing Images result and use it
as a placeholder avatar. Results are cached on disk (``data/avatar_web/``) so a
name is only searched once; failures are negatively cached for a while so a
bad name doesn't hammer the network on every message.

Register as the active source via ``avatar.set_avatar_source(web_avatar)``.
Any failure raises, and ``avatar.render_avatar`` falls back to the built-in
text avatar.
"""

from __future__ import annotations

import hashlib
import html as html_mod
import io
import json
import logging
import os
import random
import re
import threading
import time
import urllib.parse
from typing import Optional

import httpx
from PIL import Image

logger = logging.getLogger(__name__)

_DIR = os.path.join("data", "avatar_web")
_MISS_PATH = os.path.join(_DIR, "_misses.json")
_MISS_TTL = 24 * 3600  # re-try a failed name after a day

_TIMEOUT = 8.0
_MAX_BYTES = 8 * 1024 * 1024
_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
)
_HEADERS = {
    "User-Agent": _UA,
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

# Bing embeds each result as JSON in a data-m / m="..." attribute; murl is the
# original full-size image URL. Bing is only a fallback -- its results grid is
# rendered client-side and frequently comes back empty (or wildly off-topic)
# for CJK queries, so Baidu Images is the primary source.
_MURL_RE = re.compile(r'"murl":"(.*?)"')

_BAIDU_URL = "https://image.baidu.com/search/acjson"
_BAIDU_HEADERS = {**_HEADERS, "Referer": "https://image.baidu.com/"}

# Search query built from the character name. Overridable via AVATAR_QUERY_TEMPLATE.
_DEFAULT_QUERY_TEMPLATE = "{name} 写真 美图"

_lock = threading.Lock()
_misses: Optional[dict[str, float]] = None


# --- negative cache -------------------------------------------------------
def _load_misses() -> dict[str, float]:
    global _misses
    if _misses is None:
        try:
            with open(_MISS_PATH, encoding="utf-8") as f:
                _misses = json.load(f)
        except Exception:
            _misses = {}
    return _misses


def _is_missed(name: str) -> bool:
    with _lock:
        ts = _load_misses().get(name)
    return bool(ts and (time.time() - ts) < _MISS_TTL)


def _mark_miss(name: str) -> None:
    with _lock:
        m = _load_misses()
        m[name] = time.time()
        try:
            os.makedirs(_DIR, exist_ok=True)
            tmp = _MISS_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(m, f, ensure_ascii=False, indent=2)
            os.replace(tmp, _MISS_PATH)
        except Exception:
            logger.debug("Could not persist avatar miss cache", exc_info=True)


# --- disk cache -----------------------------------------------------------
def _cache_path(name: str, size: int) -> str:
    # Hash the resolved query, not just the name, so changing
    # AVATAR_QUERY_TEMPLATE naturally invalidates previously cached images.
    h = hashlib.sha1(_query_for(name).encode("utf-8")).hexdigest()[:16]
    return os.path.join(_DIR, f"{h}_{size}.png")


def _read_cached(name: str, size: int) -> Optional[bytes]:
    path = _cache_path(name, size)
    try:
        with open(path, "rb") as f:
            data = f.read()
        return data or None
    except Exception:
        return None


def _write_cached(name: str, size: int, data: bytes) -> None:
    try:
        os.makedirs(_DIR, exist_ok=True)
        path = _cache_path(name, size)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except Exception:
        logger.debug("Could not cache web avatar for %r", name, exc_info=True)


# --- search + fetch -------------------------------------------------------
def _baidu_urls(query: str, limit: int = 20) -> list[str]:
    """Image URLs from Baidu Images (primary source; handles CJK names well)."""
    params = {
        "tn": "resultjson_com",
        "logid": "1",
        "ipn": "rj",
        "word": query,
        "queryWord": query,
        "pn": "0",
        "rn": str(max(limit, 30)),
        "ie": "utf-8",
        "oe": "utf-8",
    }
    with httpx.Client(timeout=_TIMEOUT, headers=_BAIDU_HEADERS, follow_redirects=True) as client:
        resp = client.get(_BAIDU_URL, params=params)
        resp.raise_for_status()
        # Baidu emits invalid JSON (escaped single quotes) in some titles.
        payload = json.loads(resp.text.replace("\\'", "'"))

    urls: list[str] = []
    for item in payload.get("data") or []:
        if not isinstance(item, dict):
            continue
        # middleURL/thumbURL are Baidu-hosted and reliably fetchable; hoverURL
        # and replaceUrl point at the origin site and often 403.
        for field in ("middleURL", "thumbURL", "hoverURL"):
            u = item.get(field)
            if u and u.startswith("http") and u not in urls:
                urls.append(u)
                break
        if len(urls) >= limit:
            break
    return urls


def _bing_urls(query: str, limit: int = 8) -> list[str]:
    """Image URLs scraped from Bing Images (fallback source)."""
    url = "https://www.bing.com/images/search?" + urllib.parse.urlencode(
        {"q": query, "form": "HDRSC2", "first": "1"}
    )
    with httpx.Client(timeout=_TIMEOUT, headers=_HEADERS, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        html = resp.text

    urls: list[str] = []
    # Bing HTML-escapes the embedded JSON in the m="..." attributes.
    for source in (html, html_mod.unescape(html)):
        for raw in _MURL_RE.findall(source):
            try:
                u = raw.encode().decode("unicode_escape")
            except Exception:
                u = raw
            u = u.replace("\\/", "/")
            if u.startswith("http") and u not in urls:
                urls.append(u)
            if len(urls) >= limit:
                return urls
    return urls


def search_image_urls(query: str, limit: int = 20) -> list[str]:
    """Candidate image URLs for ``query``, Baidu first then Bing."""
    urls: list[str] = []
    for engine in (_baidu_urls, _bing_urls):
        try:
            for u in engine(query, limit):
                if u not in urls:
                    urls.append(u)
        except Exception:
            logger.debug("Image search engine %s failed", engine.__name__, exc_info=True)
        if len(urls) >= limit:
            break
    return urls[:limit]


def _fetch(url: str) -> Optional[bytes]:
    try:
        with httpx.Client(timeout=_TIMEOUT, headers=_HEADERS, follow_redirects=True) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                ctype = resp.headers.get("content-type", "")
                if ctype and not ctype.startswith("image/"):
                    return None
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > _MAX_BYTES:
                        return None
                return bytes(buf)
    except Exception:
        logger.debug("Avatar image fetch failed: %s", url, exc_info=True)
        return None


def _to_square_png(data: bytes, size: int) -> bytes:
    """Center-crop to a square and re-encode as PNG at ``size``x``size``."""
    img = Image.open(io.BytesIO(data))
    img.load()
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    elif img.mode == "L":
        img = img.convert("RGB")

    w, h = img.size
    if w < 64 or h < 64:
        raise ValueError(f"image too small: {w}x{h}")
    side = min(w, h)
    # bias the crop toward the top — faces usually live in the upper half
    top = max(0, (h - side) // 4)
    img = img.crop(((w - side) // 2, top, (w - side) // 2 + side, top + side))
    img = img.resize((size, size), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _query_for(name: str) -> str:
    """Build the image-search query for a character name.

    Override with ``AVATAR_QUERY_TEMPLATE`` (must contain ``{name}``), e.g.
    ``AVATAR_QUERY_TEMPLATE="{name} 高清 壁纸"``.
    """
    tpl = os.getenv("AVATAR_QUERY_TEMPLATE", "").strip() or _DEFAULT_QUERY_TEMPLATE
    try:
        return tpl.format(name=name)
    except Exception:
        logger.warning("Bad AVATAR_QUERY_TEMPLATE %r, using default", tpl)
        return _DEFAULT_QUERY_TEMPLATE.format(name=name)


def cache_enabled() -> bool:
    """Whether web avatars are cached on disk.

    Set ``AVATAR_CACHE=0`` to re-search on every render, so a character shows a
    different picture each time. Costs one search + download per render.
    """
    return os.getenv("AVATAR_CACHE", "1").strip().lower() not in ("0", "false", "no", "off")


def web_avatar(name: str, size: int = 256) -> bytes:
    """Avatar source: a usable web image for ``name``, cropped to a square.

    With caching on (default) a name resolves to the same picture every time.
    With ``AVATAR_CACHE=0`` each call re-searches and picks a random result, so
    the character shows a different picture each time.

    Raises on failure so ``avatar.render_avatar`` falls back to the text avatar.
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("empty name")

    caching = cache_enabled()

    if caching:
        cached = _read_cached(name, size)
        if cached:
            return cached
        if _is_missed(name):
            raise RuntimeError(f"web avatar recently unavailable for {name!r}")

    urls = search_image_urls(_query_for(name))
    if not caching:
        # Shuffle so repeated renders vary instead of always taking the
        # first result (search ranking is largely stable between calls).
        urls = list(urls)
        random.shuffle(urls)

    for url in urls:
        raw = _fetch(url)
        if not raw:
            continue
        try:
            png = _to_square_png(raw, size)
        except Exception:
            continue
        if caching:
            _write_cached(name, size, png)
        logger.info("Web avatar for %r from %s", name, url[:120])
        return png

    if caching:
        _mark_miss(name)
    raise RuntimeError(f"no usable web image for {name!r}")


def clear_cache(name: Optional[str] = None, size: int = 256) -> None:
    """Drop cached web avatars (one name, or everything)."""
    global _misses
    if name:
        for p in (_cache_path(name, size),):
            try:
                os.remove(p)
            except OSError:
                pass
        with _lock:
            _load_misses().pop(name, None)
        return
    try:
        for f in os.listdir(_DIR):
            if f.endswith(".png"):
                os.remove(os.path.join(_DIR, f))
    except OSError:
        pass
    with _lock:
        _misses = {}
    try:
        os.remove(_MISS_PATH)
    except OSError:
        pass
