"""Character avatar generation and Feishu card rendering.

Pipeline:
  character name -> avatar image (pluggable source) -> Feishu image_key (cached) -> card element

Image sources are pluggable. The default is :func:`web_search_avatar`, which
searches the web for a picture of the character name and uses the first usable
result as a placeholder; if the search or download fails it falls back to
:func:`text_avatar` (deterministic initial glyph on a name-derived color).
Set ``AVATAR_SOURCE=text`` to disable the network lookup entirely, or register
your own callable ``(name: str, size: int) -> bytes`` via ``set_avatar_source()``.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import threading
from typing import Callable, Optional

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

AvatarSource = Callable[[str, int], bytes]

# --- palette: muted, readable behind white glyphs -------------------------
_PALETTE = [
    (0x5B, 0x8C, 0xC7), (0x6A, 0xA8, 0x4F), (0xC0, 0x7A, 0x4B),
    (0x9B, 0x6B, 0xB5), (0xC7, 0x5B, 0x6E), (0x4F, 0xA3, 0xA3),
    (0xB5, 0x8B, 0x3E), (0x7A, 0x7F, 0xC2), (0xA8, 0x5A, 0x94),
    (0x4E, 0x8B, 0x7A), (0xC2, 0x6B, 0x3E), (0x6B, 0x82, 0x9B),
]

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


def _color_for(name: str) -> tuple[int, int, int]:
    h = hashlib.md5(name.encode("utf-8")).digest()
    return _PALETTE[h[0] % len(_PALETTE)]


def _glyph_for(name: str) -> str:
    """Pick the display glyph.

    For CJK names use the *last* character (the distinguishing given-name
    char) so siblings sharing a surname don't collide: 许曦文/许曦宁/许曦恩
    render as 文/宁/恩 instead of three identical 许.
    Latin names use up to 2 chars.
    """
    s = (name or "?").strip()
    if not s:
        return "?"
    cjk = [c for c in s if "\u4e00" <= c <= "\u9fff"]
    if cjk:
        return cjk[-1]
    return s[:2].upper()


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def text_avatar(name: str, size: int = 256) -> bytes:
    """Deterministic text avatar: name glyph centered on a name-derived color."""
    bg = _color_for(name)
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)

    glyph = _glyph_for(name)
    font = _load_font(int(size * (0.46 if len(glyph) > 1 else 0.54)))

    l, t, r, b = draw.textbbox((0, 0), glyph, font=font)
    draw.text(
        ((size - (r - l)) / 2 - l, (size - (b - t)) / 2 - t),
        glyph,
        font=font,
        fill=(255, 255, 255),
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# --- pluggable source -----------------------------------------------------
def web_search_avatar(name: str, size: int = 256) -> bytes:
    """Placeholder avatar: first usable web image search result for the name.

    Delegates to :mod:`app.services.avatar_web` (imported lazily so the network
    code stays optional). Raises on failure -> ``render_avatar`` falls back to
    :func:`text_avatar`.
    """
    from app.services.avatar_web import web_avatar

    return web_avatar(name, size)


# AVATAR_SOURCE=web (default) searches the web for a placeholder image;
# AVATAR_SOURCE=text uses the deterministic glyph avatar.
_source: AvatarSource = (
    text_avatar
    if os.getenv("AVATAR_SOURCE", "web").strip().lower() == "text"
    else web_search_avatar
)


def set_avatar_source(fn: AvatarSource) -> None:
    """Swap the image source (e.g. a real generator) at runtime."""
    global _source
    _source = fn
    logger.info("Avatar source set to %s", getattr(fn, "__name__", fn))


def render_avatar(name: str, size: int = 256) -> bytes:
    """Produce avatar bytes via the active source, falling back to text avatar."""
    try:
        return _source(name, size)
    except Exception:
        logger.warning("Avatar source failed for %r, using text avatar", name, exc_info=True)
        return text_avatar(name, size)


# --- feishu image_key cache ----------------------------------------------
_CACHE_PATH = os.path.join("data", "avatar_keys.json")
_lock = threading.Lock()
_cache: Optional[dict[str, str]] = None


def _load_cache() -> dict[str, str]:
    global _cache
    if _cache is None:
        try:
            with open(_CACHE_PATH, encoding="utf-8") as f:
                _cache = json.load(f)
        except Exception:
            _cache = {}
    return _cache


def _save_cache() -> None:
    os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
    tmp = _CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_cache or {}, f, ensure_ascii=False, indent=2)
    os.replace(tmp, _CACHE_PATH)


def _cache_key(name: str, data: bytes) -> str:
    """Key on name + content hash so regenerated art invalidates naturally."""
    return f"{name}:{hashlib.sha1(data).hexdigest()[:12]}"


def _key_cache_enabled() -> bool:
    """Whether Feishu image_keys are cached.

    Disabled automatically when web avatars are uncached: the picture changes
    every render, so every entry would be a one-time miss and the cache file
    would grow without bound.
    """
    if os.getenv("AVATAR_CACHE", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    return True


def get_image_key(name: str, upload_fn: Callable[[bytes], Optional[str]], size: int = 256) -> Optional[str]:
    """Return a Feishu image_key for the character, uploading only on cache miss.

    ``upload_fn`` takes PNG bytes and returns an image_key (keeps this module
    free of transport concerns and easy to test).
    """
    data = render_avatar(name, size)

    if not _key_cache_enabled():
        return upload_fn(data)

    key = _cache_key(name, data)

    with _lock:
        cache = _load_cache()
        if key in cache:
            return cache[key]

    image_key = upload_fn(data)
    if not image_key:
        return None

    with _lock:
        _load_cache()[key] = image_key
        _save_cache()
    return image_key


# --- feature toggle (per-chat) --------------------------------------------
_TOGGLE_PATH = os.path.join("data", "avatar_enabled.json")
_toggle: Optional[dict[str, bool]] = None


def _load_toggle() -> dict[str, bool]:
    global _toggle
    if _toggle is None:
        try:
            with open(_TOGGLE_PATH, encoding="utf-8") as f:
                _toggle = json.load(f)
        except Exception:
            _toggle = {}
    return _toggle


def is_enabled(chat_id: str, default: bool = False) -> bool:
    """Whether avatar rendering is on for this chat (falls back to global)."""
    with _lock:
        t = _load_toggle()
        if chat_id in t:
            return bool(t[chat_id])
        return bool(t.get("*", default))


def set_enabled(chat_id: str, value: bool) -> None:
    """Turn avatar rendering on/off for a chat (use '*' for the global default)."""
    with _lock:
        t = _load_toggle()
        t[chat_id] = bool(value)
        os.makedirs(os.path.dirname(_TOGGLE_PATH), exist_ok=True)
        tmp = _TOGGLE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(t, f, ensure_ascii=False, indent=2)
        os.replace(tmp, _TOGGLE_PATH)
    logger.info("Avatar rendering %s for %s", "enabled" if value else "disabled", chat_id)


def source_name() -> str:
    """Human-readable name of the active image source."""
    return getattr(_source, "__name__", str(_source))


# --- card element ---------------------------------------------------------
def avatar_card_element(image_key: str, name: str, subtitle: str = "") -> dict:
    """A compact avatar + name row for a Feishu card."""
    text = f"**{name}**" + (f"\n{subtitle}" if subtitle else "")
    return {
        "tag": "column_set",
        "flex_mode": "none",
        "columns": [
            {
                "tag": "column",
                "width": "60px",
                "elements": [{
                    "tag": "img",
                    "img_key": image_key,
                    "alt": {"tag": "plain_text", "content": name},
                    "mode": "fit_horizontal",
                    "preview": False,
                }],
            },
            {
                "tag": "column",
                "width": "weighted",
                "weight": 1,
                "vertical_align": "center",
                "elements": [{
                    "tag": "div",
                    "text": {"tag": "lark_md", "content": text},
                }],
            },
        ],
    }
