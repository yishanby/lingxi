"""Feishu WebSocket long-connection — runs as a separate process.

Started by main.py on startup. Communicates with the FastAPI app via its REST API.
All handlers are SYNCHRONOUS — SDK callbacks run inside the WS event loop,
so we use synchronous httpx/requests calls everywhere.
"""

from __future__ import annotations

import json
import logging
import sys
import os
import time
import threading
from collections import OrderedDict

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import httpx
import lark_oapi as lark
from lark_oapi.event.dispatcher_handler import EventDispatcherHandler
from lark_oapi.ws import Client as WsClient

from app.config import settings
from app.services import feishu_card_builder

# ── Event deduplication ──────────────────────────────────────────────────────
_seen_events: OrderedDict[str, float] = OrderedDict()
_seen_events_lock = threading.Lock()
_MAX_SEEN = 500


def _is_duplicate_event(event_id: str) -> bool:
    """Return True if we've already processed this event_id."""
    if not event_id:
        return False
    with _seen_events_lock:
        if event_id in _seen_events:
            return True
        _seen_events[event_id] = time.time()
        # Prune old entries
        while len(_seen_events) > _MAX_SEEN:
            _seen_events.popitem(last=False)
        return False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s – %(message)s",
)
logger = logging.getLogger("feishu_ws_worker")

API_BASE = f"http://127.0.0.1:{settings.app_port}"

# ── Feishu REST API helpers (SYNCHRONOUS) ────────────────────────────────────

_FEISHU_BASE = "https://open.feishu.cn/open-apis"
_tenant_token: str = ""
_tenant_token_expires: float = 0.0


def get_tenant_access_token() -> str:
    global _tenant_token, _tenant_token_expires

    if _tenant_token and time.time() < _tenant_token_expires - 60:
        return _tenant_token

    url = f"{_FEISHU_BASE}/auth/v3/tenant_access_token/internal"
    body = {"app_id": settings.feishu_app_id, "app_secret": settings.feishu_app_secret}
    with httpx.Client(timeout=10) as client:
        resp = client.post(url, json=body)
        resp.raise_for_status()
        data = resp.json()

    if data.get("code") != 0:
        raise RuntimeError(f"Feishu token error: {data}")

    _tenant_token = data["tenant_access_token"]
    _tenant_token_expires = time.time() + data.get("expire", 7200)
    return _tenant_token


def _feishu_headers() -> dict[str, str]:
    token = get_tenant_access_token()
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def send_text(chat_id: str, text: str):
    url = f"{_FEISHU_BASE}/im/v1/messages?receive_id_type=chat_id"
    import json as _json
    content_str = _json.dumps({"text": text}, ensure_ascii=False)
    body = {
        "receive_id": chat_id,
        "msg_type": "text",
        "content": content_str,
    }
    with httpx.Client(timeout=30) as client:
        resp = client.post(url, headers=_feishu_headers(), json=body)
        r = resp.json()
        if r.get("code") != 0:
            logger.error(f"send_text failed: {r}")
        return r


def send_card(chat_id: str, card: dict):
    url = f"{_FEISHU_BASE}/im/v1/messages?receive_id_type=chat_id"
    body = {
        "receive_id": chat_id,
        "msg_type": "interactive",
        "content": json.dumps(card, ensure_ascii=False),
    }
    with httpx.Client(timeout=30) as client:
        resp = client.post(url, headers=_feishu_headers(), json=body)
        r = resp.json()
        if r.get("code") != 0:
            logger.error(f"send_card failed: {r}")
        return r


def build_character_selection_card(characters: list[dict]) -> dict:
    return feishu_card_builder.build_character_selection_card(characters)


def build_reply_card(
    char_name: str,
    content: str,
    *,
    action_suggestions: list[dict] | None = None,
    dice_result: dict | None = None,
    scene_mode: str | None = None,
    writer_role: str | None = None,
    escalated_to_nsfw: bool = False,
) -> dict:
    return feishu_card_builder.build_reply_card(
        char_name,
        content,
        action_suggestions=action_suggestions,
        dice_result=dice_result,
        scene_mode=scene_mode,
        writer_role=writer_role,
        escalated_to_nsfw=escalated_to_nsfw,
    )


# ── Image upload (for character avatars) ───────────────────────────────────

def upload_feishu_image(data: bytes) -> str | None:
    """Upload PNG bytes to Feishu, return image_key (or None on failure)."""
    try:
        token = get_tenant_access_token()
        with httpx.Client(timeout=30) as client:
            resp = client.post(
                f"{_FEISHU_BASE}/im/v1/images",
                headers={"Authorization": f"Bearer {token}"},
                data={"image_type": "message"},
                files={"image": ("avatar.png", data, "image/png")},
            )
        payload = resp.json()
        if payload.get("code") != 0:
            logger.warning(f"upload_feishu_image failed: {payload}")
            return None
        return payload["data"]["image_key"]
    except Exception:
        logger.exception("upload_feishu_image failed")
        return None


def get_character_avatar_key(name: str) -> str | None:
    """Cached image_key for a character's avatar."""
    from app.services.avatar import get_image_key

    return get_image_key(name, upload_feishu_image)


_AVATAR_MAX = 4


def find_characters_in_text(session_id: int, text: str) -> list[str]:
    """Names of known characters mentioned in the reply, in order of appearance.

    Longer names win over shorter ones so a nickname contained in a full name
    doesn't double-count (e.g. 小S vs 小S·徐熙娣).
    """
    from pathlib import Path

    d = Path(f"data/memory/{session_id}/characters")
    if not d.is_dir() or not text:
        return []

    names = sorted(
        (p.stem for p in d.glob("*.md") if p.stem),
        key=len,
        reverse=True,
    )

    found: list[tuple[int, str]] = []
    claimed: list[tuple[int, int]] = []
    for name in names:
        pos = text.find(name)
        if pos < 0:
            continue
        end = pos + len(name)
        # skip if this span sits inside an already-matched (longer) name
        if any(pos >= s and end <= e for s, e in claimed):
            continue
        claimed.append((pos, end))
        found.append((pos, name))

    found.sort()
    return [n for _, n in found[:_AVATAR_MAX]]


def render_avatar_markdown(session_id: int, text: str) -> str:
    """Markdown row of avatars for characters appearing in the reply."""
    names = find_characters_in_text(session_id, text)
    if not names:
        return ""

    parts = []
    for n in names:
        key = get_character_avatar_key(n)
        if key:
            parts.append(f"![{n}]({key})")
    if not parts:
        return ""
    return " ".join(parts) + "\n" + " · ".join(names)


# ── Streaming Card (CardKit) ────────────────────────────────────────────────

_CARDKIT_BASE = "https://open.feishu.cn/open-apis/cardkit/v1/cards"

# Persistent HTTP client for CardKit API — avoids repeated TLS handshakes (~300ms saved per call)
_cardkit_client = httpx.Client(timeout=10, limits=httpx.Limits(max_keepalive_connections=5))


def create_streaming_card(chat_id: str, char_name: str) -> tuple[str, str] | None:
    """Create a CardKit streaming card. Returns (card_id, message_id) or None."""
    try:
        token = get_tenant_access_token()

        card_json = feishu_card_builder.build_streaming_card_json(char_name)

        # Step 1: Create card
        resp = _cardkit_client.post(
            _CARDKIT_BASE,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={"type": "card_json", "data": json.dumps(card_json, ensure_ascii=False)},
        )
        data = resp.json()
        if data.get("code") != 0 or not data.get("data", {}).get("card_id"):
            logger.error(f"Create streaming card failed: {data}")
            return None
        card_id = data["data"]["card_id"]

        # Step 2: Send card as message (retry once on card_id invalid)
        card_content = json.dumps({"type": "card", "data": {"card_id": card_id}})
        for attempt in range(2):
            if attempt > 0:
                import time as _time
                _time.sleep(1)  # Wait for card to propagate
                logger.info(f"Retrying send streaming card (attempt {attempt + 1})")
            msg_resp = _cardkit_client.post(
                f"{_FEISHU_BASE}/im/v1/messages?receive_id_type=chat_id",
                headers=_feishu_headers(),
                json={
                    "receive_id": chat_id,
                    "msg_type": "interactive",
                    "content": card_content,
                    },
                )
            msg_data = msg_resp.json()
            if msg_data.get("code") == 0:
                break
            if attempt == 0 and "cardid is invalid" in msg_data.get("msg", "").lower():
                continue  # Retry
            logger.error(f"Send streaming card failed: {msg_data}")
            return None
        message_id = msg_data["data"]["message_id"]
        logger.info(f"Streaming card created: card_id={card_id}, msg_id={message_id}")
        return card_id, message_id
    except Exception:
        logger.exception("create_streaming_card failed")
        return None


def update_streaming_card(card_id: str, text: str, sequence: int) -> None:
    """Update the content element of a streaming card."""
    try:
        token = get_tenant_access_token()
        _cardkit_client.put(
            f"{_CARDKIT_BASE}/{card_id}/elements/content/content",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={
                "content": text,
                "sequence": sequence,
                "uuid": f"s_{card_id}_{sequence}",
            },
        )
    except Exception as e:
        logger.warning(f"update_streaming_card failed: {e}")


def close_streaming_card(card_id: str, final_text: str, sequence: int) -> None:
    """Close the streaming card (set streaming_mode=false)."""
    try:
        token = get_tenant_access_token()
        # Final content update
        update_streaming_card(card_id, final_text, sequence)
        # Close streaming mode
        _cardkit_client.patch(
            f"{_CARDKIT_BASE}/{card_id}/settings",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={
                "settings": json.dumps({"config": {
                    "streaming_mode": False,
                    "summary": {"content": (final_text or "")[:50]},
                }}),
                "sequence": sequence + 1,
                "uuid": f"c_{card_id}_{sequence + 1}",
            },
            )
        logger.info(f"Streaming card closed: card_id={card_id}")
    except Exception:
        logger.exception("close_streaming_card failed")


import re as _re

def _strip_code_blocks(text: str) -> str:
    """Convert code-fenced status blocks to plain text with dividers for Feishu rendering.
    
    Feishu renders code blocks with horizontal scrollbars which is hard to read.
    Convert ```...``` blocks to plain text with ━━━ dividers.
    Also strips U+FFFD replacement characters (garbled text from streaming).
    """
    def _replace_block(m):
        content = m.group(1).strip()
        return f"━━━━━━━━━━\n{content}\n━━━━━━━━━━"
    
    result = _re.sub(r'```[^\n]*\n(.*?)```', _replace_block, text, flags=_re.DOTALL)
    # Remove replacement characters
    result = result.replace('\ufffd', '')
    return result


def _async_card_updater(card_id: str):
    """Background thread that processes card updates.

    Uses a 'latest value' pattern: if multiple updates queue while one is
    in-flight, only the most recent text is sent next. This prevents queue
    buildup when Feishu API latency (~600ms) exceeds the send interval.
    """
    _lock = threading.Lock()
    _pending_text = [None]  # latest text waiting to be sent (None = nothing)
    _final = [None]         # final text to send + close (None = not yet)
    _seq = [1]
    _stop = threading.Event()
    _has_work = threading.Event()

    def _worker():
        while not _stop.is_set():
            _has_work.wait(timeout=0.5)
            _has_work.clear()

            # Grab whatever is pending
            with _lock:
                text = _pending_text[0]
                _pending_text[0] = None
                final_text = _final[0]

            if final_text is not None:
                # Final: update content + close
                try:
                    _seq[0] += 1
                    close_streaming_card(card_id, final_text, _seq[0])
                except Exception:
                    logger.exception("Card updater: close failed")
                return
            elif text is not None:
                try:
                    _seq[0] += 1
                    update_streaming_card(card_id, text, _seq[0])
                    logger.debug(f"Card update seq={_seq[0]} len={len(text)}")
                except Exception:
                    logger.exception("Card updater: update failed")

    worker_thread = threading.Thread(target=_worker, daemon=True)
    worker_thread.start()

    def enqueue_update(text: str):
        with _lock:
            _pending_text[0] = text
        _has_work.set()

    def enqueue_final(text: str):
        with _lock:
            _final[0] = text
        _has_work.set()

    return enqueue_update, enqueue_final, worker_thread


def _stream_llm_to_card(
    session_id: int, user_text: str, card_id: str, chat_id: str = ""
) -> str:
    """Call the streaming endpoint and update the card as chunks arrive.

    Card updates run in a background thread. When the Feishu API is slow,
    intermediate updates are dropped (only the latest snapshot is sent).
    This ensures the card always catches up quickly.
    """
    full_text = ""
    stream_error: str | None = None
    stream_meta: dict = {}
    last_enqueue_time = 0.0
    ENQUEUE_INTERVAL = 0.3  # how often we push a snapshot to the updater

    enqueue_update, enqueue_final, worker_thread = _async_card_updater(card_id)
    logger.info(f"Starting stream: session={session_id}, card={card_id}")

    try:
        with httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
            with client.stream(
                "POST",
                f"{API_BASE}/api/sessions/{session_id}/message/stream",
                json={"content": user_text},
            ) as response:
                for line in response.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        if "error" in data:
                            stream_error = data["error"]
                            logger.error(f"Stream error: {stream_error}")
                            break
                        meta = data.get("meta")
                        if isinstance(meta, dict):
                            stream_meta = meta
                            continue
                        delta = data.get("delta", "")
                        if delta:
                            full_text += delta
                            now = time.time()
                            if now - last_enqueue_time >= ENQUEUE_INTERVAL:
                                enqueue_update(_strip_code_blocks(full_text))
                                last_enqueue_time = now
                    except (json.JSONDecodeError, KeyError):
                        continue
    except Exception as exc:
        stream_error = stream_error or str(exc)
        logger.exception("_stream_llm_to_card failed")

    logger.info(f"Stream done: {len(full_text)} chars, closing card")

    # Avatars for characters that actually appear in the reply (toggle-gated;
    # must never block or corrupt the reply itself)
    final_text = _strip_code_blocks(full_text)
    if not final_text and stream_error:
        final_text = f"⚠️ {stream_error}"

    if full_text and not stream_error and stream_meta:
        dice_banner = feishu_card_builder.format_dice_banner(
            stream_meta.get("dice_result")
        )
        if dice_banner:
            final_text = f"{dice_banner}\n\n---\n{final_text}"

    try:
        from app.services.avatar import is_enabled

        if full_text and chat_id and is_enabled(chat_id):
            row = render_avatar_markdown(session_id, full_text)
            if row:
                final_text = f"{final_text}\n\n---\n{row}"
    except Exception:
        logger.warning("avatar row skipped", exc_info=True)

    # Final close (waits for at most one in-flight update then closes)
    enqueue_final(final_text)
    worker_thread.join(timeout=10)

    if full_text and not stream_error and chat_id and stream_meta:
        suggestions = stream_meta.get("action_suggestions")
        if suggestions:
            try:
                actions_card = feishu_card_builder.build_action_suggestions_card(
                    suggestions,
                    scene_mode=stream_meta.get("scene_mode"),
                    writer_role=stream_meta.get("writer_role"),
                    escalated_to_nsfw=bool(stream_meta.get("escalated_to_nsfw")),
                )
                if actions_card is not None:
                    send_card(chat_id, actions_card)
            except Exception:
                logger.warning("action suggestions card skipped", exc_info=True)

    return full_text if not stream_error else ""


# ── Internal API calls (SYNCHRONOUS, to our own FastAPI backend) ─────────────

def api_get(path: str):
    with httpx.Client(timeout=120) as client:
        resp = client.get(f"{API_BASE}{path}")
        resp.raise_for_status()
        return resp.json()


def api_post(path: str, data: dict):
    with httpx.Client(timeout=120) as client:
        resp = client.post(f"{API_BASE}{path}", json=data)
        resp.raise_for_status()
        return resp.json()


def api_delete(path: str):
    with httpx.Client(timeout=30) as client:
        resp = client.delete(f"{API_BASE}{path}")
        resp.raise_for_status()


def api_patch(path: str, data: dict):
    with httpx.Client(timeout=30) as client:
        resp = client.patch(f"{API_BASE}{path}", json=data)
        resp.raise_for_status()
        return resp.json()


# ── Event Handlers (ALL SYNCHRONOUS) ─────────────────────────────────────────

def _on_bot_added(data) -> None:
    try:
        chat_id = data.event.chat_id
        if not chat_id:
            logger.warning("bot_added event missing chat_id")
            return
        logger.info(f"Bot added to chat: {chat_id}")
        _handle_bot_added(chat_id)
    except Exception:
        logger.exception("Error in bot_added handler")


def _on_message(data) -> None:
    try:
        # Deduplicate events
        event_id = getattr(data.header, 'event_id', '') if hasattr(data, 'header') else ''
        if _is_duplicate_event(event_id):
            logger.debug(f"Duplicate event {event_id}, skipping")
            return

        msg = data.event.message
        sender = data.event.sender
        chat_id = msg.chat_id
        msg_type = msg.message_type
        sender_id = sender.sender_id.open_id if sender and sender.sender_id else ""
        sender_type = sender.sender_type if sender else ""

        # Ignore messages sent by bots (including ourselves)
        if sender_type == "app":
            logger.debug(f"Ignoring bot message in {chat_id}")
            return

        if msg_type != "text":
            logger.debug(f"Ignoring non-text message type: {msg_type}")
            return

        content_str = msg.content or "{}"
        try:
            text = json.loads(content_str).get("text", "").strip()
        except (json.JSONDecodeError, AttributeError):
            text = content_str.strip()

        if not text:
            return

        # Remove @bot mentions (Feishu uses @_user_N placeholders)
        mentions = getattr(msg, 'mentions', None) or []
        for mention in mentions:
            key = getattr(mention, 'key', '')
            if key:
                text = text.replace(key, '').strip()

        if not text:
            return

        # Ignore messages older than 30 seconds (stale events from reconnection)
        msg_create_time = getattr(msg, 'create_time', '') or ''
        if msg_create_time:
            try:
                msg_ts = int(msg_create_time) / 1000  # ms -> s
                age = time.time() - msg_ts
                if age > 30:
                    logger.debug(f"Ignoring stale message (age={age:.0f}s) in {chat_id}")
                    return
            except (ValueError, TypeError):
                pass

        # Deduplicate by message_id too
        msg_id = getattr(msg, 'message_id', '') or ''
        if msg_id and _is_duplicate_event(f"msg:{msg_id}"):
            logger.debug(f"Duplicate message_id {msg_id}, skipping")
            return

        logger.info(f"Message from {sender_id} in {chat_id}: {text[:50]}")

        # Run in a thread so we don't block the WS event loop (LLM calls take 10-30s)
        t = threading.Thread(
            target=_handle_message,
            args=(chat_id, sender_id, text),
            daemon=True,
        )
        t.start()
    except Exception:
        logger.exception("Error in message handler")


def _on_p2p_entered(data):
    """User opened the bot's 1-on-1 chat window. Do nothing — avoid spamming cards."""
    try:
        chat_id = data.event.chat_id
        logger.debug(f"User entered P2P chat: {chat_id} (ignored)")
    except Exception:
        pass


def _on_card_action(data):
    try:
        action = data.event.action
        option = getattr(action, "option", None)
        action_value = getattr(action, "value", None)
        if isinstance(action_value, str):
            try:
                action_value = json.loads(action_value)
            except json.JSONDecodeError:
                action_value = {}
        open_chat_id = ""
        if hasattr(data.event, "context") and data.event.context:
            open_chat_id = getattr(data.event.context, "open_chat_id", "")
        sender_id = ""
        if hasattr(data.event, "operator") and data.event.operator:
            sender_id = getattr(data.event.operator, "open_id", "") or ""

        logger.info(
            f"Card action: option={option}, value={action_value}, chat={open_chat_id}"
        )

        if open_chat_id and (option or isinstance(action_value, dict)):
            _handle_card_action(
                open_chat_id,
                option,
                action_value=action_value if isinstance(action_value, dict) else None,
                sender_id=sender_id,
                async_dispatch=True,
            )
        return None
    except Exception:
        logger.exception("Error in card_action handler")
        return None


# ── Business logic (ALL SYNCHRONOUS) ─────────────────────────────────────────

def _handle_bot_added(chat_id: str) -> None:
    try:
        characters = api_get("/api/characters")
        if not characters:
            send_text(chat_id, "还没有角色卡。请先在 Web UI 中创建或导入角色！")
            return
        char_list = [{"id": c["id"], "name": c["name"]} for c in characters]
        card = build_character_selection_card(char_list)
        send_card(chat_id, card)
        logger.info(f"Sent character selection card to {chat_id}")
    except Exception:
        logger.exception("handle_bot_added failed")


def _handle_message(chat_id: str, sender_id: str, text: str) -> None:
    # Commands
    if text.startswith("/"):
        _handle_command(text, chat_id, sender_id)
        return

    try:
        # Find active session for this chat
        sessions = api_get("/api/sessions?lite=true")
        session = None
        for s in sessions:
            if s.get("feishu_chat_id") == chat_id and s.get("status") == "active":
                session = s
                break

        if not session:
            send_text(chat_id, "当前没有活跃会话。请使用 /switch 选择角色，或将机器人拉进新群。")
            return

        # Look up character name
        char_name = "角色"
        try:
            characters = api_get("/api/characters")
            for c in characters:
                if c["id"] == session.get("character_id"):
                    char_name = c["name"]
                    break
        except Exception:
            pass

        # Try streaming card approach
        card_info = create_streaming_card(chat_id, char_name)
        if card_info:
            card_id, message_id = card_info
            reply_text = _stream_llm_to_card(session["id"], text, card_id, chat_id)
            if reply_text:
                logger.info(f"Streamed reply from {char_name} in {chat_id} ({len(reply_text)} chars)")
                _check_memory_size_hint(chat_id, session["id"])
            else:
                logger.warning(f"Empty streaming reply in {chat_id}")
        else:
            # Fallback: use stream endpoint but collect full text, then send as card
            logger.info(f"Streaming card failed, falling back to text-collect mode")
            full_reply = ""
            fallback_error: str | None = None
            fallback_meta: dict = {}
            try:
                with httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
                    with client.stream(
                        "POST",
                        f"{API_BASE}/api/sessions/{session['id']}/message/stream",
                        json={"content": text},
                    ) as response:
                        for line in response.iter_lines():
                            if not line.startswith("data: "):
                                continue
                            data_str = line[6:]
                            if data_str.strip() == "[DONE]":
                                break
                            try:
                                data = json.loads(data_str)
                                if "error" in data:
                                    fallback_error = data["error"]
                                    logger.error(f"Fallback stream error: {fallback_error}")
                                    break
                                meta = data.get("meta")
                                if isinstance(meta, dict):
                                    fallback_meta = meta
                                    continue
                                delta = data.get("delta", "")
                                if delta:
                                    full_reply += delta
                            except (json.JSONDecodeError, KeyError):
                                continue
            except Exception as exc:
                fallback_error = fallback_error or str(exc)
                logger.exception("Fallback stream failed")
                send_text(chat_id, f"生成回复出错: {exc}")
                return

            if full_reply:
                display_text = _strip_code_blocks(full_reply)
                card = build_reply_card(
                    char_name,
                    display_text,
                    action_suggestions=fallback_meta.get("action_suggestions"),
                    dice_result=fallback_meta.get("dice_result"),
                    scene_mode=fallback_meta.get("scene_mode"),
                    writer_role=fallback_meta.get("writer_role"),
                    escalated_to_nsfw=bool(fallback_meta.get("escalated_to_nsfw")),
                )
                send_card(chat_id, card)
                if not fallback_error:
                    logger.info(f"Fallback reply from {char_name} in {chat_id} ({len(full_reply)} chars)")
                    _check_memory_size_hint(chat_id, session["id"])
            elif fallback_error:
                send_text(chat_id, f"⚠️ {fallback_error}")
            else:
                logger.warning(f"Empty fallback reply in {chat_id}")

    except Exception as exc:
        logger.exception("handle_message failed")
        send_text(chat_id, f"处理消息出错: {exc}")


# Memory size threshold for compact hint (chars)
_MEMORY_COMPACT_HINT_THRESHOLD = 10000
_memory_hint_sent: set[int] = set()  # Track which sessions got the hint this run


def _check_memory_size_hint(chat_id: str, session_id: int) -> None:
    """Send a one-time hint if memory.md is getting large."""
    if session_id in _memory_hint_sent:
        return
    try:
        from pathlib import Path
        memory_path = Path(f"data/memory/{session_id}/memory.md")
        if not memory_path.exists():
            return
        size = memory_path.stat().st_size
        if size > _MEMORY_COMPACT_HINT_THRESHOLD:
            _memory_hint_sent.add(session_id)
            send_text(chat_id, f"💡 记忆已较长（{size}字），可能占用较多context。建议使用 /memory compact 精练。")
    except Exception:
        pass


def _handle_command(text: str, chat_id: str, sender_id: str) -> None:
    cmd = text.split()[0].lower()

    if cmd == "/help":
        help_text = (
            "📖 可用命令：\n\n"
            "💬 会话管理\n"
            "/list — 列出本群所有会话（含已归档）\n"
            "/listall — 列出所有群组的会话（可跨群���复）\n"
            "/switch — 选择/切换角色（归档当前会话）\n"
            "/resume — 恢复已归档的会话\n"
            "/reset — 重置当前会话（重新开始对话）\n"
            "/info — 查看当前会话信息\n"
            "/bg — 查看当前角色的故事背景\n\n"
            "✏️ 对话操作\n"
            "/retry — 重新生成上一条AI回复\n"
            "/undo — 撤销上一轮对话\n\n"
            "🧠 记忆管理\n"
            "/memory — 查看当前记忆\n"
            "/memory edit <内容> — 替换全部记忆\n"
            "/memory delete <关键词> — 删除含关键词的记忆\n"
            "/memory extract — 从最近对话提取记忆\n"
            "/memory rebuild — 从整个对话重建记忆（耗时较长）\n"
            "/memory rebuild preview — 查看重建进度\n"
            "/memory apply — 应用重建/压缩结果到记忆\n"
            "/memory compact — 压缩记忆（备份后精练）\n"
            "/memory compact preview — 查看压缩预览\n"
            "/memory clear — 清空记忆\n"
            "/remember <内容> — 手动添加一条记忆\n"
            "/summary — 查看前情提要\n"
            "/summary update — 强制更新摘要\n"
            "/summary clear — 清空摘要\n\n"
            "💰 资产追踪\n"
            "/assets — 查看当前资产记录\n\n"
            "📊 统计\n"
            "/stats — 查看Token用量统计\n\n"
            "🔍 RAG角色检索\n"
            "/chars list — 查看角色档案列表\n"
            "/chars update [条数] — 从最近对话增量更新角色（默认30条）\n"
            "/chars catchup [批大小] — 追平积压的提取缺口\n"
            "/chars index — 建立历史对话索引\n"
            "/chars search <名字> — 搜索角色相关历史\n"
            "/chars rebuild <名字> — 从历史重建角色档案\n"
            "/chars rebuildall — 重建所有角色档案\n\n"
            "🎬 V3 导演与世界状态\n"
            "/hud — 查看当前世界状态 HUD 卡片\n"
            "/mode [auto|plot|daily|conflict|intimate] — 查看或切换场景模式\n"
            "/director [指令|clear] — 注入或清除导演指令\n"
            "/save [存档名] — 查看或保存世界状态存档点\n"
            "/load <存档名> — 读取指定存档点\n"
            "/branch [新分支名|switch <分支名>] — 查看、创建或切换剧情分支\n"
            "/research <人物名> — 联网检索并补充人物背景设定\n"
            "/roles [director|plot|nsfw|archivist <后端ID|clear>] — 查看或配置 V3 模型分工\n\n"
            "🎨 头像渲染\n"
            "/avatar — 查看头像渲染状态\n"
            "/avatar on — 开启（卡片显示角色头像）\n"
            "/avatar off — 关闭\n"
            "/avatar preview <名字> — 预览某角色的头像\n\n"
            "/help — 显示此帮助信息"
        )
        send_text(chat_id, help_text)
        return

    if cmd == "/list":
        try:
            sessions = api_get("/api/sessions?lite=true")
            # Filter to this chat only
            chat_sessions = [s for s in sessions if s.get("feishu_chat_id") == chat_id]
            if not chat_sessions:
                send_text(chat_id, "本群还没有任何会话。")
                return

            # Look up character names
            try:
                characters = api_get("/api/characters")
                char_map = {c["id"]: c["name"] for c in characters}
            except Exception:
                char_map = {}

            # Find the most recent active session (highest id)
            active_sessions = [s for s in chat_sessions if s.get("status") == "active"]
            current_id = max((s["id"] for s in active_sessions), default=None) if active_sessions else None

            lines = ["📋 本群会话列表：\n"]
            for s in chat_sessions:
                sid = s["id"]
                char_name = char_map.get(s.get("character_id"), f"角色#{s.get('character_id')}")
                is_current = sid == current_id
                status_icon = "🟢" if is_current else "⚪"
                msg_count = s.get("msg_count", 0)
                current_tag = " ← 当前" if is_current else ""

                # Last message summary
                summary = s.get("last_summary", "")
                summary_line = ""
                if summary:
                    display = summary[:30] + ("…" if len(summary) > 30 else "")
                    summary_line = f"\n   💬 {display}"

                lines.append(f"{status_icon} #{sid} {char_name} ({msg_count}条消息){current_tag}{summary_line}")

            lines.append("\n使用 /resume <编号> 恢复会话，如 /resume 3")
            send_text(chat_id, "\n".join(lines))
        except Exception as exc:
            logger.exception("list command failed")
            send_text(chat_id, f"获取会话列表失败: {exc}")
        return

    if cmd == "/listall":
        try:
            sessions = api_get("/api/sessions?lite=true")
            if not sessions:
                send_text(chat_id, "系统中还没有任何会话。")
                return

            # Look up character names
            try:
                characters = api_get("/api/characters")
                char_map = {c["id"]: c["name"] for c in characters}
            except Exception:
                char_map = {}

            # Group by chat_id
            from collections import defaultdict
            by_chat = defaultdict(list)
            for s in sessions:
                by_chat[s.get("feishu_chat_id", "unknown")].append(s)

            lines = ["📋 所有群组会话列表：\n"]
            for cid, sess_list in by_chat.items():
                chat_label = cid if cid != chat_id else f"{cid} ← 本群"
                lines.append(f"\n🏠 {chat_label}")
                for s in sess_list:
                    sid = s["id"]
                    char_name = char_map.get(s.get("character_id"), f"角色#{s.get('character_id')}")
                    status = "🟢" if s.get("status") == "active" else "⚪"
                    msg_count = s.get("msg_count", 0)
                    lines.append(f"  {status} #{sid} {char_name} ({msg_count}条消息)")

            lines.append("\n使用 /resume <编号> 恢复任意会话到本群")
            send_text(chat_id, "\n".join(lines))
        except Exception as exc:
            logger.exception("listall command failed")
            send_text(chat_id, f"获取全部会话失败: {exc}")
        return

    if cmd == "/reset":
        sessions = api_get("/api/sessions?lite=true")
        for s in sessions:
            if s.get("feishu_chat_id") == chat_id and s.get("status") == "active":
                # Delete the old session
                try:
                    api_delete(f"/api/sessions/{s['id']}")
                except Exception:
                    pass
                # Look up character to recreate
                char_id = s.get("character_id")
                char_name = "角色"
                try:
                    characters = api_get("/api/characters")
                    for c in characters:
                        if c["id"] == char_id:
                            char_name = c["name"]
                            break
                except Exception:
                    pass
                # Create a fresh session
                try:
                    result = api_post("/api/sessions", {
                        "character_id": char_id,
                        "feishu_chat_id": chat_id,
                        "worldbook_ids": [],
                    })
                    messages = result.get("messages", [])
                    if messages:
                        card = build_reply_card(char_name, messages[0]["content"])
                        send_card(chat_id, card)
                    else:
                        send_text(chat_id, f"会话已重置！与 {char_name} 的对话重新开始。")
                except Exception:
                    send_text(chat_id, "重置成功，但创建新会话失败。请用 /switch 选择角色。")
                return
        send_text(chat_id, "没有活跃会话。")

    elif cmd == "/switch":
        # Archive the current active session first
        try:
            sessions = api_get("/api/sessions?lite=true")
            for s in sessions:
                if s.get("feishu_chat_id") == chat_id and s.get("status") == "active":
                    try:
                        api_patch(f"/api/sessions/{s['id']}/status", {"status": "archived"})
                        logger.info(f"Archived session {s['id']} before switch")
                    except Exception:
                        logger.exception(f"Failed to archive session {s['id']}")
        except Exception:
            pass

        characters = api_get("/api/characters")
        if characters:
            char_list = [{"id": c["id"], "name": c["name"]} for c in characters]
            card = build_character_selection_card(char_list)
            send_card(chat_id, card)
        else:
            send_text(chat_id, "没有可用角色。")

    elif cmd == "/info":
        sessions = api_get("/api/sessions?lite=true")
        for s in sessions:
            if s.get("feishu_chat_id") == chat_id and s.get("status") == "active":
                msg_count = s.get("msg_count", 0)
                user = s.get("user_name", "用户")
                send_text(
                    chat_id,
                    f"角色ID: {s.get('character_id')}\n主角: {user}\n消息数: {msg_count}",
                )
                return
        send_text(chat_id, "没有活跃会话。")

    elif cmd == "/bg":
        # Show scenario/background for current character
        sessions = api_get("/api/sessions?lite=true")
        active = None
        for s in sessions:
            if s.get("feishu_chat_id") == chat_id and s.get("status") == "active":
                active = s
                break
        if not active:
            send_text(chat_id, "没有活跃会话。")
            return
        try:
            characters = api_get("/api/characters")
            char = None
            for c in characters:
                if c["id"] == active.get("character_id"):
                    char = c
                    break
            if not char:
                send_text(chat_id, "角色未找到。")
                return
            parts_out = []
            char_name = char.get("name", "未知")
            user_name = active.get("user_name", "用户")
            if char.get("scenario"):
                scenario = char["scenario"].replace("{{char}}", char_name).replace("{{user}}", user_name)
                parts_out.append(f"📖 故事背景\n{scenario}")
            if char.get("description"):
                desc = char["description"].replace("{{char}}", char_name).replace("{{user}}", user_name)
                parts_out.append(f"👤 角色设定\n{desc}")
            if not parts_out:
                send_text(chat_id, f"{char_name} 没有设定故事背景。")
            else:
                send_text(chat_id, "\n\n".join(parts_out))
        except Exception as exc:
            logger.exception("bg command failed")
            send_text(chat_id, f"获取背景失败: {exc}")
        return

    elif cmd == "/resume":
        try:
            parts = text.split()
            sessions = api_get("/api/sessions?lite=true")
            chat_sessions = [s for s in sessions if s.get("feishu_chat_id") == chat_id]

            if len(parts) < 2:
                # Show list of sessions to pick from
                if not chat_sessions:
                    send_text(chat_id, "本群没有任何会话。")
                    return
                try:
                    characters = api_get("/api/characters")
                    char_map = {c["id"]: c["name"] for c in characters}
                except Exception:
                    char_map = {}

                lines = ["📋 选择要恢复的会话：\n"]
                for s in chat_sessions:
                    sid = s["id"]
                    char_name = char_map.get(s.get("character_id"), f"角色#{s.get('character_id')}")
                    status = s.get("status", "unknown")
                    status_icon = "🟢" if status == "active" else "⚪"
                    msg_count = s.get("msg_count", 0)
                    lines.append(f"{status_icon} #{sid} {char_name} ({msg_count}条消息) [{status}]")
                lines.append("\n输入 /resume <编号> 恢复，如 /resume 3")
                send_text(chat_id, "\n".join(lines))
                return

            # /resume <number> — activate that session
            try:
                target_id = int(parts[1])
            except ValueError:
                send_text(chat_id, "用法: /resume <会话编号>，如 /resume 3")
                return

            # Check target exists — allow cross-chat resume
            target_session = None
            for s in sessions:
                if s["id"] == target_id:
                    target_session = s
                    break

            if not target_session:
                send_text(chat_id, f"未找到会话 #{target_id}。使用 /list 或 /listall 查看可用会话。")
                return

            if target_session.get("status") == "active":
                send_text(chat_id, f"会话 #{target_id} 已经是活跃状态。")
                return

            # Archive current active session
            for s in chat_sessions:
                if s.get("status") == "active":
                    try:
                        api_patch(f"/api/sessions/{s['id']}/status", {"status": "archived"})
                        logger.info(f"Archived session {s['id']} for resume")
                    except Exception:
                        logger.exception(f"Failed to archive session {s['id']}")

            # Activate target session (update chat_id for cross-chat resume)
            api_patch(f"/api/sessions/{target_id}/status", {"status": "active", "feishu_chat_id": chat_id})

            # Look up character name
            char_name = f"会话#{target_id}"
            try:
                characters = api_get("/api/characters")
                for c in characters:
                    if c["id"] == target_session.get("character_id"):
                        char_name = c["name"]
                        break
            except Exception:
                pass

            send_text(chat_id, f"✅ 已恢复会话 #{target_id}（{char_name}）。继续发消息即可。")

        except Exception as exc:
            logger.exception("resume command failed")
            send_text(chat_id, f"恢复会话失败: {exc}")
        return

    elif cmd == "/chars":
        # RAG-based character profile management
        try:
            parts = text.split(maxsplit=2)
            sub = parts[1] if len(parts) > 1 else "list"

            # Find active session
            sessions = api_get("/api/sessions?lite=true")
            session = None
            for s in sessions:
                if s.get("feishu_chat_id") == chat_id and s.get("status") == "active":
                    session = s
                    break
            if not session:
                send_text(chat_id, "没有活跃会话。请先用 /switch 选择角色。")
                return

            import asyncio
            from app.services.rag import (
                MEMORY_BASE,
                build_index,
                load_index,
                rebuild_character_from_history,
                search_character,
            )
            from app.services.memory import list_character_names, load_character_profile, save_character_profile
            from app.services.md_store import MarkdownMemoryStore
            from app.services.stage_receipts import chat_source_identity
            from app.config import settings as app_settings

            sid = session["id"]
            emb_url = app_settings.rag_embedding_base_url  # empty = local model
            emb_key = app_settings.rag_embedding_api_key
            emb_model = app_settings.rag_embedding_model

            if sub == "list":
                names = asyncio.run(list_character_names(sid))
                if names:
                    send_text(chat_id, f"📋 角色档案列表:\n" + "\n".join(f"  • {n}" for n in names))
                else:
                    send_text(chat_id, "暂无角色档案。")

            elif sub == "summary":
                import re as _re
                names = asyncio.run(list_character_names(sid))
                if not names:
                    send_text(chat_id, "暂无角色档案。")
                    return
                lines = [f"📊 角色亲密度汇总 ({len(names)}人):\n"]
                entries = []
                for n in names:
                    profile = asyncio.run(load_character_profile(sid, n)) or ""
                    # Extract intimacy value
                    m = _re.search(r'亲密[值度][：:]\s*(\d+)', profile)
                    intimacy = int(m.group(1)) if m else None
                    # Extract identity
                    id_m = _re.search(r'身份[：:](.+?)(?:\n|$)', profile)
                    identity = id_m.group(1).strip()[:30] if id_m else ""
                    entries.append((n, intimacy, identity))
                # Sort by intimacy descending, None last
                entries.sort(key=lambda x: (x[1] is not None, x[1] or 0), reverse=True)
                for n, intim, ident in entries:
                    bar = ""
                    if intim is not None:
                        filled = intim // 10
                        bar = "█" * filled + "░" * (10 - filled)
                        lines.append(f"  {bar} {intim:>3} | {n} — {ident}")
                    else:
                        lines.append(f"  {'░' * 10}   ? | {n} — {ident}")
                send_text(chat_id, "\n".join(lines))

            elif sub == "show":
                char_name = parts[2].strip() if len(parts) > 2 else None
                if not char_name:
                    send_text(chat_id, "用法: /chars show <角色名>")
                    return
                profile = asyncio.run(load_character_profile(sid, char_name))
                if profile:
                    # Truncate for chat display
                    if len(profile) > 2000:
                        profile = profile[:2000] + "\n\n...（档案过长，已截断）"
                    send_text(chat_id, f"📋 {char_name} 的角色档案:\n\n{profile}")
                else:
                    send_text(chat_id, f"未找到{char_name}的档案。")

            elif sub == "index":
                send_text(chat_id, "🔨 正在建立RAG索引...")

                async def build_and_load_index():
                    store = MarkdownMemoryStore(MEMORY_BASE)
                    source = chat_source_identity(await store.load_chat(sid))
                    await build_index(
                        sid,
                        store=store,
                        source=source,
                        embedding_base_url=emb_url,
                        embedding_api_key=emb_key,
                        embedding_model=emb_model,
                    )
                    return await load_index(sid, store=store)

                index = asyncio.run(build_and_load_index())
                send_text(chat_id, f"✅ 索引完成: {index['indexed_messages']} 条消息, {len(index['chunks'])} 个chunk")

            elif sub == "update":
                # Incremental: extract characters from the most recent messages
                try:
                    count = int(parts[2].strip()) if len(parts) > 2 else 30
                except ValueError:
                    count = 30
                count = max(2, min(count, 200))

                backends = api_get("/api/backends")
                if not backends:
                    send_text(chat_id, "没有可用的后端配置。")
                    return
                bg_id = app_settings.background_backend_id
                backend = next(
                    (b for b in backends if bg_id and b.get("id") == bg_id),
                    backends[0],
                )

                raw_params = backend.get("params") or {}
                if isinstance(raw_params, str):
                    try:
                        raw_params = json.loads(raw_params)
                    except ValueError:
                        raw_params = {}
                backend_config = {
                    "provider": backend["provider"],
                    # /api/backends never exposes api_key
                    "api_key": app_settings.default_llm_api_key or "dummy",
                    "model": backend["model"],
                    "base_url": backend.get("base_url") or "",
                    "params": raw_params,
                }

                send_text(
                    chat_id,
                    f"🔄 正在从最近 {count} 条对话提取角色信息（模型: {backend_config['model']}）...",
                )

                async def _snapshot():
                    out = {}
                    for n in await list_character_names(sid):
                        try:
                            out[n] = await load_character_profile(sid, n) or ""
                        except ValueError:
                            continue
                    return out

                async def _run_update():
                    from app.services.memory import extract_memory_and_characters

                    store = MarkdownMemoryStore(MEMORY_BASE)
                    chat = await store.load_chat(sid)
                    source = chat_source_identity(chat)
                    records = getattr(chat, "records", chat)
                    recent = [
                        {"role": r.role, "content": r.content}
                        for r in list(records)[-count:]
                    ]
                    if not recent:
                        return {}, {}
                    before = await _snapshot()
                    await extract_memory_and_characters(
                        sid,
                        recent,
                        backend_config,
                        store=store,
                        source=source,
                    )
                    return before, await _snapshot()

                before, after = asyncio.run(_run_update())
                if not after:
                    send_text(chat_id, "没有可用的对话记录。")
                    return

                added = [n for n in after if n not in before]
                changed = [
                    n for n in after if n in before and after[n] != before[n]
                ]
                if not added and not changed:
                    send_text(chat_id, "✅ 已完成，没有检测到角色变更。")
                else:
                    lines = [f"✅ 角色档案已更新（共 {len(after)} 人）\n"]
                    if added:
                        lines.append("🆕 新增:")
                        lines += [f"  • {n}" for n in added]
                    if changed:
                        lines.append("✏️ 更新:")
                        lines += [f"  • {n}" for n in changed]
                    send_text(chat_id, "\n".join(lines))

            elif sub == "catchup":
                # Chew through the entire backlog in batches and advance the
                # checkpoint. Use when the pipeline has fallen behind.
                try:
                    batch = int(parts[2].strip()) if len(parts) > 2 else 60
                except ValueError:
                    batch = 60
                batch = max(10, min(batch, 120))

                backends = api_get("/api/backends")
                if not backends:
                    send_text(chat_id, "没有可用的后端配置。")
                    return
                bg_id = app_settings.background_backend_id
                backend = next(
                    (b for b in backends if bg_id and b.get("id") == bg_id),
                    backends[0],
                )
                raw_params = backend.get("params") or {}
                if isinstance(raw_params, str):
                    try:
                        raw_params = json.loads(raw_params)
                    except ValueError:
                        raw_params = {}
                backend_config = {
                    "provider": backend["provider"],
                    "api_key": app_settings.default_llm_api_key or "dummy",
                    "model": backend["model"],
                    "base_url": backend.get("base_url") or "",
                    "params": raw_params,
                }

                async def _catchup():
                    from dataclasses import replace as _replace

                    from app.services.memory import (
                        extract_memory_and_characters,
                    )

                    store = MarkdownMemoryStore(MEMORY_BASE)
                    async with store.transaction(sid) as tx:
                        records = await tx.load_chat()
                        state = await tx.load_state()
                    total = records[-1].number if records else 0
                    start = state.last_character_message
                    if total - start <= 0:
                        return start, total, 0, [], []

                    source = chat_source_identity(records)
                    before = set(await list_character_names(sid))

                    pending = [r for r in records if r.number > start]
                    batches = [
                        pending[i:i + batch]
                        for i in range(0, len(pending), batch)
                    ]
                    done = 0
                    for chunk in batches:
                        msgs = [
                            {"role": r.role, "content": r.content}
                            for r in chunk
                        ]
                        try:
                            await extract_memory_and_characters(
                                sid,
                                msgs,
                                backend_config,
                                store=store,
                                source=source,
                            )
                        except Exception:
                            logger.exception("catchup batch failed")
                            break
                        done += 1

                    # Advance the checkpoint to what we actually consumed
                    consumed = (
                        batches[done - 1][-1].number if done else start
                    )
                    async with store.transaction(sid) as tx:
                        st = await tx.load_state()
                        await tx.save_state(
                            _replace(
                                st,
                                last_memory_message=consumed,
                                last_character_message=consumed,
                                last_error="",
                            )
                        )

                    after = set(await list_character_names(sid))
                    return (
                        start,
                        total,
                        done,
                        sorted(after - before),
                        batches,
                    )

                async def _preview():
                    store = MarkdownMemoryStore(MEMORY_BASE)
                    async with store.transaction(sid) as tx:
                        records = await tx.load_chat()
                        state = await tx.load_state()
                    total = records[-1].number if records else 0
                    return state.last_character_message, total

                cp, total = asyncio.run(_preview())
                gap = total - cp
                if gap <= 0:
                    send_text(chat_id, f"✅ 已是最新（checkpoint {cp}/{total}）。")
                    return

                rounds = (gap + batch - 1) // batch
                send_text(
                    chat_id,
                    f"🔄 开始追平：checkpoint {cp} → {total}\n"
                    f"缺口 {gap} 条，分 {rounds} 批（每批 {batch} 条）\n"
                    f"模型 {backend_config['model']}，预计较慢请耐心等待...",
                )

                start, total, done, added, batches = asyncio.run(_catchup())
                lines = [
                    f"✅ 追平完成：{done}/{len(batches)} 批",
                    f"checkpoint: {start} → "
                    f"{batches[done - 1][-1].number if done else start}",
                ]
                if added:
                    lines.append(f"\n🆕 新增角色 ({len(added)}):")
                    lines += [f"  • {n}" for n in added[:30]]
                else:
                    lines.append("\n无新增角色")
                if done < len(batches):
                    lines.append("\n⚠️ 部分批次失败，可再次运行 /chars catchup 继续")
                send_text(chat_id, "\n".join(lines))

            elif sub == "rebuild":
                char_name = parts[2].strip() if len(parts) > 2 else None
                if not char_name:
                    send_text(chat_id, "用法: /chars rebuild <角色名>")
                    return
                send_text(chat_id, f"🔍 正在从历史中检索{char_name}的信息...")
                profile = asyncio.run(
                    rebuild_character_from_history(
                        sid, char_name,
                        embedding_base_url=emb_url,
                        embedding_api_key=emb_key,
                        embedding_model=emb_model,
                    )
                )
                asyncio.run(
                    save_character_profile(sid, char_name, profile)
                )
                # Show truncated preview
                preview = profile[:500] + ("..." if len(profile) > 500 else "")
                send_text(chat_id, f"✅ {char_name}的档案已更新:\n\n{preview}")

            elif sub == "search":
                char_name = parts[2].strip() if len(parts) > 2 else None
                if not char_name:
                    send_text(chat_id, "用法: /chars search <角色名>")
                    return
                results = asyncio.run(
                    search_character(sid, char_name, embedding_base_url=emb_url, embedding_api_key=emb_key, embedding_model=emb_model)
                )
                if not results:
                    send_text(chat_id, f"未找到与{char_name}相关的记录。需要先 /chars index 建立索引。")
                else:
                    lines = [f"🔍 与{char_name}相关的历史片段 (top {min(len(results), 10)}):\n"]
                    for i, r in enumerate(results[:10], 1):
                        snippet = r['text'][:400].replace('\n', ' ')
                        lines.append(f"{i}. [相关度{r['score']:.2f}]\n{snippet}\n")
                    send_text(chat_id, "\n".join(lines))

            elif sub == "find":
                # Pure keyword search: /chars find <keyword> [max_chars_per_chunk]
                rest = parts[2].strip() if len(parts) > 2 else ""
                if not rest:
                    send_text(chat_id, "用法: /chars find <关键词> [每条长度]\n例: /chars find 杨紫 800")
                    return
                # Try to extract trailing number as max_len
                max_len = 400
                rest_parts = rest.rsplit(maxsplit=1)
                if len(rest_parts) == 2:
                    try:
                        max_len = int(rest_parts[1])
                        keyword = rest_parts[0]
                    except ValueError:
                        keyword = rest
                else:
                    keyword = rest
                index = asyncio.run(load_index(sid))
                if not index.get("chunks"):
                    send_text(chat_id, "索引为空，请先 /chars index")
                    return
                hits = []
                for i, chunk in enumerate(index["chunks"]):
                    text = chunk if isinstance(chunk, str) else chunk.get("text", "")
                    if keyword in text:
                        hits.append((i, text))
                if not hits:
                    send_text(chat_id, f"未找到包含'{keyword}'的记录。")
                    return
                # Most recent first
                hits.sort(key=lambda x: x[0], reverse=True)
                total = len(hits)
                lines = [f"🔎 包含'{keyword}'的片段 (共{total}条，显示最近10条):\n"]
                for idx, (i, text) in enumerate(hits[:10], 1):
                    snippet = text[:max_len].replace('\n', '\n')
                    lines.append(f"--- [{idx}] chunk#{i} ---\n{snippet}\n")
                send_text(chat_id, "\n".join(lines))

            elif sub == "rebuildall":
                names = asyncio.run(list_character_names(sid))
                if not names:
                    send_text(chat_id, "暂无角色档案可重建。")
                    return
                send_text(chat_id, f"🔨 开始重建所有角色档案 ({len(names)}个)...")
                for name in names:
                    try:
                        profile = asyncio.run(
                            rebuild_character_from_history(
                                sid, name,
                                embedding_base_url=emb_url,
                                embedding_api_key=emb_key,
                                embedding_model=emb_model,
                            )
                        )
                        asyncio.run(
                            save_character_profile(sid, name, profile)
                        )
                        send_text(chat_id, f"  ✅ {name}")
                    except Exception as e:
                        send_text(chat_id, f"  ❌ {name}: {e}")
                send_text(chat_id, "🎉 全部角色档案重建完成!")

            else:
                send_text(chat_id, "用法:\n/chars list - 查看角色列表\n/chars update [条数] - 从最近对话增量更新角色\n/chars catchup [批大小] - 追平积压的提取缺口\n/chars index - 建立RAG索引\n/chars search <名字> - 搜索角色相关历史\n/chars rebuild <名字> - 重建单个角色档案\n/chars rebuildall - 重建所有角色档案")

        except Exception as exc:
            logger.exception("chars command failed")
            send_text(chat_id, f"角色命令失败: {exc}")
        return

    elif cmd == "/avatar":
        try:
            from app.services import avatar as _av

            parts = text.split(maxsplit=2)
            sub = parts[1].lower() if len(parts) > 1 else ""

            if sub in ("on", "off"):
                _av.set_enabled(chat_id, sub == "on")
                state = "已开启 ✅" if sub == "on" else "已关闭 ❌"
                send_text(chat_id, f"🎨 头像渲染{state}")

            elif sub == "preview":
                if len(parts) < 3:
                    send_text(chat_id, "用法: /avatar preview <角色名>")
                    return
                name = parts[2].strip()
                key = get_character_avatar_key(name)
                if not key:
                    send_text(chat_id, f"❌ 头像生成/上传失败: {name}")
                    return
                token = get_tenant_access_token()
                with httpx.Client(timeout=15) as client:
                    client.post(
                        f"{_FEISHU_BASE}/im/v1/messages?receive_id_type=chat_id",
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "receive_id": chat_id,
                            "msg_type": "image",
                            "content": json.dumps({"image_key": key}),
                        },
                    )

            elif sub == "source":
                if len(parts) < 3:
                    send_text(chat_id, "用法: /avatar source <web|text>")
                    return
                which = parts[2].strip().lower()
                if which == "text":
                    _av.set_avatar_source(_av.text_avatar)
                elif which == "web":
                    _av.set_avatar_source(_av.web_search_avatar)
                else:
                    send_text(chat_id, "只支持 web 或 text")
                    return
                send_text(chat_id, f"🎨 图源已切换为 {_av.source_name()}")

            elif sub == "cache":
                import os as _os

                if len(parts) < 3:
                    send_text(chat_id, "用法: /avatar cache <on|off>")
                    return
                want = parts[2].strip().lower()
                if want not in ("on", "off"):
                    send_text(chat_id, "只支持 on 或 off")
                    return
                _os.environ["AVATAR_CACHE"] = "1" if want == "on" else "0"
                send_text(
                    chat_id,
                    "🎨 头像缓存已开启：同一角色固定同一张图"
                    if want == "on"
                    else "🎨 头像缓存已关闭：每次重新搜图，同一角色每次不同",
                )

            elif sub == "refresh":
                from app.services import avatar_web as _aw

                name = parts[2].strip() if len(parts) > 2 else None
                _aw.clear_cache(name)
                send_text(chat_id, f"🎨 已清除网图缓存：{name or '全部'}")

            else:
                enabled = _av.is_enabled(chat_id)
                try:
                    from app.services import avatar_web as _aw

                    caching = _aw.cache_enabled()
                except Exception:
                    caching = True
                try:
                    cached = len(_av._load_cache())
                except Exception:
                    cached = 0
                send_text(
                    chat_id,
                    "🎨 头像渲染状态\n\n"
                    f"开关：{'开启 ✅' if enabled else '关闭 ❌'}\n"
                    f"图源：{_av.source_name()}\n"
                    f"缓存：{'开启（同角色固定同图）' if caching else '关闭（每次换图）'}\n"
                    f"已缓存：{cached} 张\n\n"
                    "/avatar on — 开启\n"
                    "/avatar off — 关闭\n"
                    "/avatar preview <名字> — 预览头像\n"
                    "/avatar source <web|text> — 切换图源（网图/文字）\n"
                    "/avatar cache <on|off> — 缓存开关（关闭后每次换图）\n"
                    "/avatar refresh [名字] — 清除网图缓存并重搜",
                )
        except Exception as exc:
            logger.exception("avatar command failed")
            send_text(chat_id, f"头像命令失败: {exc}")
        return

    elif cmd == "/stats":
        try:
            parts = text.split()
            days = 30
            if len(parts) > 1:
                try:
                    days = int(parts[1])
                except ValueError:
                    pass
            stats = api_get(f"/api/stats/tokens?days={days}")
            lines = [f"📊 Token用量统计（最近{days}天）\n"]
            lines.append(f"总计: {stats['total_tokens']:,} tokens ({stats['request_count']} 次请求)")
            lines.append(f"  Prompt: {stats['prompt_tokens']:,}")
            lines.append(f"  Completion: {stats['completion_tokens']:,}")
            if stats.get("by_character"):
                lines.append("\n按角色:")
                for c in stats["by_character"][:10]:
                    lines.append(f"  {c['character_name']}: {c['total_tokens']:,} ({c['request_count']}次)")
            if stats.get("by_model"):
                lines.append("\n按模型:")
                for m in stats["by_model"][:5]:
                    lines.append(f"  {m['model']}: {m['total_tokens']:,} ({m['request_count']}次)")
            send_text(chat_id, "\n".join(lines))
        except Exception as exc:
            logger.exception("stats command failed")
            send_text(chat_id, f"获取统计失败: {exc}")
        return

    elif cmd == "/hud":
        try:
            sessions = api_get("/api/sessions?lite=true")
            session = None
            for s in sessions:
                if s.get("feishu_chat_id") == chat_id and s.get("status") == "active":
                    session = s
                    break
            if not session:
                send_text(chat_id, "没有活跃会话。请先用 /switch 选择角色。")
                return
            char_name = None
            try:
                characters = api_get("/api/characters")
                for c in characters:
                    if c["id"] == session.get("character_id"):
                        char_name = c["name"]
                        break
            except Exception:
                pass
            hud = api_get(f"/api/sessions/{session['id']}/hud")
            card = feishu_card_builder.build_hud_card(hud, char_name=char_name)
            send_card(chat_id, card)
        except Exception as exc:
            logger.exception("HUD command failed")
            send_text(chat_id, f"❌ 获取世界状态 HUD 失败: {exc}")
        return

    else:
        # Forward to backend API (handles /mode, /director, /save, /load, /branch,
        # /research, /roles, /memory, /remember, /undo, /retry, etc.)
        try:
            sessions = api_get("/api/sessions?lite=true")
            session = None
            for s in sessions:
                if s.get("feishu_chat_id") == chat_id and s.get("status") == "active":
                    session = s
                    break
            if not session:
                send_text(chat_id, "没有活跃会话。请先用 /switch 选择角色。")
                return

            result = api_post(f"/api/sessions/{session['id']}/message", {"content": text})
            messages = result.get("messages", [])
            if messages and messages[-1].get("role") == "assistant":
                reply = messages[-1]["content"]
                send_text(chat_id, reply)
            else:
                send_text(chat_id, "命令已执行。")
        except Exception as exc:
            logger.exception(f"Forward command {cmd} failed")
            err_msg = str(exc)
            # Try to extract meaningful error from HTTP responses
            if hasattr(exc, 'response') and exc.response is not None:
                try:
                    detail = exc.response.json().get('detail', err_msg)
                    send_text(chat_id, f"❌ {detail}")
                except Exception:
                    send_text(chat_id, f"❌ 命令执行失败: {err_msg}")
            else:
                send_text(chat_id, f"❌ 命令执行失败: {err_msg}")


def _handle_suggest_action(
    chat_id: str,
    sender_id: str,
    action_text: str,
    *,
    async_dispatch: bool = False,
) -> threading.Thread | None:
    """Dispatch a clicked action suggestion button as the user's next turn."""
    cleaned = action_text.strip()
    if not chat_id or not cleaned:
        return None
    if async_dispatch:
        t = threading.Thread(
            target=_handle_message,
            args=(chat_id, sender_id, cleaned),
            daemon=True,
        )
        t.start()
        return t
    _handle_message(chat_id, sender_id, cleaned)
    return None


def _handle_card_action(
    chat_id: str,
    option: str | None = None,
    *,
    action_value: dict | None = None,
    sender_id: str = "",
    async_dispatch: bool = False,
) -> None:
    if isinstance(action_value, dict) and action_value.get("action") == "suggest_action":
        suggested_text = str(
            action_value.get("text") or action_value.get("action_text") or ""
        ).strip()
        if suggested_text:
            _handle_suggest_action(
                chat_id,
                sender_id,
                suggested_text,
                async_dispatch=async_dispatch,
            )
        return

    try:
        char_id = int(option)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return

    try:
        # Create session via API
        result = api_post(
            "/api/sessions",
            {
                "character_id": char_id,
                "feishu_chat_id": chat_id,
                "worldbook_ids": [],
            },
        )

        # Look up character name
        char_name = f"角色#{char_id}"
        try:
            characters = api_get("/api/characters")
            for c in characters:
                if c["id"] == char_id:
                    char_name = c["name"]
                    break
        except Exception:
            pass

        # If session has messages (first_message), send as card
        messages = result.get("messages", [])
        if messages:
            card = build_reply_card(char_name, messages[0]["content"])
            send_card(chat_id, card)
        else:
            send_text(chat_id, f"已开始与 {char_name} 的对话！发送消息开始吧。")

        logger.info(f"Session created for {char_name} in {chat_id}")
    except Exception:
        logger.exception("handle_card_action failed")
        send_text(chat_id, "创建会话失败。")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    if not settings.feishu_app_id or not settings.feishu_app_secret:
        logger.error("FEISHU_APP_ID and FEISHU_APP_SECRET must be set in .env")
        sys.exit(1)

    logger.info(f"🔌 Connecting to Feishu as app {settings.feishu_app_id}...")
    logger.info(f"📡 Backend API at {API_BASE}")

    event_handler = (
        EventDispatcherHandler.builder(
            settings.feishu_encrypt_key or "",
            settings.feishu_verification_token or "",
        )
        .register_p2_im_chat_member_bot_added_v1(_on_bot_added)
        .register_p2_im_chat_access_event_bot_p2p_chat_entered_v1(_on_p2p_entered)
        .register_p2_im_message_receive_v1(_on_message)
        .register_p2_card_action_trigger(_on_card_action)
        .build()
    )

    ws_client = WsClient(
        app_id=settings.feishu_app_id,
        app_secret=settings.feishu_app_secret,
        event_handler=event_handler,
        log_level=lark.LogLevel.DEBUG,
        auto_reconnect=True,
    )

    logger.info("🔌 Feishu WebSocket client starting...")
    ws_client.start()


if __name__ == "__main__":
    main()

