"""Feishu webhook / event subscription router."""

from __future__ import annotations

import datetime
import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models.tables import Character, Session
from app.services import feishu_card_builder, feishu_client
from app.services import memory as memory_service
from app.services.chat_service import ChatService, ContextBudgetExceeded
from app.services.llm import chat_completion
from app.services.md_store import ChatRecord
from app.services.output_guard import OutputGuardError
from app.services.session_creation import (
    SessionInitializationError,
    create_session_with_markdown,
)
from app.services.token_tracker import record_usage

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/feishu", tags=["feishu"])

_SESSION_FORWARDED_COMMANDS = frozenset(
    {
        "/hud",
        "/mode",
        "/director",
        "/save",
        "/load",
        "/branch",
        "/research",
        "/roles",
        "/undo",
        "/retry",
        "/memory",
        "/remember",
        "/assets",
        "/summary",
        "/chars",
    }
)


@router.post("/webhook")
async def feishu_webhook(request: Request, db: AsyncSession = Depends(get_db)):
    """Main entry point for Feishu event subscriptions (HTTP mode).

    Handles:
    - URL verification challenge
    - im.chat.member.bot.added_v1 → send character selection card
    - im.message.receive_v1 → route chat messages
    - card.action.trigger → handle interactive card actions
    """
    body = await request.json()

    # ── URL Verification ─────────────────────────────────────────────────
    if body.get("type") == "url_verification":
        return {"challenge": body.get("challenge", "")}

    # ── Event callback v2 ────────────────────────────────────────────────
    header = body.get("header", {})
    event_type = header.get("event_type", "")
    event = body.get("event", {})

    # Deduplicate (Feishu may retry)
    # In production you'd track event IDs; here we just process.

    if event_type == "im.chat.member.bot.added_v1":
        await _handle_bot_added(event, db)
    elif event_type == "im.message.receive_v1":
        await _handle_message(event, db)

    # ── Card action callback (separate schema) ───────────────────────────
    if body.get("action"):
        await _handle_card_action(body, db)

    return {"code": 0, "msg": "ok"}


# ── Bot added to group ───────────────────────────────────────────────────────

async def _handle_bot_added(event: dict[str, Any], db: AsyncSession) -> None:
    chat_id = event.get("chat_id", "")
    if not chat_id:
        return

    # Fetch all characters for the selection card
    result = await db.execute(select(Character).order_by(Character.name))
    characters = result.scalars().all()
    if not characters:
        await feishu_client.send_text_message(
            chat_id,
            "No characters available yet. Create one via the web UI first!",
        )
        return

    char_list = [{"id": c.id, "name": c.name} for c in characters]
    card = feishu_client.build_character_selection_card(char_list)
    await feishu_client.send_interactive_card(chat_id, card)


# ── Incoming message ─────────────────────────────────────────────────────────

async def _process_chat_turn(
    chat_id: str,
    sender: str,
    text: str,
    db: AsyncSession,
) -> None:
    """Execute one chat turn through the unified V3/V2 sessions pipeline."""
    result = await db.execute(
        select(Session).where(
            Session.feishu_chat_id == chat_id, Session.status == "active"
        )
    )
    session = result.scalar_one_or_none()
    if not session:
        await feishu_client.send_text_message(
            chat_id,
            "No active session. Add me to a group or use /switch to select a character.",
        )
        return

    char = await db.get(Character, session.character_id)
    if not char:
        await feishu_client.send_text_message(chat_id, "Character not found.")
        return

    from app.routers import sessions as sessions_router

    try:
        reply_text, usage, meta, _ = await sessions_router.execute_session_turn(
            session=session,
            char=char,
            content=text,
            db=db,
            backend_id=session.backend_id,
            user_id=sender,
            completion_fn=chat_completion,
            usage_recorder=record_usage,
        )
    except ContextBudgetExceeded:
        await feishu_client.send_text_message(
            chat_id, "对话上下文过长，请缩短当前输入后重试。"
        )
        return
    except OutputGuardError:
        await feishu_client.send_text_message(chat_id, "模型拒绝生成，请重试。")
        return
    except Exception:
        logger.warning("LLM call failed in Feishu handler")
        await feishu_client.send_text_message(chat_id, "生成失败，请稍后重试。")
        return

    p_tok = int((usage or {}).get("prompt_tokens", 0) or 0)
    c_tok = int((usage or {}).get("completion_tokens", 0) or 0)
    t_tok = int((usage or {}).get("total_tokens", 0) or 0)
    usage_footer = (
        f"\n\n---\n💡 Token: {t_tok:,} "
        f"(输入 {p_tok:,} / 输出 {c_tok:,})"
    )

    if meta:
        card = feishu_card_builder.build_reply_card(
            char.name,
            reply_text + usage_footer,
            action_suggestions=meta.get("action_suggestions"),
            dice_result=meta.get("dice_result"),
            scene_mode=meta.get("scene_mode"),
            writer_role=meta.get("writer_role"),
            escalated_to_nsfw=bool(meta.get("escalated_to_nsfw")),
        )
    else:
        card = feishu_client.build_character_reply_card(
            char.name, reply_text + usage_footer
        )
    await feishu_client.send_interactive_card(chat_id, card)


async def _handle_message(event: dict[str, Any], db: AsyncSession) -> None:
    message = event.get("message", {})
    chat_id = message.get("chat_id", "")
    sender = event.get("sender", {}).get("sender_id", {}).get("open_id", "")
    if message.get("message_type", "") != "text":
        return

    content_json = message.get("content", "{}")
    try:
        text = json.loads(content_json).get("text", "").strip()
    except json.JSONDecodeError:
        text = content_json.strip()
    if not text:
        return
    if text.startswith("/"):
        await _handle_command(text, chat_id, sender, db)
        return

    await _process_chat_turn(chat_id, sender, text, db)


# ── Slash commands ───────────────────────────────────────────────────────────

async def _handle_command(
    text: str, chat_id: str, sender: str, db: AsyncSession
) -> None:
    cmd = text.split()[0].lower()

    if cmd == "/reset":
        result = await db.execute(
            select(Session).where(
                Session.feishu_chat_id == chat_id, Session.status == "active"
            )
        )
        session = result.scalar_one_or_none()
        if session:
            from app.routers import sessions as sessions_router

            char = await db.get(Character, session.character_id)
            await sessions_router._ensure_session_history(
                session,
                char.name if char else None,
            )
            turn_lock = await memory_service.md_store.turn_lock_for(session.id)
            async with turn_lock:
                records = await memory_service.md_store.load_chat(session.id)
                if records:
                    await memory_service.md_store.truncate_chat(
                        session.id,
                        remove_count=len(records),
                    )
                else:
                    await memory_service.md_store.invalidate_after(session.id, 0)
            await feishu_client.send_text_message(chat_id, "Session reset. Chat history cleared.")
        else:
            await feishu_client.send_text_message(chat_id, "No active session to reset.")

    elif cmd == "/switch":
        # Archive current session and show character picker
        result = await db.execute(
            select(Session).where(
                Session.feishu_chat_id == chat_id, Session.status == "active"
            )
        )
        session = result.scalar_one_or_none()
        if session:
            session.status = "archived"
            await db.commit()

        chars_result = await db.execute(select(Character).order_by(Character.name))
        characters = chars_result.scalars().all()
        if characters:
            char_list = [{"id": c.id, "name": c.name} for c in characters]
            card = feishu_client.build_character_selection_card(char_list)
            await feishu_client.send_interactive_card(chat_id, card)
        else:
            await feishu_client.send_text_message(chat_id, "No characters available.")

    elif cmd == "/info":
        result = await db.execute(
            select(Session).where(
                Session.feishu_chat_id == chat_id, Session.status == "active"
            )
        )
        session = result.scalar_one_or_none()
        if session:
            from app.routers import sessions as sessions_router

            char = await db.get(Character, session.character_id)
            records = await sessions_router._ensure_session_history(
                session,
                char.name if char else None,
            )
            name = char.name if char else "Unknown"
            msg_count = len(records)
            branch = getattr(session, "current_branch", None) or "main"
            scene_mode = getattr(session, "scene_mode", None) or "auto"
            await feishu_client.send_text_message(
                chat_id,
                f"Character: {name}\nMessages: {msg_count}\nStatus: {session.status}\n"
                f"Branch: {branch} | Mode: {scene_mode}",
            )
        else:
            await feishu_client.send_text_message(chat_id, "No active session.")

    elif cmd == "/stats":
        from app.services.token_tracker import get_usage_stats

        # Parse optional days argument: /stats 7
        parts = text.split()
        days = 30
        if len(parts) > 1:
            try:
                days = int(parts[1])
            except ValueError:
                pass

        stats = await get_usage_stats(user_id=sender, days=days)
        total = stats["total_tokens"]
        prompt = stats["prompt_tokens"]
        completion = stats["completion_tokens"]
        count = stats["request_count"]

        lines = [
            f"📊 Token Usage (last {days} days)",
            f"Total: {total:,} tokens ({count} requests)",
            f"  Prompt: {prompt:,} | Completion: {completion:,}",
        ]
        if stats["by_character"]:
            lines.append("\nBy character:")
            for c in stats["by_character"][:5]:
                lines.append(f"  {c['character_name']}: {c['total_tokens']:,} ({c['request_count']} req)")
        if stats["by_model"]:
            lines.append("\nBy model:")
            for m in stats["by_model"][:5]:
                lines.append(f"  {m['model']}: {m['total_tokens']:,} ({m['request_count']} req)")

        await feishu_client.send_text_message(chat_id, "\n".join(lines))

    elif cmd in _SESSION_FORWARDED_COMMANDS:
        result = await db.execute(
            select(Session).where(
                Session.feishu_chat_id == chat_id, Session.status == "active"
            )
        )
        session = result.scalar_one_or_none()
        if not session:
            await feishu_client.send_text_message(
                chat_id, "No active session. Use /switch to select a character first."
            )
            return

        char = await db.get(Character, session.character_id)
        if not char:
            await feishu_client.send_text_message(chat_id, "Character not found.")
            return

        if cmd == "/hud" and isinstance(db, AsyncSession):
            from app.routers import v3 as v3_router

            try:
                hud = await v3_router.get_session_hud(session.id, branch=None, db=db)
                card = feishu_card_builder.build_hud_card(hud, char_name=char.name)
                await feishu_client.send_interactive_card(chat_id, card)
                return
            except Exception:
                logger.warning("HUD card build failed; falling back to text /hud", exc_info=True)

        from app.routers import sessions as sessions_router

        try:
            session_out = await sessions_router._run_command(
                text,
                session,
                session.id,
                char,
                session.backend_id,
                db,
            )
        except HTTPException as exc:
            await feishu_client.send_text_message(chat_id, f"❌ {exc.detail}")
            return
        except Exception as exc:
            logger.warning("Feishu forwarded command %s failed (%s)", cmd, type(exc).__name__)
            await feishu_client.send_text_message(chat_id, f"❌ 命令执行失败: {exc}")
            return

        if session_out.messages and session_out.messages[-1].role == "assistant":
            await feishu_client.send_text_message(
                chat_id, session_out.messages[-1].content
            )
        else:
            await feishu_client.send_text_message(chat_id, "命令已执行。")

    else:
        await feishu_client.send_text_message(
            chat_id,
            "Available commands: /reset, /switch, /info, /stats, /hud, /mode, "
            "/director, /save, /load, /branch, /research, /roles, /undo, /retry",
        )


# ── Card action (character selection & V3 action suggestions) ────────────────

async def _handle_card_action(body: dict[str, Any], db: AsyncSession) -> None:
    action = body.get("action", {})
    action_value = action.get("value") or {}
    if isinstance(action_value, str):
        try:
            action_value = json.loads(action_value)
        except json.JSONDecodeError:
            action_value = {}

    open_chat_id = (
        body.get("open_chat_id")
        or body.get("context", {}).get("open_chat_id")
        or ""
    )
    sender = (
        body.get("open_id")
        or body.get("operator", {}).get("open_id")
        or ""
    )

    if isinstance(action_value, dict) and action_value.get("action") == "suggest_action":
        suggested_text = str(
            action_value.get("text") or action_value.get("action_text") or ""
        ).strip()
        if open_chat_id and suggested_text:
            await _process_chat_turn(open_chat_id, sender, suggested_text, db)
        return

    option = action.get("option")
    if not option:
        return

    # The option is the character ID from the select_static
    try:
        char_id = int(option)
    except (ValueError, TypeError):
        return

    if not open_chat_id:
        return

    char = await db.get(Character, char_id)
    if not char:
        await feishu_client.send_text_message(open_chat_id, "Character not found.")
        return
    char_name = char.name

    # Create new session
    session = Session(
        character_id=char_id,
        worldbook_ids="[]",
        feishu_chat_id=open_chat_id,
        messages=None,
        status="active",
    )
    initial_records: list[ChatRecord] = []
    first_msg = ""
    if char.first_message:
        first_msg = char.first_message.replace("{{user}}", "User").replace("{{char}}", char_name)
        now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
        initial_records.append(
            ChatRecord(0, "assistant", first_msg, now, char_name)
        )
    try:
        await create_session_with_markdown(
            db,
            memory_service.md_store,
            session,
            initial_records,
        )
    except SessionInitializationError as exc:
        raise HTTPException(500, "Failed to initialize session") from exc

    # Send first message if character has one
    if first_msg:
        card = feishu_client.build_character_reply_card(char_name, first_msg)
        await feishu_client.send_interactive_card(open_chat_id, card)
    else:
        await feishu_client.send_text_message(
            open_chat_id,
            f"Session started with {char_name}! Send a message to begin.",
        )
