"""Health monitoring for the memory/character extraction pipeline.

The pipeline can silently fall behind: a stage raises, or a guard skips the
run, and the checkpoint simply stops advancing. Nothing surfaces that until
someone notices missing character profiles days later.

This module closes that loop:

    detect  -> checkpoint lag / recorded stage error
    notify  -> one Feishu message per session per cooldown window
    act     -> optional auto-catchup that drains the backlog in batches

It is deliberately defensive: monitoring must never break the pipeline, so
every entry point swallows its own exceptions.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from app.config import settings
from app.services import memory
from app.services.md_store import MarkdownMemoryStore
from app.services.stage_receipts import chat_source_identity

logger = logging.getLogger(__name__)

# Lag (in messages) before we consider a session unhealthy.
LAG_WARN = 120
# Lag before auto-catchup kicks in, when enabled.
LAG_ACT = 200
# Records per extraction call during catchup.
CATCHUP_BATCH = 60
# Max batches per automatic catchup, so one session can't hog the proxy.
CATCHUP_MAX_BATCHES = 6
# Minimum seconds between notifications for the same session.
NOTIFY_COOLDOWN = 6 * 3600

_last_notified: dict[int, float] = {}


class HealthReport:
    """Outcome of one health check."""

    def __init__(
        self,
        session_id: int,
        *,
        total: int = 0,
        checkpoint: int = 0,
        error: str = "",
    ) -> None:
        self.session_id = session_id
        self.total = total
        self.checkpoint = checkpoint
        self.error = error

    @property
    def lag(self) -> int:
        return max(0, self.total - self.checkpoint)

    @property
    def healthy(self) -> bool:
        return not self.error and self.lag < LAG_WARN

    def summary(self) -> str:
        lines = [
            "\u26a0\ufe0f \u8bb0\u5fc6\u63d0\u53d6\u7ba1\u9053\u5f02\u5e38",
            f"\u4f1a\u8bdd: {self.session_id}",
            f"\u8fdb\u5ea6: {self.checkpoint}/{self.total}\uff08\u843d\u540e {self.lag} \u6761\uff09",
        ]
        if self.error:
            lines.append(f"\u9519\u8bef: {self.error[:200]}")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"HealthReport(session={self.session_id}, lag={self.lag}, "
            f"error={bool(self.error)})"
        )


async def check(store: MarkdownMemoryStore, session_id: int) -> HealthReport:
    """Read checkpoint state and report on extraction health."""
    try:
        async with store.transaction(session_id) as tx:
            records = await tx.load_chat()
            state = await tx.load_state()
    except Exception:
        logger.exception("health check failed to read session %s", session_id)
        return HealthReport(session_id)

    return HealthReport(
        session_id,
        total=records[-1].number if records else 0,
        checkpoint=state.last_character_message,
        error=state.last_error or "",
    )


async def catchup(
    store: MarkdownMemoryStore,
    session_id: int,
    backend: dict[str, Any],
    *,
    batch: int = CATCHUP_BATCH,
    max_batches: int = CATCHUP_MAX_BATCHES,
    progress: Callable[[int, int, int], None] | None = None,
) -> tuple[int, int, list[str]]:
    """Drain pending records in batches.

    Returns ``(batches_done, new_checkpoint, newly_added_character_names)``.
    Stops at the first failing batch, keeping progress made so far.
    ``progress`` is called as ``(index, total, last_record)`` after each
    successful batch.
    """
    async with store.transaction(session_id) as tx:
        records = await tx.load_chat()
        state = await tx.load_state()

    start = state.last_character_message
    pending = [r for r in records if r.number > start]
    if not pending:
        return 0, start, []

    source = chat_source_identity(records)
    before = set(await memory.list_character_names(session_id))

    batches = [
        pending[i:i + batch] for i in range(0, len(pending), batch)
    ][:max_batches]

    done = 0
    for index, chunk in enumerate(batches, 1):
        messages = [
            {"role": r.role, "content": r.content} for r in chunk
        ]
        started = time.monotonic()
        logger.info(
            "catchup session %s: batch %d/%d, records %s-%s",
            session_id,
            index,
            len(batches),
            chunk[0].number,
            chunk[-1].number,
        )
        try:
            await memory.extract_memory_and_characters(
                session_id,
                messages,
                backend,
                store=store,
                source=source,
            )
        except Exception:
            logger.exception(
                "catchup batch %d/%d failed for session %s at record %s",
                index,
                len(batches),
                session_id,
                chunk[0].number,
            )
            break
        done += 1
        logger.info(
            "catchup session %s: batch %d/%d done in %.1fs -> record %s",
            session_id,
            index,
            len(batches),
            time.monotonic() - started,
            chunk[-1].number,
        )
        if progress is not None:
            try:
                progress(index, len(batches), chunk[-1].number)
            except Exception:
                logger.exception("catchup progress callback failed")

    if not done:
        return 0, start, []

    consumed = batches[done - 1][-1].number
    async with store.transaction(session_id) as tx:
        current = await tx.load_state()
        await tx.save_state(
            replace(
                current,
                last_memory_message=consumed,
                last_character_message=consumed,
                last_error="",
            )
        )

    after = set(await memory.list_character_names(session_id))
    return done, consumed, sorted(after - before)


async def _notify(session_id: int, text: str) -> None:
    """Send a Feishu message to the session's chat, honouring the cooldown."""
    now = time.time()
    if now - _last_notified.get(session_id, 0.0) < NOTIFY_COOLDOWN:
        return

    try:
        from app.db import async_session
        from app.models.tables import Session as SessionRow
        from app.services.feishu_client import send_text_message

        async with async_session() as db:
            row = await db.get(SessionRow, session_id)
            chat_id = row.feishu_chat_id if row else None

        if not chat_id:
            return
        await send_text_message(chat_id, text)
        _last_notified[session_id] = now
    except Exception:
        logger.exception("health notification failed for session %s", session_id)


async def monitor(
    store: MarkdownMemoryStore,
    session_id: int,
    backend: dict[str, Any] | None = None,
) -> HealthReport:
    """Check health, optionally self-heal, and notify when it still hurts.

    Safe to call after every pipeline run; never raises.
    """
    try:
        report = await check(store, session_id)
        if report.healthy:
            return report

        logger.warning(
            "Extraction unhealthy for session %s: lag=%d error=%r",
            session_id,
            report.lag,
            report.error[:120],
        )

        healed = ""
        if (
            backend is not None
            and settings.memory_health_autoheal
            and report.lag >= LAG_ACT
        ):
            done, checkpoint, added = await catchup(
                store, session_id, backend
            )
            if done:
                report = await check(store, session_id)
                healed = (
                    f"\n\u2705 \u5df2\u81ea\u52a8\u8ffd\u5e73 {done} \u6279\uff0c\u8fdb\u5ea6 \u2192 {checkpoint}"
                )
                if added:
                    healed += (
                        f"\n\ud83c\udd95 \u65b0\u589e\u89d2\u8272: {', '.join(added[:10])}"
                    )
                if report.healthy:
                    logger.info(
                        "Extraction self-healed for session %s", session_id
                    )
                    return report

        await _notify(
            session_id,
            report.summary()
            + healed
            + "\n\n\u53ef\u624b\u52a8\u8fd0\u884c /chars catchup \u7ee7\u7eed\u8ffd\u5e73",
        )
        return report
    except Exception:
        logger.exception("health monitor failed for session %s", session_id)
        return HealthReport(session_id)
