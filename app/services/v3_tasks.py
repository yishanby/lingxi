"""Decoupled, fault-isolated async background worker for V3 Archivist, Episodes, and World Tick."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.models.canon import StoryEpisode, StoryTurn, WorldStateSnapshot
from app.models.tables import Backend, Session
from app.services.archivist import (
    _extract_json_object,
    build_archivist_messages,
    build_episode_messages,
    parse_episode_result,
    parse_state_delta,
    sanitize_canon_summary,
)
from app.services.canon_store import CanonStore
from app.services.director import build_world_tick_messages
from app.services.llm import chat_completion
from app.services.md_store import MarkdownMemoryStore
from app.services.output_guard import has_refusal
from app.services.scene_router import BackendDict, CompletionRunner, RoleBackends
from app.services.turn_orchestrator import (
    _adapt_snapshot_for_director,
    _default_env_backend,
    backend_row_to_dict,
)

logger = logging.getLogger(__name__)

_ARCHIVIST_BATCH_LIMIT = 5
_EMPTY_DELTA_MARKERS = frozenset({"", "{}", "null", "[]"})


def _is_empty_delta_json(raw: str | None) -> bool:
    if raw is None:
        return True
    cleaned = str(raw).strip()
    if cleaned in _EMPTY_DELTA_MARKERS:
        return True
    try:
        parsed = json.loads(cleaned)
        return not bool(parsed)
    except (TypeError, ValueError, json.JSONDecodeError):
        return True


def _json_loads_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


async def _default_completion_runner(
    backend: BackendDict,
    messages: list[dict[str, str]],
    params: dict[str, Any],
) -> dict[str, Any]:
    return await chat_completion(
        provider=str(backend["provider"]),
        api_key=str(backend.get("api_key") or ""),
        model=str(backend["model"]),
        base_url=str(backend.get("base_url") or ""),
        messages=messages,
        params=params,
    )


def _normalize_entity_update_for_canon(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Map Archivist flat entity_updates keys into CanonStore static_card/dynamic_state shape."""
    normalized: dict[str, Any] = dict(entry)
    static_card = (
        dict(normalized.get("static_card"))
        if isinstance(normalized.get("static_card"), Mapping)
        else {}
    )
    dynamic_state = (
        dict(normalized.get("dynamic_state"))
        if isinstance(normalized.get("dynamic_state"), Mapping)
        else {}
    )
    for key in ("identity", "appearance", "personality", "background"):
        if normalized.get(key) and key not in static_card:
            static_card[key] = normalized[key]
    for key in ("outfit", "mood", "physical_state", "current_goal", "location", "offscreen_move"):
        if normalized.get(key) and key not in dynamic_state:
            dynamic_state[key] = normalized[key]
    if static_card:
        normalized["static_card"] = static_card
    if dynamic_state:
        normalized["dynamic_state"] = dynamic_state
    if not normalized.get("intimate_profile") and normalized.get("intimate_note"):
        normalized["intimate_profile"] = str(normalized["intimate_note"])
    return normalized


def _build_canon_delta_payload(
    delta_dict: Mapping[str, Any],
    *,
    previous_snapshot: Mapping[str, Any],
    plan_dict: Mapping[str, Any],
) -> dict[str, Any]:
    """Adapt Archivist StateDelta dict for CanonStore.apply_state_delta."""
    payload = dict(delta_dict)

    raw_entities = payload.get("entity_updates") or []
    if isinstance(raw_entities, list):
        payload["entity_updates"] = [
            _normalize_entity_update_for_canon(item)
            for item in raw_entities
            if isinstance(item, Mapping)
        ]

    if not payload.get("present_entities"):
        payload.pop("present_entities", None)

    offscreen_moves = payload.get("offscreen_moves") or []
    if isinstance(offscreen_moves, list):
        extra_entities: list[dict[str, Any]] = []
        for move in offscreen_moves:
            if not isinstance(move, Mapping):
                continue
            name = str(move.get("entity") or move.get("name") or "").strip()
            if not name:
                continue
            action = str(move.get("action") or "").strip()
            location = str(move.get("location") or "").strip()
            summary = f"{location}: {action}".strip(": ") if (location or action) else ""
            if summary:
                extra_entities.append(
                    {
                        "canonical_name": name,
                        "dynamic_state": {
                            "location": location,
                            "offscreen_move": summary,
                        },
                    }
                )
        if extra_entities:
            payload["entity_updates"] = list(payload.get("entity_updates") or []) + extra_entities

    prev_location = str(previous_snapshot.get("location") or "").strip()
    new_location = str(payload.get("location") or "").strip()
    has_movement = bool(
        (new_location and new_location != prev_location)
        or payload.get("arc_updates")
        or payload.get("knowledge_updates")
        or payload.get("inventory_deltas")
        or payload.get("relationship_deltas")
    )
    if has_movement:
        payload["stagnation_count"] = 0
    else:
        payload["stagnation_delta"] = 1

    pacing = str(plan_dict.get("pacing_phase") or "").strip().lower()
    if pacing in {"calm", "rising", "climax", "aftermath"}:
        payload.setdefault("pacing_phase", pacing)

    return payload


def _build_llm_params(backend: BackendDict, max_tokens: int) -> dict[str, Any]:
    params = copy.deepcopy(backend.get("params") or {})
    if not isinstance(params, dict):
        params = {}
    clamped = max(256, min(int(max_tokens), 4096))
    provider = str(backend.get("provider") or "").lower()
    if provider in ("responses", "openai_responses"):
        params["max_output_tokens"] = clamped
    else:
        params.setdefault("max_tokens", clamped)
    return params


RoleResolver = Callable[[AsyncSession, Session], Awaitable[RoleBackends]]


async def _default_role_resolver(db: AsyncSession, session: Session) -> RoleBackends:
    rows = (await db.execute(select(Backend).order_by(Backend.id.asc()))).scalars().all()
    by_id: dict[int, BackendDict] = {row.id: backend_row_to_dict(row) for row in rows}
    all_backends = list(by_id.values())

    def _get(backend_id: int | None) -> BackendDict | None:
        if backend_id is None:
            return None
        found = by_id.get(int(backend_id))
        return copy.deepcopy(found) if found is not None else None

    def _by_tag(tag: str) -> BackendDict | None:
        for item in all_backends:
            if tag in (item.get("role_tags") or []):
                return copy.deepcopy(item)
        return None

    default_backend = next(
        (copy.deepcopy(item) for item in all_backends if item.get("is_default")),
        copy.deepcopy(all_backends[0]) if all_backends else _default_env_backend(),
    )
    plot_writer = (
        _get(getattr(session, "plot_writer_backend_id", None))
        or _get(settings.plot_writer_backend_id)
        or _get(getattr(session, "backend_id", None))
        or _by_tag("plot_writer")
        or default_backend
    )
    director = (
        _get(getattr(session, "director_backend_id", None))
        or _get(settings.resolved_director_backend_id)
        or _by_tag("director")
    )
    archivist = (
        _get(getattr(session, "archivist_backend_id", None))
        or _get(settings.resolved_archivist_backend_id)
        or _by_tag("archivist")
        or copy.deepcopy(plot_writer)
    )
    return RoleBackends(
        director=director,
        plot_writer=plot_writer,
        nsfw_writer=None,
        archivist=archivist,
    )


class V3TaskManager:
    """Fault-isolated async worker for V3 Archivist delta, Episode archival, and World Tick."""

    def __init__(
        self,
        canon_store: CanonStore,
        md_store: MarkdownMemoryStore,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        completion_runner: CompletionRunner | None = None,
        role_resolver: RoleResolver | None = None,
        worker_delay_seconds: float = 0.0,
        archivist_batch_size: int = _ARCHIVIST_BATCH_LIMIT,
    ) -> None:
        self.canon_store = canon_store
        self.md_store = md_store
        self.session_factory = session_factory
        self._completion_runner = completion_runner or _default_completion_runner
        self._role_resolver = role_resolver or _default_role_resolver
        self.worker_delay_seconds = max(0.0, float(worker_delay_seconds))
        self.archivist_batch_size = max(1, int(archivist_batch_size))

        self.queue: asyncio.Queue[int] = asyncio.Queue()
        self.pending: set[int] = set()
        self.running: set[int] = set()
        self.rerun: set[int] = set()
        self.worker: asyncio.Task[None] | None = None
        self.last_stage_errors: dict[int, dict[str, str]] = {}

    async def start(self) -> None:
        if self.worker is not None and not self.worker.done():
            return
        self.worker = asyncio.create_task(
            self._run_worker(),
            name="v3-canon-worker",
        )

    async def stop(self) -> None:
        worker = self.worker
        if worker is None:
            return
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        self.worker = None

    async def submit(self, session_id: int, turn_number: int | None = None) -> None:
        _ = turn_number
        if session_id in self.pending:
            if session_id in self.running:
                self.rerun.add(session_id)
            return
        self.pending.add(session_id)
        await self.queue.put(session_id)

    async def _run_worker(self) -> None:
        while True:
            session_id = await self.queue.get()
            cancelled = False
            self.running.add(session_id)
            try:
                if self.worker_delay_seconds > 0:
                    await asyncio.sleep(self.worker_delay_seconds)
                await self.run_once(session_id)
            except asyncio.CancelledError:
                cancelled = True
                raise
            except Exception:
                logger.exception("V3 background worker failed for session %s", session_id)
            finally:
                self.running.discard(session_id)
                if not cancelled and session_id in self.rerun:
                    self.rerun.discard(session_id)
                    self.queue.put_nowait(session_id)
                else:
                    self.rerun.discard(session_id)
                    self.pending.discard(session_id)
                self.queue.task_done()

    async def run_once(self, session_id: int) -> dict[str, Any]:
        """Run all 3 fault-isolated V3 stages once for deterministic execution and testing."""
        lock = await self.md_store.pipeline_lock_for(session_id)
        async with lock:
            stage_report: dict[str, Any] = {
                "session_id": session_id,
                "archivist": {"ok": True, "processed_turns": 0},
                "episode": {"ok": True, "created": False},
                "world_tick": {"ok": True, "updated_entities": 0},
                "errors": {},
            }

            async with self.session_factory() as db:
                session = await db.get(Session, session_id)
                if session is None:
                    return stage_report
                branch = getattr(session, "current_branch", None) or "main"
                roles = await self._role_resolver(db, session)

            try:
                async with self.session_factory() as db:
                    processed = await self.stage_archivist_delta(
                        db, session_id, branch, roles
                    )
                    await db.commit()
                    stage_report["archivist"] = {
                        "ok": True,
                        "processed_turns": processed,
                    }
            except Exception as exc:
                logger.exception("V3 Stage 1 (archivist_delta) failed for session %s", session_id)
                stage_report["archivist"] = {"ok": False, "error": str(exc)}
                stage_report["errors"]["archivist"] = f"{type(exc).__name__}: {exc}"

            try:
                async with self.session_factory() as db:
                    episode_num = await self.stage_episode_archival(
                        db, session_id, branch, roles
                    )
                    await db.commit()
                    stage_report["episode"] = {
                        "ok": True,
                        "created": episode_num is not None,
                        "episode_number": episode_num,
                    }
            except Exception as exc:
                logger.exception("V3 Stage 2 (episode_archival) failed for session %s", session_id)
                stage_report["episode"] = {"ok": False, "error": str(exc)}
                stage_report["errors"]["episode"] = f"{type(exc).__name__}: {exc}"

            try:
                async with self.session_factory() as db:
                    updated_count = await self.stage_world_tick(
                        db, session_id, branch, roles
                    )
                    await db.commit()
                    stage_report["world_tick"] = {
                        "ok": True,
                        "updated_entities": updated_count,
                    }
            except Exception as exc:
                logger.exception("V3 Stage 3 (world_tick) failed for session %s", session_id)
                stage_report["world_tick"] = {"ok": False, "error": str(exc)}
                stage_report["errors"]["world_tick"] = f"{type(exc).__name__}: {exc}"

            try:
                async with self.session_factory() as db:
                    await self.canon_store.export_markdown_views(
                        db, session_id, self.md_store, branch=branch
                    )
            except Exception as exc:
                logger.warning(
                    "V3 export_markdown_views failed for session %s (%s)",
                    session_id,
                    type(exc).__name__,
                )
                stage_report["errors"]["export"] = f"{type(exc).__name__}: {exc}"

            self.last_stage_errors[session_id] = dict(stage_report["errors"])
            return stage_report

    async def stage_archivist_delta(
        self,
        db: AsyncSession,
        session_id: int,
        branch: str,
        roles: RoleBackends,
    ) -> int:
        """Process up to archivist_batch_size pending turns in chronological order."""
        # Skip historical migrated/rebuilt turns at or before any labeled baseline checkpoint
        # (e.g. 'canonical-rebuild-v3' or 'migrated-v2') so Archivist only processes live new turns!
        baseline_turn = (
            await db.execute(
                select(WorldStateSnapshot.turn_number)
                .where(
                    WorldStateSnapshot.session_id == session_id,
                    WorldStateSnapshot.branch == branch,
                    WorldStateSnapshot.label.in_(("canonical-rebuild-v3", "migrated-v2")),
                )
                .order_by(WorldStateSnapshot.turn_number.desc())
                .limit(1)
            )
        ).scalar_one_or_none()

        query = select(StoryTurn).where(
            StoryTurn.session_id == session_id,
            StoryTurn.branch == branch,
            StoryTurn.msg_type == "ic",
        )
        if baseline_turn is not None:
            query = query.where(StoryTurn.turn_number > int(baseline_turn))

        all_turns = (
            await db.execute(query.order_by(StoryTurn.turn_number.asc()))
        ).scalars().all()

        pending_turns = [
            turn for turn in all_turns if _is_empty_delta_json(turn.delta_json)
        ][: self.archivist_batch_size]

        if not pending_turns:
            return 0

        archivist_backend = roles.archivist or roles.plot_writer or roles.director
        processed = 0

        for turn in pending_turns:
            world_snapshot = await self.canon_store.get_world_snapshot(
                db, session_id, branch=branch, include_intimate=False
            )
            raw_text = ""
            if archivist_backend is not None:
                messages = build_archivist_messages(
                    world_snapshot,
                    turn.user_raw,
                    turn.assistant_raw,
                    turn.turn_number,
                )
                params = _build_llm_params(
                    archivist_backend,
                    settings.archivist_max_output_tokens,
                )
                try:
                    result = await self._completion_runner(
                        archivist_backend, messages, params
                    )
                    raw_text = str(result.get("content") or "")
                except Exception as exc:
                    logger.warning(
                        "Archivist LLM failed for session %s turn %s (%s); using fallback",
                        session_id,
                        turn.turn_number,
                        type(exc).__name__,
                    )
                    raw_text = ""

            delta = parse_state_delta(raw_text, turn.user_raw, turn.assistant_raw)
            delta_dict = delta.model_dump()
            plan_dict = _json_loads_dict(turn.plan_json)
            canon_delta = _build_canon_delta_payload(
                delta_dict,
                previous_snapshot=world_snapshot,
                plan_dict=plan_dict,
            )

            snapshot = await self.canon_store.apply_state_delta(
                db,
                session_id,
                turn.turn_number,
                canon_delta,
                branch=branch,
            )

            safe_summary = sanitize_canon_summary(delta.canon_event_summary)
            if safe_summary:
                turn.canon_event_summary = safe_summary
            if delta.in_game_time:
                turn.in_game_time = delta.in_game_time
            if delta.location:
                turn.location = delta.location
            turn.present_entity_ids = snapshot.present_entity_ids_json
            turn.delta_json = json.dumps(delta_dict, ensure_ascii=False)
            await db.flush()
            await self.canon_store._index_turn(db, turn)
            processed += 1

        return processed

    async def stage_episode_archival(
        self,
        db: AsyncSession,
        session_id: int,
        branch: str,
        roles: RoleBackends,
    ) -> int | None:
        """Archive due turn chunks into StoryEpisode, overall_summary_sfw, and FTS5."""
        chunk_size = max(1, int(settings.canon_episode_size_turns or 10))

        latest_turn = (
            await db.execute(
                select(StoryTurn)
                .where(
                    StoryTurn.session_id == session_id,
                    StoryTurn.branch == branch,
                )
                .order_by(StoryTurn.turn_number.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if latest_turn is None:
            return None

        last_episode = (
            await db.execute(
                select(StoryEpisode)
                .where(
                    StoryEpisode.session_id == session_id,
                    StoryEpisode.branch == branch,
                )
                .order_by(StoryEpisode.episode_number.desc())
                .limit(1)
            )
        ).scalar_one_or_none()

        last_end_turn = int(last_episode.end_turn) if last_episode is not None else 0
        if int(latest_turn.turn_number) - last_end_turn < chunk_size:
            return None

        start_turn = last_end_turn + 1
        end_turn = last_end_turn + chunk_size
        chunk_turns = (
            await db.execute(
                select(StoryTurn)
                .where(
                    StoryTurn.session_id == session_id,
                    StoryTurn.branch == branch,
                    StoryTurn.turn_number >= start_turn,
                    StoryTurn.turn_number <= end_turn,
                )
                .order_by(StoryTurn.turn_number.asc())
            )
        ).scalars().all()
        if not chunk_turns:
            return None

        world_snapshot = await self.canon_store.get_world_snapshot(
            db, session_id, branch=branch, include_intimate=False
        )
        existing_summary = str(world_snapshot.get("overall_summary_sfw") or "")
        turn_dicts = [
            {
                "turn_number": turn.turn_number,
                "canon_event_summary": turn.canon_event_summary,
                "in_game_time": turn.in_game_time,
                "location": turn.location,
            }
            for turn in chunk_turns
        ]

        archivist_backend = roles.archivist or roles.plot_writer or roles.director
        raw_text = ""
        if archivist_backend is not None:
            messages = build_episode_messages(turn_dicts, existing_summary)
            params = _build_llm_params(
                archivist_backend,
                settings.archivist_max_output_tokens,
            )
            result = await self._completion_runner(archivist_backend, messages, params)
            raw_text = str(result.get("content") or "")

        parsed = parse_episode_result(raw_text, turn_dicts, existing_summary)
        episode_number = (
            int(last_episode.episode_number) + 1 if last_episode is not None else 1
        )

        entity_ids: set[int] = set()
        for turn in chunk_turns:
            try:
                ids = json.loads(turn.present_entity_ids or "[]")
                if isinstance(ids, list):
                    for eid in ids:
                        if isinstance(eid, int):
                            entity_ids.add(eid)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue

        episode = StoryEpisode(
            session_id=session_id,
            branch=branch,
            episode_number=episode_number,
            start_turn=int(chunk_turns[0].turn_number),
            end_turn=int(chunk_turns[-1].turn_number),
            title=str(parsed.get("title") or f"第 {episode_number} 章")[:256],
            summary_sfw=str(parsed.get("summary_sfw") or ""),
            state_changes=json.dumps(
                parsed.get("state_changes") or [], ensure_ascii=False
            ),
            foreshadowing=json.dumps(
                parsed.get("foreshadowing") or [], ensure_ascii=False
            ),
            entities_json=json.dumps(sorted(entity_ids), ensure_ascii=False),
        )
        db.add(episode)
        await db.flush()
        await self.canon_store._index_episode(db, episode)

        overall_summary = str(parsed.get("overall_summary_sfw") or "").strip()
        if overall_summary:
            latest_snapshot = (
                await db.execute(
                    select(WorldStateSnapshot)
                    .where(
                        WorldStateSnapshot.session_id == session_id,
                        WorldStateSnapshot.branch == branch,
                    )
                    .order_by(
                        WorldStateSnapshot.turn_number.desc(),
                        WorldStateSnapshot.id.desc(),
                    )
                    .limit(1)
                )
            ).scalar_one_or_none()
            if latest_snapshot is not None:
                latest_snapshot.overall_summary_sfw = overall_summary
            else:
                await self.canon_store.apply_state_delta(
                    db,
                    session_id,
                    int(chunk_turns[-1].turn_number),
                    {"overall_summary_sfw": overall_summary},
                    branch=branch,
                )

        await db.flush()
        return episode_number

    async def stage_world_tick(
        self,
        db: AsyncSession,
        session_id: int,
        branch: str,
        roles: RoleBackends,
    ) -> int:
        """Advance off-screen major NPCs every world_tick_interval_turns turns."""
        interval = max(1, int(settings.world_tick_interval_turns or 6))

        latest_turn = (
            await db.execute(
                select(StoryTurn)
                .where(
                    StoryTurn.session_id == session_id,
                    StoryTurn.branch == branch,
                )
                .order_by(StoryTurn.turn_number.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if latest_turn is None:
            return 0

        turn_number = int(latest_turn.turn_number)
        if turn_number <= 0 or turn_number % interval != 0:
            return 0

        world_snapshot = await self.canon_store.get_world_snapshot(
            db, session_id, branch=branch, include_intimate=False
        )
        director_snapshot = _adapt_snapshot_for_director(world_snapshot)
        offscreen = director_snapshot.get("offscreen_entities") or []
        major_offscreen = [
            entity
            for entity in offscreen
            if isinstance(entity, Mapping)
            and str(entity.get("tier") or "").lower() in {"major", "lead", "protagonist"}
        ]
        if not major_offscreen:
            return 0

        already_ticked = any(
            int((entity.get("dynamic_state") or {}).get("last_world_tick_turn") or 0)
            == turn_number
            for entity in major_offscreen
        )
        if already_ticked:
            return 0

        tick_backend = roles.director or roles.archivist or roles.plot_writer
        if tick_backend is None:
            return 0

        messages = build_world_tick_messages(director_snapshot)
        params = _build_llm_params(tick_backend, settings.director_max_output_tokens)
        result = await self._completion_runner(tick_backend, messages, params)
        raw_text = str(result.get("content") or "")
        if not raw_text or has_refusal(raw_text):
            return 0

        payload = _extract_json_object(raw_text)
        if not payload:
            return 0

        updated = 0
        for move in payload.get("offscreen_moves") or []:
            if not isinstance(move, Mapping):
                continue
            name = str(move.get("entity") or move.get("name") or "").strip()
            if not name:
                continue
            location = str(move.get("location") or "").strip()
            action = str(move.get("action") or "").strip()
            impact = str(move.get("impact") or "").strip()
            summary_parts = [part for part in (location, action, impact) if part]
            move_summary = sanitize_canon_summary(" | ".join(summary_parts))
            if not move_summary:
                continue
            dynamic_update: dict[str, Any] = {
                "offscreen_move": move_summary,
                "last_world_tick_turn": turn_number,
            }
            if location:
                dynamic_update["location"] = location
            await self.canon_store.upsert_entity(
                db,
                session_id,
                name,
                dynamic_state=dynamic_update,
                turn_number=turn_number,
            )
            updated += 1

        if updated > 0:
            await db.flush()
        return updated
