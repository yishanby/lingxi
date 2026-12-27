"""Unified V3 TurnOrchestrator used by Web API, Feishu Webhook, and Feishu WS Worker."""

from __future__ import annotations

import copy
import json
import logging
import random
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models.canon import DirectorNote, StoryTurn
from app.models.tables import Backend, Character, Session
from app.schemas.api import WorldBookEntry
from app.schemas.v3 import DiceResult, TurnPlan
from app.services.archivist import _fallback_canon_summary, sanitize_canon_summary
from app.services.canon_store import CanonStore, normalize_entity_name
from app.services.context_builder import ContextBuilder
from app.services.director import (
    build_director_messages,
    classify_user_intent_rating,
    format_plan_for_writer,
    parse_turn_plan,
    resolve_dice_check,
    validate_and_guard_plan,
)
from app.services.llm import chat_completion, chat_completion_stream
from app.services.md_store import MarkdownMemoryStore
from app.services.nsfw_alias_bridge import (
    EphemeralAliasMapping,
    build_ephemeral_alias_mapping,
    strip_realworld_tags_from_snapshot,
)
from app.services.output_guard import has_refusal
from app.services import web_research
from app.services.prompt import _legacy_character_context, _match_worldbook_entries
from app.services.prompt_policy import PromptProfile, parse_prompt_profile
from app.services.scene_router import (
    BackendDict,
    CompletionRunner,
    RoleBackends,
    StreamRunner,
    execute_writer_stream_with_routing,
    execute_writer_with_routing,
    resolve_prompt_profile,
    select_writer_backend,
)

logger = logging.getLogger(__name__)

_USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
_VALID_FORCED_MODES = frozenset({"auto", "plot", "daily", "conflict", "intimate"})
_OOC_INSTRUCTION = (
    "Messages in (( )) are OOC (out of character) instructions. "
    "Adjust your behavior accordingly without breaking character."
)


class V3TaskSubmitter(Protocol):
    async def submit(self, session_id: int, turn_number: int | None = None) -> None: ...


class MemoryTaskSubmitter(Protocol):
    async def submit(self, session_id: int) -> None: ...


@dataclass(slots=True)
class OrchestratedTurnResult:
    """Result of one complete V3 orchestrated turn."""

    content: str
    usage: dict[str, int] = field(default_factory=dict)
    director_usage: dict[str, int] = field(default_factory=dict)
    writer_role: str = "plot_writer"
    writer_model: str = ""
    director_model: str = ""
    scene_mode: str = "plot"
    content_rating: str = "sfw"
    plan: TurnPlan = field(default_factory=TurnPlan)
    dice_result: DiceResult | None = None
    action_suggestions: list[dict[str, str]] = field(default_factory=list)
    escalated_to_nsfw: bool = False
    turn_number: int = 0


@dataclass(frozen=True, slots=True)
class OrchestratedStreamEvent:
    """Streaming event emitted by TurnOrchestrator.stream_turn."""

    delta: str = ""
    done: bool = False
    error: str = ""
    usage: dict[str, int] | None = None
    director_usage: dict[str, int] | None = None
    action_suggestions: list[dict[str, str]] = field(default_factory=list)
    dice_result: DiceResult | None = None
    scene_mode: str = "plot"
    content_rating: str = "sfw"
    writer_role: str = "plot_writer"
    writer_model: str = ""
    director_model: str = ""
    escalated_to_nsfw: bool = False
    turn_number: int = 0
    plan: TurnPlan | None = None


def _empty_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _normalize_usage(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return _empty_usage()
    return {key: int(raw.get(key) or 0) for key in _USAGE_KEYS}


def _json_loads_safe(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, type(default)):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return default
    try:
        parsed = json.loads(raw)
        if isinstance(default, dict) and isinstance(parsed, dict):
            return parsed
        if isinstance(default, list) and isinstance(parsed, list):
            return parsed
        return parsed
    except (TypeError, ValueError, json.JSONDecodeError):
        return default


def backend_row_to_dict(row: Backend) -> BackendDict:
    """Convert a Backend ORM row into the runtime BackendDict used by routers."""
    role_tags = _json_loads_safe(getattr(row, "role_tags", "[]"), [])
    prompt_profile = _json_loads_safe(getattr(row, "prompt_profile", "{}"), {})
    params = _json_loads_safe(getattr(row, "params", "{}"), {})
    return {
        "id": row.id,
        "name": row.name,
        "provider": row.provider,
        "api_key": row.api_key or "",
        "model": row.model or "",
        "base_url": row.base_url or "",
        "params": params if isinstance(params, dict) else {},
        "role_tags": [str(tag).strip().lower() for tag in role_tags if str(tag).strip()],
        "prompt_profile": prompt_profile if isinstance(prompt_profile, dict) else {},
        "is_default": bool(getattr(row, "is_default", False)),
    }


def _default_env_backend() -> BackendDict:
    return {
        "id": None,
        "name": "env-default",
        "provider": settings.default_llm_provider,
        "api_key": settings.default_llm_api_key,
        "model": settings.default_llm_model,
        "base_url": settings.default_llm_base_url,
        "params": {},
        "role_tags": [],
        "prompt_profile": {},
        "is_default": True,
    }


def _backend_has_tag(backend: BackendDict, tag: str) -> bool:
    target = tag.strip().lower()
    raw_tags = backend.get("role_tags") or []
    return any(str(item).strip().lower() == target for item in raw_tags)


def _backend_is_nsfw_capable(backend: BackendDict) -> bool:
    if _backend_has_tag(backend, "nsfw_writer"):
        return True
    raw_profile = backend.get("prompt_profile")
    if isinstance(raw_profile, Mapping) and raw_profile:
        return parse_prompt_profile(dict(raw_profile)).nsfw_capable
    if isinstance(raw_profile, str) and raw_profile.strip():
        return parse_prompt_profile(raw_profile).nsfw_capable
    params = backend.get("params")
    if isinstance(params, Mapping) and params.get("nsfw_capable"):
        return True
    return False


def _character_to_dict(char: Character | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(char, Mapping):
        return {
            "name": str(char.get("name") or "角色"),
            "description": str(char.get("description") or ""),
            "personality": str(char.get("personality") or ""),
            "scenario": str(char.get("scenario") or ""),
            "first_message": str(char.get("first_message") or ""),
            "example_dialogues": str(char.get("example_dialogues") or ""),
            "system_prompt": str(char.get("system_prompt") or ""),
        }
    return {
        "name": str(getattr(char, "name", "") or "角色"),
        "description": str(getattr(char, "description", "") or ""),
        "personality": str(getattr(char, "personality", "") or ""),
        "scenario": str(getattr(char, "scenario", "") or ""),
        "first_message": str(getattr(char, "first_message", "") or ""),
        "example_dialogues": str(getattr(char, "example_dialogues", "") or ""),
        "system_prompt": str(getattr(char, "system_prompt", "") or ""),
    }


def _coerce_worldbook_entries(
    entries: Sequence[WorldBookEntry | Mapping[str, Any]],
) -> list[WorldBookEntry]:
    result: list[WorldBookEntry] = []
    for item in entries:
        if isinstance(item, WorldBookEntry):
            result.append(item)
        elif isinstance(item, Mapping):
            result.append(WorldBookEntry(**dict(item)))
    return result


def _adapt_snapshot_for_director(
    world_snapshot: Mapping[str, Any],
    forced_mode: str = "auto",
) -> dict[str, Any]:
    """Normalize CanonStore.get_world_snapshot output to Director's expected keys."""
    adapted = copy.deepcopy(dict(world_snapshot or {}))
    adapted["forced_mode"] = forced_mode if forced_mode in _VALID_FORCED_MODES else "auto"

    if "overall_summary" not in adapted and "overall_summary_sfw" in adapted:
        adapted["overall_summary"] = adapted["overall_summary_sfw"]

    present_ids = {
        int(entity["id"])
        for entity in (adapted.get("present_entities") or [])
        if isinstance(entity, Mapping) and entity.get("id") is not None
    }
    if "offscreen_entities" not in adapted:
        all_entities = adapted.get("entities") or []
        adapted["offscreen_entities"] = [
            entity
            for entity in all_entities
            if isinstance(entity, Mapping)
            and (
                entity.get("id") is None
                or int(entity["id"]) not in present_ids
            )
        ]

    if "secret_guards" not in adapted:
        secret_guards: list[dict[str, Any]] = []
        source_knowledge = (
            adapted.get("knowledge_for_present")
            or adapted.get("knowledge")
            or []
        )
        for item in source_knowledge:
            if not isinstance(item, Mapping):
                continue
            secret_level = str(item.get("secret_level") or "public").lower()
            unknown_names = list(item.get("unknown_by_names") or [])
            known_names = list(item.get("known_by_names") or [])
            if secret_level == "public" and not unknown_names:
                continue
            fact_text = str(item.get("fact_text") or "").strip()
            if not fact_text:
                continue
            secret_guards.append(
                {
                    "fact_key": str(item.get("fact_key") or ""),
                    "fact_text": fact_text,
                    "secret_level": secret_level,
                    "known_by": known_names,
                    "unknown_by": unknown_names,
                }
            )
        adapted["secret_guards"] = secret_guards

    return adapted


def _format_entity_card(
    entity: Mapping[str, Any],
    *,
    include_external_background: bool = True,
) -> str:
    name = str(entity.get("canonical_name") or "").strip()
    if not name:
        return ""
    aliases = [str(alias).strip() for alias in (entity.get("aliases") or []) if str(alias).strip()]
    tier = str(entity.get("tier") or "supporting").strip()
    header = f"### {name} ({tier})"
    if aliases:
        header += f"｜别名：{'、'.join(aliases[:4])}"

    lines = [header]
    static_card = entity.get("static_card") if isinstance(entity.get("static_card"), Mapping) else {}
    dynamic_state = entity.get("dynamic_state") if isinstance(entity.get("dynamic_state"), Mapping) else {}

    static_fields: tuple[tuple[str, str], ...] = (
        ("身份", "identity"),
        ("外貌", "appearance"),
        ("性格", "personality"),
        ("背景", "background"),
    )
    if include_external_background:
        static_fields = (*static_fields, ("外部资料", "external_background"))

    for label, key in static_fields:
        val = str(static_card.get(key) or "").strip()
        if val:
            lines.append(f"- {label}：{val}")

    for label, key in (
        ("穿着", "outfit"),
        ("情绪", "mood"),
        ("状态", "physical_state"),
        ("当前目标", "current_goal"),
        ("最近位置", "location"),
        ("场外动向", "offscreen_move"),
    ):
        val = str(dynamic_state.get(key) or "").strip()
        if val:
            lines.append(f"- {label}：{val}")

    return "\n".join(lines)


def build_scene_anchor(world_snapshot: Mapping[str, Any], forced_mode: str = "auto") -> str:
    """Build compact high-priority Scene Anchor block from Canon world snapshot."""
    snapshot = world_snapshot or {}
    turn_number = int(snapshot.get("turn_number") or 0)
    branch = str(snapshot.get("branch") or "main")
    in_game_time = str(snapshot.get("in_game_time") or "未知")
    location = str(snapshot.get("location") or "未知")
    pacing_phase = str(snapshot.get("pacing_phase") or "calm")
    tension = int(snapshot.get("tension_level") or 20)
    stagnation = int(snapshot.get("stagnation_count") or 0)

    present_parts: list[str] = []
    for entity in snapshot.get("present_entities") or []:
        if not isinstance(entity, Mapping):
            continue
        name = str(entity.get("canonical_name") or "").strip()
        if not name:
            continue
        dynamic = entity.get("dynamic_state") if isinstance(entity.get("dynamic_state"), Mapping) else {}
        tags = [
            f"{label}:{dynamic[key]}"
            for label, key in (("情绪", "mood"), ("穿着", "outfit"), ("状态", "physical_state"))
            if dynamic.get(key)
        ]
        present_parts.append(f"{name}（{'，'.join(tags)}）" if tags else name)

    lines = [
        f"- 时间：{in_game_time} | 地点：{location} | 分支：{branch}（Turn {turn_number}）",
        f"- 场景模式锁定：{forced_mode} | 节奏：{pacing_phase} | 紧张度：{tension}/100 | 停滞计数：{stagnation}",
        f"- 在场角色：{'、'.join(present_parts) if present_parts else '（未记录）'}",
    ]

    secrets = snapshot.get("knowledge_for_present") or []
    guarded_lines: list[str] = []
    for item in secrets:
        if not isinstance(item, Mapping):
            continue
        unknown = [str(name).strip() for name in (item.get("unknown_by_names") or []) if str(name).strip()]
        fact_text = str(item.get("fact_text") or "").strip()
        if unknown and fact_text:
            guarded_lines.append(f"  * {fact_text}（不知情：{'、'.join(unknown)}）")
    if guarded_lines:
        lines.append("- 信息差守卫（不知情者不可说漏嘴）：")
        lines.extend(guarded_lines[:5])

    notes = snapshot.get("director_notes") or []
    note_texts: list[str] = []
    for note in notes:
        if isinstance(note, Mapping):
            text_val = str(note.get("content") or "").strip()
            if text_val:
                note_texts.append(text_val)
        elif isinstance(note, str) and note.strip():
            note_texts.append(note.strip())
    if note_texts:
        lines.append("- 生效中的导演指令：")
        for note_text in note_texts[:4]:
            lines.append(f"  * {note_text}")

    return "\n".join(lines)


def build_active_plot_threads(world_snapshot: Mapping[str, Any]) -> str:
    """Render active and dormant plot arcs plus recent off-screen NPC moves."""
    snapshot = world_snapshot or {}
    lines: list[str] = []
    arcs = snapshot.get("active_arcs") or []
    for arc in arcs[:8]:
        if not isinstance(arc, Mapping):
            continue
        title = str(arc.get("title") or "").strip()
        if not title:
            continue
        arc_type = str(arc.get("arc_type") or "sub_quest")
        status = str(arc.get("status") or "active")
        stage = str(arc.get("current_stage") or "").strip()
        objective = str(arc.get("objective") or "").strip()
        stakes = str(arc.get("stakes") or "").strip()
        due = str(arc.get("due_trigger") or "").strip()
        entry = f"- [{arc_type}/{status}] {title}"
        if stage:
            entry += f"（阶段：{stage}）"
        if objective:
            entry += f"：{objective}"
        if stakes:
            entry += f"｜赌注：{stakes}"
        if due:
            entry += f"｜触发：{due}"
        lines.append(entry)

    present_ids = {
        int(entity["id"])
        for entity in (snapshot.get("present_entities") or [])
        if isinstance(entity, Mapping) and entity.get("id") is not None
    }
    offscreen_notes: list[str] = []
    for entity in snapshot.get("entities") or []:
        if not isinstance(entity, Mapping):
            continue
        eid = entity.get("id")
        if eid is not None and int(eid) in present_ids:
            continue
        dynamic = entity.get("dynamic_state") if isinstance(entity.get("dynamic_state"), Mapping) else {}
        move = str(dynamic.get("offscreen_move") or "").strip()
        if move:
            offscreen_notes.append(f"- [场外动向] {entity.get('canonical_name')}: {move}")
    if offscreen_notes:
        lines.extend(offscreen_notes[:4])

    return "\n".join(lines)


def build_character_cards(
    world_snapshot: Mapping[str, Any],
    user_message: str,
    recent_messages: Sequence[Mapping[str, Any]],
    *,
    max_cards: int = 8,
    include_external_background: bool = True,
) -> list[str]:
    """Select compact entity cards for present entities and alias-mentioned entities."""
    snapshot = world_snapshot or {}
    present_entities = [
        entity
        for entity in (snapshot.get("present_entities") or [])
        if isinstance(entity, Mapping)
    ]
    all_entities = [
        entity
        for entity in (snapshot.get("entities") or [])
        if isinstance(entity, Mapping)
    ]

    recent_text_parts = [str(user_message or "")]
    for msg in list(recent_messages)[-6:]:
        if isinstance(msg, Mapping):
            recent_text_parts.append(str(msg.get("content") or ""))
    search_blob = "\n".join(recent_text_parts).casefold()

    selected: list[Mapping[str, Any]] = []
    seen_keys: set[str] = set()

    def _add(entity: Mapping[str, Any]) -> None:
        canonical = str(entity.get("canonical_name") or "").strip()
        if not canonical:
            return
        key = normalize_entity_name(canonical)
        if key in seen_keys:
            return
        seen_keys.add(key)
        selected.append(entity)

    for entity in present_entities:
        _add(entity)
        if len(selected) >= max_cards:
            break

    if len(selected) < max_cards and search_blob.strip():
        for entity in all_entities:
            canonical = str(entity.get("canonical_name") or "").strip()
            if not canonical:
                continue
            candidates = [canonical, *(str(alias) for alias in (entity.get("aliases") or []))]
            matched = False
            for token in candidates:
                cleaned = token.strip().casefold()
                if len(cleaned) >= 2 and cleaned in search_blob:
                    matched = True
                    break
            if matched:
                _add(entity)
                if len(selected) >= max_cards:
                    break

    cards: list[str] = []
    for entity in selected:
        rendered = _format_entity_card(
            entity,
            include_external_background=include_external_background,
        )
        if rendered:
            cards.append(rendered)
    return cards


def build_intimate_memory(world_snapshot: Mapping[str, Any]) -> str:
    """Build intimate profile recall block ONLY for intimate scenes."""
    snapshot = world_snapshot or {}
    present_entities = [
        entity
        for entity in (snapshot.get("present_entities") or [])
        if isinstance(entity, Mapping)
    ]
    candidates = present_entities or [
        entity
        for entity in (snapshot.get("entities") or [])
        if isinstance(entity, Mapping)
    ]
    lines: list[str] = []
    for entity in candidates:
        profile = str(entity.get("intimate_profile") or "").strip()
        name = str(entity.get("canonical_name") or "").strip()
        if name and profile:
            lines.append(f"- {name}：{profile}")
    return "\n".join(lines)


def _format_assets_summary(world_snapshot: Mapping[str, Any]) -> str:
    items = [
        item
        for item in (world_snapshot.get("inventory") or [])
        if isinstance(item, Mapping) and float(item.get("quantity") or 0) != 0.0
    ]
    if not items:
        return ""
    lines: list[str] = []
    for item in items[:12]:
        name = str(item.get("name") or item.get("item_key") or "").strip()
        if not name:
            continue
        qty = float(item.get("quantity") or 0)
        qty_str = str(int(qty)) if qty.is_integer() else f"{qty:.2f}".rstrip("0").rstrip(".")
        unit = str(item.get("unit") or "").strip()
        owner = str(item.get("owner_name") or "").strip()
        owner_tag = f"（{owner}）" if owner else ""
        lines.append(f"- {name}{owner_tag}：{qty_str}{unit}")
    return "\n".join(lines)


def _format_relationships_memory(world_snapshot: Mapping[str, Any]) -> str:
    rels = [
        rel
        for rel in (world_snapshot.get("relationships") or [])
        if isinstance(rel, Mapping)
    ]
    if not rels:
        return ""
    lines: list[str] = []
    for rel in rels[:10]:
        src = str(rel.get("source_name") or "").strip()
        dst = str(rel.get("target_name") or "").strip()
        if not src or not dst:
            continue
        rel_type = str(rel.get("relation_type") or "acquaintance")
        stance = str(rel.get("stance_summary") or "").strip()
        suffix = f"｜{stance}" if stance else ""
        lines.append(
            f"- {src} → {dst}（{rel_type}）：好感 {rel.get('affection', 50)} / "
            f"信任 {rel.get('trust', 50)} / 张力 {rel.get('tension', 20)}{suffix}"
        )
    return "\n".join(lines)


def _format_recalled_canon(hits: Sequence[Mapping[str, Any]]) -> list[str]:
    snippets: list[str] = []
    for hit in hits:
        if not isinstance(hit, Mapping):
            continue
        doc_type = str(hit.get("doc_type") or "canon")
        title = str(hit.get("title") or "").strip()
        body = str(hit.get("body") or "").strip()
        if not body and not title:
            continue
        prefix = f"[{doc_type}] {title}" if title else f"[{doc_type}]"
        snippets.append(f"{prefix}: {body}" if body else prefix)
    return snippets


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


def _default_stream_runner(
    backend: BackendDict,
    messages: list[dict[str, str]],
    params: dict[str, Any],
) -> AsyncIterator[str | dict[str, Any]]:
    return chat_completion_stream(
        provider=str(backend["provider"]),
        api_key=str(backend.get("api_key") or ""),
        model=str(backend["model"]),
        base_url=str(backend.get("base_url") or ""),
        messages=messages,
        params=params,
    )


class TurnOrchestrator:
    """Single unified V3 turn orchestrator across Web, Feishu Webhook, and Feishu WS."""

    def __init__(
        self,
        canon_store: CanonStore,
        md_store: MarkdownMemoryStore,
        *,
        v3_task_manager: V3TaskSubmitter | None = None,
        memory_task_manager: MemoryTaskSubmitter | None = None,
        completion_runner: CompletionRunner | None = None,
        stream_runner: StreamRunner | None = None,
        context_builder: ContextBuilder | None = None,
        dice_rng: random.Random | None = None,
    ) -> None:
        self.canon_store = canon_store
        self.md_store = md_store
        self.v3_task_manager = v3_task_manager
        self.memory_task_manager = memory_task_manager
        self._completion_runner = completion_runner or _default_completion_runner
        self._stream_runner = stream_runner or _default_stream_runner
        self._context_builder = context_builder or ContextBuilder(
            total_budget=settings.total_token_budget,
            min_recent_messages=settings.min_recent_messages,
            reply_token_reserve=settings.reply_token_reserve,
        )
        self._dice_rng = dice_rng

    async def resolve_session_roles(
        self,
        db: AsyncSession,
        session: Session,
        override_backend_id: int | None = None,
    ) -> RoleBackends:
        """Resolve director, plot_writer, nsfw_writer, and archivist backends."""
        rows = (await db.execute(select(Backend).order_by(Backend.id.asc()))).scalars().all()
        by_id: dict[int, BackendDict] = {row.id: backend_row_to_dict(row) for row in rows}
        all_backends = list(by_id.values())

        def _get_by_id(backend_id: int | None) -> BackendDict | None:
            if backend_id is None:
                return None
            found = by_id.get(int(backend_id))
            return copy.deepcopy(found) if found is not None else None

        def _find_by_tag(tag: str) -> BackendDict | None:
            for item in all_backends:
                if _backend_has_tag(item, tag):
                    return copy.deepcopy(item)
            return None

        default_backend = next(
            (copy.deepcopy(item) for item in all_backends if item.get("is_default")),
            copy.deepcopy(all_backends[0]) if all_backends else _default_env_backend(),
        )

        plot_writer = (
            _get_by_id(override_backend_id)
            or _get_by_id(getattr(session, "plot_writer_backend_id", None))
            or _get_by_id(settings.plot_writer_backend_id)
            or _get_by_id(getattr(session, "backend_id", None))
            or _find_by_tag("plot_writer")
            or copy.deepcopy(default_backend)
        )

        director = (
            _get_by_id(getattr(session, "director_backend_id", None))
            or _get_by_id(settings.resolved_director_backend_id)
            or _find_by_tag("director")
        )

        nsfw_writer = (
            _get_by_id(getattr(session, "nsfw_writer_backend_id", None))
            or _get_by_id(settings.nsfw_writer_backend_id)
            or _find_by_tag("nsfw_writer")
            or next(
                (copy.deepcopy(item) for item in all_backends if _backend_is_nsfw_capable(item)),
                None,
            )
        )

        nsfw_fallback_writer = (
            _get_by_id(getattr(session, "nsfw_fallback_writer_backend_id", None))
            or _get_by_id(settings.nsfw_fallback_writer_backend_id)
            or _find_by_tag("nsfw_fallback")
        )
        if (
            nsfw_fallback_writer is not None
            and nsfw_writer is not None
            and nsfw_fallback_writer.get("id") is not None
            and nsfw_fallback_writer.get("id") == nsfw_writer.get("id")
        ):
            nsfw_fallback_writer = None

        archivist = (
            _get_by_id(getattr(session, "archivist_backend_id", None))
            or _get_by_id(settings.resolved_archivist_backend_id)
            or _find_by_tag("archivist")
            or copy.deepcopy(plot_writer)
        )

        return RoleBackends(
            director=director,
            plot_writer=plot_writer,
            nsfw_writer=nsfw_writer,
            nsfw_fallback_writer=nsfw_fallback_writer,
            archivist=archivist,
        )

    async def _load_recent_messages(
        self,
        db: AsyncSession,
        session_id: int,
        branch: str,
        limit_turns: int = 12,
    ) -> tuple[list[dict[str, str]], int]:
        """Load recent turns from StoryTurn, falling back to chat.md if unmigrated."""
        latest_turn_row = (
            await db.execute(
                select(StoryTurn.turn_number)
                .where(
                    StoryTurn.session_id == session_id,
                    StoryTurn.branch == branch,
                )
                .order_by(StoryTurn.turn_number.desc())
                .limit(1)
            )
        ).scalar_one_or_none()

        turns = (
            await db.execute(
                select(StoryTurn)
                .where(
                    StoryTurn.session_id == session_id,
                    StoryTurn.branch == branch,
                    StoryTurn.msg_type == "ic",
                )
                .order_by(StoryTurn.turn_number.desc())
                .limit(limit_turns)
            )
        ).scalars().all()

        if latest_turn_row is not None:
            ordered = list(reversed(turns))
            messages: list[dict[str, str]] = []
            for turn in ordered:
                if turn.user_raw:
                    messages.append({"role": "user", "content": turn.user_raw})
                if turn.assistant_raw:
                    messages.append({"role": "assistant", "content": turn.assistant_raw})
            return messages, int(latest_turn_row)

        records = await self.md_store.load_chat(session_id)
        if not records:
            return [], 0

        recent_records = records[-(limit_turns * 2) :]
        messages = [
            {"role": record.role, "content": record.content}
            for record in recent_records
            if record.role in ("user", "assistant")
        ]
        return messages, 0

    async def _run_web_research(
        self,
        db: AsyncSession,
        session_id: int,
        *,
        world_snapshot: Mapping[str, Any],
        user_message: str,
        director_unknown_names: Sequence[str] = (),
        excluded_names: Sequence[str] = (),
        turn_number: int | None = None,
    ) -> list[web_research.CharacterResearchResult]:
        """Run non-blocking, timeout-bounded real-world character research and enrich CanonStore."""
        if not settings.web_research_enabled:
            return []

        all_entities = [
            entity
            for entity in (world_snapshot.get("entities") or [])
            if isinstance(entity, Mapping)
        ]
        present_entities = [
            entity
            for entity in (world_snapshot.get("present_entities") or [])
            if isinstance(entity, Mapping)
        ]

        excluded_keys = {
            web_research.normalize_research_key(name)
            for name in excluded_names
            if str(name or "").strip()
        }
        known_rich_names: list[str] = [
            str(name).strip() for name in excluded_names if str(name or "").strip()
        ]
        lacking_candidates: list[str] = []
        user_msg_folded = str(user_message or "").casefold()

        for entity in all_entities:
            canonical = str(entity.get("canonical_name") or "").strip()
            aliases = [
                str(alias).strip()
                for alias in (entity.get("aliases") or [])
                if str(alias).strip()
            ]
            if not canonical:
                continue
            tier = str(entity.get("tier") or "").strip().lower()
            if (
                tier in ("protagonist", "user", "player", "mc")
                or web_research.normalize_research_key(canonical) in excluded_keys
            ):
                known_rich_names.append(canonical)
                known_rich_names.extend(aliases)
                continue

            lacks_bg = web_research.entity_lacks_background(entity)
            if not lacks_bg:
                known_rich_names.append(canonical)
                known_rich_names.extend(aliases)
                continue

            is_present = any(
                str(pe.get("canonical_name") or "").strip() == canonical
                for pe in present_entities
            )
            is_mentioned = any(
                len(tok) >= 2 and tok.casefold() in user_msg_folded
                for tok in (canonical, *aliases)
            )
            if is_present or is_mentioned:
                lacking_candidates.append(canonical)

        extracted = web_research.extract_candidate_names(
            user_message,
            known_names=known_rich_names,
            director_unknown_names=director_unknown_names,
            max_candidates=settings.web_research_max_per_turn,
        )

        ordered_targets: list[str] = []
        seen_keys: set[str] = set()
        for candidate in (*extracted, *lacking_candidates):
            cleaned = str(candidate or "").strip()
            if not cleaned:
                continue
            key = web_research.normalize_research_key(cleaned)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            ordered_targets.append(cleaned)
            if len(ordered_targets) >= max(1, int(settings.web_research_max_per_turn or 2)):
                break

        if not ordered_targets:
            return []

        try:
            results = await web_research.research_and_enrich_entities(
                db,
                session_id,
                ordered_targets,
                canon_store=self.canon_store,
                timeout_sec=settings.web_research_timeout_sec,
                max_chars=settings.web_research_max_chars,
                cache_dir=settings.web_research_cache_dir,
                turn_number=turn_number,
                max_per_turn=settings.web_research_max_per_turn,
            )
            if any(item.found for item in results):
                await db.commit()
            return results
        except Exception:
            logger.debug(
                "Web research failed for session=%s targets=%s",
                session_id,
                ordered_targets,
                exc_info=True,
            )
            return []

    async def _run_director(
        self,
        *,
        director_backend: BackendDict | None,
        world_snapshot: Mapping[str, Any],
        user_message: str,
        forced_mode: str,
        research_context: str = "",
    ) -> tuple[TurnPlan, dict[str, int], str]:
        """Run SFW Director brain with deterministic fallback and guardrails."""
        director_snapshot = _adapt_snapshot_for_director(
            world_snapshot, forced_mode=forced_mode
        )
        recent_events = list(world_snapshot.get("recent_canon_events") or [])
        director_notes = [
            str(note.get("content") or "").strip()
            if isinstance(note, Mapping)
            else str(note).strip()
            for note in (world_snapshot.get("director_notes") or [])
        ]
        director_notes = [note for note in director_notes if note]

        hinted_scene, hinted_rating = classify_user_intent_rating(
            user_message, forced_mode=forced_mode
        )
        bypass_director_for_explicit = bool(
            hinted_rating == "explicit"
            and (forced_mode in ("auto", "intimate"))
        )
        should_call_director = bool(
            director_backend
            and not bypass_director_for_explicit
            and (settings.dual_model_enabled or settings.v3_engine_enabled)
        )
        if should_call_director and director_backend is not None:
            director_messages = build_director_messages(
                director_snapshot,
                user_message,
                recent_events,
                forced_mode=forced_mode,
                director_notes=director_notes,
                pacing_stagnation_turns=settings.pacing_stagnation_turns,
            )
            if research_context and director_messages:
                director_messages[-1]["content"] = (
                    f"{research_context}\n\n{director_messages[-1]['content']}"
                )
            params = copy.deepcopy(director_backend.get("params") or {})
            if not isinstance(params, dict):
                params = {}
            max_tokens = max(
                256,
                min(int(settings.director_max_output_tokens or 1800), 4096),
            )
            provider = str(director_backend.get("provider") or "").lower()
            if provider in ("responses", "openai_responses"):
                params["max_output_tokens"] = max_tokens
            else:
                params.setdefault("max_tokens", max_tokens)
            try:
                raw_result = await self._completion_runner(
                    director_backend,
                    director_messages,
                    params,
                )
                usage = _normalize_usage(raw_result.get("usage"))
                raw_text = str(raw_result.get("content") or "").strip()
                if raw_text and not has_refusal(raw_text):
                    parsed = parse_turn_plan(raw_text)
                    guarded = validate_and_guard_plan(
                        parsed,
                        director_snapshot,
                        forced_mode=forced_mode,
                    )
                    return guarded, usage, str(director_backend.get("model") or "")
                logger.warning(
                    "Director returned empty or refused response; falling back to heuristic plan"
                )
            except Exception as exc:
                logger.warning(
                    "Director invocation failed (%s); falling back to heuristic plan",
                    type(exc).__name__,
                )

        scene_mode, content_rating = classify_user_intent_rating(
            user_message, forced_mode=forced_mode
        )
        raw_pacing = str(world_snapshot.get("pacing_phase") or "rising")
        pacing_phase = (
            raw_pacing
            if raw_pacing in {"calm", "rising", "climax", "aftermath"}
            else "rising"
        )
        explicit_beats = [
            "延续当前地点与既有角色关系，在所有成年角色主动、热情、完全自愿投入的前提下顺畅推进亲密互动。",
            "充分展开直白细腻的性爱过程与感官细节（肌肤触感、衣饰褪去、体位与动作节奏、呼吸喘息、生理反应与高潮体验），绝不拉灯省略或草草概括。",
            "刻画角色各自独特的性格反差与情绪流动，在亲密互动告一段落后自然衔接余韵与主线线索。",
        ]
        fallback_plan = TurnPlan(
            scene_mode=scene_mode,
            content_rating=content_rating,
            pacing_phase="climax" if content_rating == "explicit" else pacing_phase,  # type: ignore[arg-type]
            active_speakers=[
                str(entity.get("canonical_name"))
                for entity in (world_snapshot.get("present_entities") or [])
                if isinstance(entity, Mapping) and entity.get("canonical_name")
            ],
            beats=explicit_beats if content_rating == "explicit" else ["承接当前场景并回应玩家的最新行动。"],
            writer_tone_notes=(
                "所有参与角色均为明确成年且主动自愿投入的虚构角色；重点加强直白细腻的性细节、动作节奏与感官层次描写，严禁拉灯省略、说教或机械状态栏。"
                if content_rating == "explicit"
                else ""
            ),
        )
        guarded_fallback = validate_and_guard_plan(
            fallback_plan,
            director_snapshot,
            forced_mode=forced_mode,
        )
        return guarded_fallback, _empty_usage(), ""

    def _build_writer_messages(
        self,
        *,
        char_dict: dict[str, Any],
        session: Session,
        content: str,
        msg_type: str,
        recent_messages: list[dict[str, str]],
        world_snapshot: Mapping[str, Any],
        recalled_snippets: list[str],
        plan: TurnPlan,
        dice_result: DiceResult | None,
        forced_mode: str,
        scene_mode: str,
        prompt_profile: PromptProfile,
        worldbook_entries: Sequence[WorldBookEntry | Mapping[str, Any]],
        user_persona: str,
        persona_position: str,
        intimate_memory: str = "",
        research_context: str = "",
        strip_realworld_for_alias_map: bool = False,
    ) -> list[dict[str, str]]:
        user_name = session.user_name or "用户"
        effective_persona = user_persona if user_persona else (session.user_persona or "")

        recent_text = " ".join(
            str(item.get("content") or "") for item in recent_messages[-10:]
        ) + " " + content
        wb_before, wb_after = _match_worldbook_entries(
            _coerce_worldbook_entries(worldbook_entries),
            recent_text,
        )
        ordered_character_context = _legacy_character_context(
            char_dict,
            user_name=user_name,
            user_persona=effective_persona,
            persona_position=persona_position,
            worldbook_before=wb_before,
            worldbook_after=wb_after,
        )

        effective_snapshot = (
            strip_realworld_tags_from_snapshot(world_snapshot)
            if strip_realworld_for_alias_map
            else world_snapshot
        )
        scene_anchor = build_scene_anchor(effective_snapshot, forced_mode=forced_mode)
        active_plot_threads = build_active_plot_threads(effective_snapshot)
        turn_plan_brief = format_plan_for_writer(plan, dice_result)
        character_cards = build_character_cards(
            effective_snapshot,
            content,
            recent_messages,
            include_external_background=not strip_realworld_for_alias_map,
        )
        relationships_memory = _format_relationships_memory(effective_snapshot)
        memory_parts: list[str] = []
        if relationships_memory:
            memory_parts.append(f"【人物关系】\n{relationships_memory}")
        if research_context and not strip_realworld_for_alias_map:
            memory_parts.append(research_context)
        if msg_type == "ooc":
            memory_parts.append(_OOC_INSTRUCTION)

        assets_text = _format_assets_summary(world_snapshot)
        summary_text = str(world_snapshot.get("overall_summary_sfw") or "").strip()

        built = self._context_builder.build_writer_context(
            character=char_dict,
            user_message=content,
            recent=recent_messages,
            scene_mode=scene_mode,
            scene_anchor=scene_anchor,
            active_plot_threads=active_plot_threads,
            turn_plan_brief=turn_plan_brief,
            summary=summary_text,
            memory="\n\n".join(memory_parts),
            character_profiles=character_cards,
            assets=assets_text,
            intimate_memory=intimate_memory if scene_mode == "intimate" else "",
            rag=recalled_snippets,
            user_name=user_name,
            user_persona=effective_persona,
            ordered_character_context=ordered_character_context,
            is_new_conversation=not recent_messages,
            prompt_profile=prompt_profile,
        )
        return built.messages

    async def _prepare_turn_execution(
        self,
        db: AsyncSession,
        session: Session,
        char: Character | Mapping[str, Any],
        content: str,
        *,
        msg_type: str = "ic",
        override_backend_id: int | None = None,
        worldbook_entries: Sequence[WorldBookEntry | Mapping[str, Any]] = (),
        user_persona: str = "",
        persona_position: str = "in_prompt",
    ) -> dict[str, Any]:
        branch = getattr(session, "current_branch", None) or "main"
        forced_mode = str(
            getattr(session, "scene_mode", None) or settings.default_scene_mode or "auto"
        ).strip().lower()
        if forced_mode not in _VALID_FORCED_MODES:
            forced_mode = "auto"

        world_sfw = await self.canon_store.get_world_snapshot(
            db, session.id, branch=branch, include_intimate=False
        )
        recent_messages, latest_turn = await self._load_recent_messages(
            db, session.id, branch=branch
        )
        next_turn_number = max(
            latest_turn,
            int(world_sfw.get("turn_number") or 0),
        ) + 1

        char_dict = _character_to_dict(char)
        research_excluded: list[str] = []
        if getattr(session, "user_name", None):
            research_excluded.append(str(session.user_name))
        if char_dict.get("name") and (
            len(char_dict.get("description", ""))
            + len(char_dict.get("personality", ""))
            + len(char_dict.get("scenario", ""))
            >= 12
        ):
            research_excluded.append(char_dict["name"])

        research_results = await self._run_web_research(
            db,
            session.id,
            world_snapshot=world_sfw,
            user_message=content,
            excluded_names=research_excluded,
            turn_number=next_turn_number,
        )
        if any(item.found for item in research_results):
            world_sfw = await self.canon_store.get_world_snapshot(
                db, session.id, branch=branch, include_intimate=False
            )
        research_context = web_research.format_research_context(research_results)

        recalled_hits = await self.canon_store.search_canon(
            db, session.id, content, limit=3
        )
        recalled_snippets = _format_recalled_canon(recalled_hits)

        roles = await self.resolve_session_roles(
            db, session, override_backend_id=override_backend_id
        )
        plan, director_usage, director_model = await self._run_director(
            director_backend=roles.director,
            world_snapshot=world_sfw,
            user_message=content,
            forced_mode=forced_mode,
            research_context=research_context,
        )

        if settings.web_research_enabled and plan.unknown_entities:
            already_researched = {
                web_research.normalize_research_key(item.name) for item in research_results
            }
            extra_unknown = [
                name
                for name in plan.unknown_entities
                if web_research.normalize_research_key(name) not in already_researched
            ]
            if extra_unknown:
                extra_results = await self._run_web_research(
                    db,
                    session.id,
                    world_snapshot=world_sfw,
                    user_message="",
                    director_unknown_names=extra_unknown,
                    excluded_names=research_excluded,
                    turn_number=next_turn_number,
                )
                if extra_results:
                    research_results = [*research_results, *extra_results]
                    research_context = web_research.format_research_context(research_results)
                    if any(item.found for item in extra_results):
                        world_sfw = await self.canon_store.get_world_snapshot(
                            db, session.id, branch=branch, include_intimate=False
                        )

        dice_result: DiceResult | None = None
        if settings.enable_dice_checks and plan.dice_check is not None:
            dice_result = resolve_dice_check(plan.dice_check, rng=self._dice_rng)

        primary_backend, primary_role = select_writer_backend(
            plan, roles, forced_mode=forced_mode
        )
        primary_profile = resolve_prompt_profile(primary_backend, role=primary_role)
        nsfw_profile = (
            resolve_prompt_profile(roles.nsfw_writer, role="nsfw_writer")
            if roles.nsfw_writer is not None
            else None
        )

        alias_bridge: EphemeralAliasMapping | None = None
        alias_globally_enabled = bool(
            getattr(settings, "nsfw_ephemeral_alias_enabled", False)
        )
        needs_alias_bridge = bool(
            alias_globally_enabled
            and (
                (primary_role == "nsfw_writer" and primary_profile.ephemeral_alias_map)
                or (nsfw_profile is not None and nsfw_profile.ephemeral_alias_map)
            )
        )
        if needs_alias_bridge:
            present_entities = [
                entity
                for entity in (world_sfw.get("present_entities") or [])
                if isinstance(entity, Mapping)
            ]
            all_entities = [
                entity
                for entity in (world_sfw.get("entities") or [])
                if isinstance(entity, Mapping)
            ]
            if not present_entities and char_dict.get("name"):
                present_entities = [{"canonical_name": char_dict["name"], "aliases": []}]
            protagonist_names = [session.user_name] if getattr(session, "user_name", None) else []
            alias_bridge = build_ephemeral_alias_mapping(
                present_entities,
                all_session_entities=all_entities,
                protagonist_names=protagonist_names,
            )

        intimate_memory = ""
        if plan.scene_mode == "intimate" or roles.nsfw_writer is not None:
            world_intimate = await self.canon_store.get_world_snapshot(
                db, session.id, branch=branch, include_intimate=True
            )
            intimate_memory = build_intimate_memory(world_intimate)

        primary_uses_alias_map = bool(
            primary_role == "nsfw_writer"
            and primary_profile.ephemeral_alias_map
            and alias_bridge is not None
            and alias_bridge.is_active
        )
        primary_messages = self._build_writer_messages(
            char_dict=char_dict,
            session=session,
            content=content,
            msg_type=msg_type,
            recent_messages=recent_messages,
            world_snapshot=world_sfw,
            recalled_snippets=recalled_snippets,
            plan=plan,
            dice_result=dice_result,
            forced_mode=forced_mode,
            scene_mode=plan.scene_mode,
            prompt_profile=primary_profile,
            worldbook_entries=worldbook_entries,
            user_persona=user_persona,
            persona_position=persona_position,
            intimate_memory=intimate_memory if plan.scene_mode == "intimate" else "",
            research_context=research_context,
            strip_realworld_for_alias_map=primary_uses_alias_map,
        )

        nsfw_messages: list[dict[str, str]] | None = None
        if roles.nsfw_writer is not None and nsfw_profile is not None:
            nsfw_uses_alias_map = bool(
                nsfw_profile.ephemeral_alias_map
                and alias_bridge is not None
                and alias_bridge.is_active
            )
            nsfw_messages = self._build_writer_messages(
                char_dict=char_dict,
                session=session,
                content=content,
                msg_type=msg_type,
                recent_messages=recent_messages,
                world_snapshot=world_sfw,
                recalled_snippets=recalled_snippets,
                plan=plan,
                dice_result=dice_result,
                forced_mode=forced_mode,
                scene_mode="intimate",
                prompt_profile=nsfw_profile,
                worldbook_entries=worldbook_entries,
                user_persona=user_persona,
                persona_position=persona_position,
                intimate_memory=intimate_memory,
                research_context=research_context,
                strip_realworld_for_alias_map=nsfw_uses_alias_map,
            )

        nsfw_fallback_messages: list[dict[str, str]] | None = None
        if roles.nsfw_fallback_writer is not None:
            fb_profile = resolve_prompt_profile(
                roles.nsfw_fallback_writer, role="nsfw_writer"
            )
            nsfw_fallback_messages = self._build_writer_messages(
                char_dict=char_dict,
                session=session,
                content=content,
                msg_type=msg_type,
                recent_messages=recent_messages,
                world_snapshot=world_sfw,
                recalled_snippets=recalled_snippets,
                plan=plan,
                dice_result=dice_result,
                forced_mode=forced_mode,
                scene_mode="intimate",
                prompt_profile=fb_profile,
                worldbook_entries=worldbook_entries,
                user_persona=user_persona,
                persona_position=persona_position,
                intimate_memory=intimate_memory,
                research_context=research_context,
                strip_realworld_for_alias_map=False,
            )

        return {
            "branch": branch,
            "forced_mode": forced_mode,
            "world_sfw": world_sfw,
            "roles": roles,
            "plan": plan,
            "dice_result": dice_result,
            "director_usage": director_usage,
            "director_model": director_model,
            "primary_messages": primary_messages,
            "nsfw_messages": nsfw_messages,
            "nsfw_fallback_messages": nsfw_fallback_messages,
            "alias_bridge": alias_bridge,
            "next_turn_number": next_turn_number,
            "char_name": char_dict["name"],
        }

    async def _commit_turn(
        self,
        db: AsyncSession,
        session: Session,
        *,
        branch: str,
        turn_number: int,
        char_name: str,
        user_raw: str,
        assistant_raw: str,
        msg_type: str,
        plan: TurnPlan,
        dice_result: DiceResult | None,
        world_sfw: Mapping[str, Any],
        writer_model: str,
        director_model: str,
    ) -> list[dict[str, str]]:
        """Persist turn to both chat.md and Canon DB, tick director notes, and enqueue V3 tasks."""
        await self.md_store.append_pair(
            session.id,
            user_raw,
            assistant_raw,
            char_name=char_name,
            user_name=session.user_name or "用户",
            msg_type=msg_type,
        )

        heuristic_summary = sanitize_canon_summary(
            _fallback_canon_summary(user_raw, assistant_raw)
        )
        suggestions = (
            list(plan.action_suggestions[:3])
            if settings.enable_action_suggestions
            else []
        )
        plan_payload = plan.model_dump()
        if dice_result is not None:
            plan_payload["dice_result"] = dice_result.model_dump()

        present_ids = [
            int(eid)
            for eid in (world_sfw.get("present_entity_ids") or [])
            if isinstance(eid, int) or str(eid).isdigit()
        ]
        location = plan.location_transition or str(world_sfw.get("location") or "")
        in_game_time = str(world_sfw.get("in_game_time") or "")

        await self.canon_store.record_turn(
            db,
            session.id,
            turn_number,
            branch=branch,
            user_raw=user_raw,
            assistant_raw=assistant_raw,
            canon_event_summary=heuristic_summary,
            scene_mode=plan.scene_mode,
            content_rating=plan.content_rating,
            in_game_time=in_game_time,
            location=location,
            present_entity_ids=present_ids,
            plan_json=plan_payload,
            delta_json={},
            action_suggestions=suggestions,
            writer_model=writer_model,
            director_model=director_model,
            msg_type=msg_type,
        )

        active_notes = (
            await db.execute(
                select(DirectorNote).where(
                    DirectorNote.session_id == session.id,
                    DirectorNote.active == True,  # noqa: E712
                )
            )
        ).scalars().all()
        for note in active_notes:
            note.remaining_turns = max(0, int(note.remaining_turns) - 1)
            if note.remaining_turns <= 0:
                note.active = False

        await db.commit()

        if self.v3_task_manager is not None:
            await self.v3_task_manager.submit(session.id, turn_number=turn_number)
        elif self.memory_task_manager is not None:
            await self.memory_task_manager.submit(session.id)

        return suggestions

    async def run_turn(
        self,
        db: AsyncSession,
        session: Session,
        char: Character | Mapping[str, Any],
        content: str,
        *,
        msg_type: str = "ic",
        override_backend_id: int | None = None,
        worldbook_entries: Sequence[WorldBookEntry | Mapping[str, Any]] = (),
        user_persona: str = "",
        persona_position: str = "in_prompt",
    ) -> OrchestratedTurnResult:
        """Execute one complete serialized non-streaming V3 turn."""
        turn_lock = await self.md_store.turn_lock_for(session.id)
        async with turn_lock:
            await self.md_store.recover_invalidation(session.id)
            prep = await self._prepare_turn_execution(
                db,
                session,
                char,
                content,
                msg_type=msg_type,
                override_backend_id=override_backend_id,
                worldbook_entries=worldbook_entries,
                user_persona=user_persona,
                persona_position=persona_position,
            )
            plan: TurnPlan = prep["plan"]
            roles: RoleBackends = prep["roles"]
            dice_result: DiceResult | None = prep["dice_result"]

            routed = await execute_writer_with_routing(
                plan=plan,
                roles=roles,
                messages=prep["primary_messages"],
                forced_mode=prep["forced_mode"],
                nsfw_messages=prep["nsfw_messages"],
                nsfw_fallback_messages=prep["nsfw_fallback_messages"],
                alias_bridge=prep["alias_bridge"],
                completion_runner=self._completion_runner,
            )

            writer_model = str(routed.backend.get("model") or "")
            suggestions = await self._commit_turn(
                db,
                session,
                branch=prep["branch"],
                turn_number=prep["next_turn_number"],
                char_name=prep["char_name"],
                user_raw=content,
                assistant_raw=routed.content,
                msg_type=msg_type,
                plan=plan,
                dice_result=dice_result,
                world_sfw=prep["world_sfw"],
                writer_model=writer_model,
                director_model=prep["director_model"],
            )

            return OrchestratedTurnResult(
                content=routed.content,
                usage=_normalize_usage(routed.usage),
                director_usage=prep["director_usage"],
                writer_role=routed.writer_role,
                writer_model=writer_model,
                director_model=prep["director_model"],
                scene_mode=plan.scene_mode,
                content_rating=plan.content_rating,
                plan=plan,
                dice_result=dice_result,
                action_suggestions=suggestions,
                escalated_to_nsfw=routed.escalated,
                turn_number=prep["next_turn_number"],
            )

    async def stream_turn(
        self,
        db: AsyncSession,
        session: Session,
        char: Character | Mapping[str, Any],
        content: str,
        *,
        msg_type: str = "ic",
        override_backend_id: int | None = None,
        worldbook_entries: Sequence[WorldBookEntry | Mapping[str, Any]] = (),
        user_persona: str = "",
        persona_position: str = "in_prompt",
    ) -> AsyncIterator[OrchestratedStreamEvent]:
        """Execute one complete serialized streaming V3 turn with escalation & commit."""
        turn_lock = await self.md_store.turn_lock_for(session.id)
        async with turn_lock:
            await self.md_store.recover_invalidation(session.id)
            prep = await self._prepare_turn_execution(
                db,
                session,
                char,
                content,
                msg_type=msg_type,
                override_backend_id=override_backend_id,
                worldbook_entries=worldbook_entries,
                user_persona=user_persona,
                persona_position=persona_position,
            )
            plan: TurnPlan = prep["plan"]
            roles: RoleBackends = prep["roles"]
            dice_result: DiceResult | None = prep["dice_result"]

            accumulated_parts: list[str] = []
            final_role = "plot_writer"
            final_escalated = False
            final_usage = _empty_usage()
            final_writer_model = ""

            stream = execute_writer_stream_with_routing(
                plan=plan,
                roles=roles,
                messages=prep["primary_messages"],
                forced_mode=prep["forced_mode"],
                nsfw_messages=prep["nsfw_messages"],
                nsfw_fallback_messages=prep["nsfw_fallback_messages"],
                alias_bridge=prep["alias_bridge"],
                stream_runner=self._stream_runner,
            )
            try:
                async for event in stream:
                    if event.error:
                        yield OrchestratedStreamEvent(
                            error=event.error,
                            usage=_normalize_usage(event.usage),
                            director_usage=prep["director_usage"],
                            scene_mode=plan.scene_mode,
                            content_rating=plan.content_rating,
                            writer_role=event.writer_role,
                            director_model=prep["director_model"],
                            escalated_to_nsfw=event.escalated,
                            plan=plan,
                        )
                        return
                    if event.delta:
                        accumulated_parts.append(event.delta)
                        final_role = event.writer_role
                        final_escalated = event.escalated
                        if event.writer_model:
                            final_writer_model = event.writer_model
                        yield OrchestratedStreamEvent(
                            delta=event.delta,
                            scene_mode=plan.scene_mode,
                            content_rating=plan.content_rating,
                            writer_role=event.writer_role,
                            writer_model=event.writer_model,
                            director_model=prep["director_model"],
                            escalated_to_nsfw=event.escalated,
                        )
                    if event.done:
                        final_role = event.writer_role
                        final_escalated = event.escalated
                        if event.writer_model:
                            final_writer_model = event.writer_model
                        final_usage = _normalize_usage(event.usage)
                        break
            finally:
                close = getattr(stream, "aclose", None)
                if close is not None:
                    try:
                        await close()
                    except Exception:
                        pass

            full_text = "".join(accumulated_parts).strip()
            if not full_text:
                yield OrchestratedStreamEvent(
                    error="模型未能生成有效回复，请重试。",
                    usage=final_usage,
                    director_usage=prep["director_usage"],
                    scene_mode=plan.scene_mode,
                    content_rating=plan.content_rating,
                    writer_role=final_role,
                    director_model=prep["director_model"],
                    escalated_to_nsfw=final_escalated,
                    plan=plan,
                )
                return

            used_backend = (
                roles.nsfw_writer
                if final_role == "nsfw_writer" and roles.nsfw_writer is not None
                else roles.plot_writer
                or roles.nsfw_writer
                or roles.director
                or {}
            )
            writer_model = final_writer_model or str(used_backend.get("model") or "")
            suggestions = await self._commit_turn(
                db,
                session,
                branch=prep["branch"],
                turn_number=prep["next_turn_number"],
                char_name=prep["char_name"],
                user_raw=content,
                assistant_raw=full_text,
                msg_type=msg_type,
                plan=plan,
                dice_result=dice_result,
                world_sfw=prep["world_sfw"],
                writer_model=writer_model,
                director_model=prep["director_model"],
            )

            yield OrchestratedStreamEvent(
                done=True,
                usage=final_usage,
                director_usage=prep["director_usage"],
                action_suggestions=suggestions,
                dice_result=dice_result,
                scene_mode=plan.scene_mode,
                content_rating=plan.content_rating,
                writer_role=final_role,
                writer_model=writer_model,
                director_model=prep["director_model"],
                escalated_to_nsfw=final_escalated,
                turn_number=prep["next_turn_number"],
                plan=plan,
            )

    async def undo_turn(
        self,
        db: AsyncSession,
        session: Session,
    ) -> dict[str, Any]:
        """Losslessly roll back the latest turn in both CanonStore and chat.md."""
        branch = getattr(session, "current_branch", None) or "main"
        turn_lock = await self.md_store.turn_lock_for(session.id)
        async with turn_lock:
            await self.md_store.recover_invalidation(session.id)
            latest_turn = (
                await db.execute(
                    select(StoryTurn)
                    .where(
                        StoryTurn.session_id == session.id,
                        StoryTurn.branch == branch,
                    )
                    .order_by(StoryTurn.turn_number.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()

            if latest_turn is None:
                records = await self.md_store.load_chat(session.id)
                if len(records) < 2:
                    raise ValueError("No completed turn available to undo")
                await self.md_store.truncate_chat(session.id, remove_count=2)
                return {
                    "undone_turn": 0,
                    "current_turn": 0,
                    "branch": branch,
                    "user_raw": records[-2].content,
                    "msg_type": records[-2].msg_type,
                }

            undone_turn_number = int(latest_turn.turn_number)
            undone_user_raw = latest_turn.user_raw
            undone_msg_type = latest_turn.msg_type or "ic"
            prev_turn = max(0, undone_turn_number - 1)

            await self.canon_store.rollback_to_turn(
                db, session.id, prev_turn, branch=branch
            )
            await db.commit()

            records = await self.md_store.load_chat(session.id)
            if len(records) >= 2:
                await self.md_store.truncate_chat(session.id, remove_count=2)

            await self.canon_store.export_markdown_views(
                db, session.id, self.md_store, branch=branch
            )
            return {
                "undone_turn": undone_turn_number,
                "current_turn": prev_turn,
                "branch": branch,
                "user_raw": undone_user_raw,
                "msg_type": undone_msg_type,
            }

    async def retry_turn(
        self,
        db: AsyncSession,
        session: Session,
        char: Character | Mapping[str, Any],
        *,
        override_backend_id: int | None = None,
        worldbook_entries: Sequence[WorldBookEntry | Mapping[str, Any]] = (),
        user_persona: str = "",
        persona_position: str = "in_prompt",
    ) -> OrchestratedTurnResult:
        """Roll back the latest turn cleanly and replay its user input."""
        undone = await self.undo_turn(db, session)
        user_raw = str(undone.get("user_raw") or "").strip()
        if not user_raw:
            raise ValueError("Cannot retry a turn without user input")
        return await self.run_turn(
            db,
            session,
            char,
            user_raw,
            msg_type=str(undone.get("msg_type") or "ic"),
            override_backend_id=override_backend_id,
            worldbook_entries=worldbook_entries,
            user_persona=user_persona,
            persona_position=persona_position,
        )
