"""V3 Canon DB repository and deterministic world-state engine."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from sqlalchemy import delete, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.canon import (
    DirectorNote,
    InventoryItem,
    KnowledgeItem,
    PlotArc,
    StoryEntity,
    StoryEpisode,
    StoryRelationship,
    StoryTurn,
    WorldStateSnapshot,
)
from app.models.tables import Session

logger = logging.getLogger(__name__)

_PARENTHETICAL_SUFFIX_RE = re.compile(r"(?:\s*[（(][^()（）]*[）)])+\s*$")
_WHITESPACE_RE = re.compile(r"\s+")
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_WORD_RUN_RE = re.compile(r"[A-Za-z0-9_]+")
_PACING_PHASES = {"calm", "rising", "climax", "aftermath"}


def _json_loads(raw: str | None, default: Any) -> Any:
    if raw is None or not str(raw).strip():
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


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=False)


def _clamp_int(value: Any, low: int = 0, high: int = 100, default: int = 50) -> int:
    try:
        numeric = int(round(float(value)))
    except (TypeError, ValueError):
        numeric = default
    return max(low, min(high, numeric))


def _strip_parenthetical_suffix(name: str) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", str(name or "").strip())
    stripped = _PARENTHETICAL_SUFFIX_RE.sub("", cleaned).strip()
    return stripped or cleaned


def normalize_entity_name(name: str) -> str:
    """Normalize an entity name or alias for case- and suffix-insensitive matching."""
    stripped = _strip_parenthetical_suffix(name)
    return _WHITESPACE_RE.sub(" ", stripped).strip().casefold()


def expand_cjk_bigrams(raw_text: str) -> str:
    """Build an FTS5-friendly token string combining original text and CJK bigrams."""
    source = str(raw_text or "").strip()
    if not source:
        return ""
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(token: str) -> None:
        normalized = token.strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            tokens.append(normalized)

    for word in _WORD_RUN_RE.findall(source):
        _add(word.casefold())

    for run in _CJK_RUN_RE.findall(source):
        _add(run)
        if len(run) == 1:
            _add(run)
            continue
        for index in range(len(run) - 1):
            _add(run[index : index + 2])

    return " ".join(tokens)


def _build_fts_query(query: str) -> str:
    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        cleaned = term.replace('"', "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            terms.append(f'"{cleaned}"')

    for word in _WORD_RUN_RE.findall(query):
        _add(word.casefold())

    for run in _CJK_RUN_RE.findall(query):
        if len(run) <= 2:
            _add(run)
        else:
            for index in range(len(run) - 1):
                _add(run[index : index + 2])

    return " AND ".join(terms)


def _dedupe_strings(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in values:
        cleaned = _WHITESPACE_RE.sub(" ", str(item or "").strip())
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _dedupe_ints(values: Iterable[Any]) -> list[int]:
    result: list[int] = []
    seen: set[int] = set()
    for item in values:
        try:
            numeric = int(item)
        except (TypeError, ValueError):
            continue
        if numeric not in seen:
            seen.add(numeric)
            result.append(numeric)
    return result


def _normalize_item_key(item_key: str | None, name: str | None) -> str:
    raw = str(item_key or name or "").strip()
    if not raw:
        return ""
    return _WHITESPACE_RE.sub("_", raw).casefold()


def _format_quantity(quantity: float, unit: str) -> str:
    if float(quantity).is_integer():
        amount = str(int(quantity))
    else:
        amount = f"{quantity:.2f}".rstrip("0").rstrip(".")
    return f"{amount}{unit}" if unit else amount


class CanonStore:
    """Async Canon DB repository and deterministic world-state manager."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self.session_factory = session_factory

    async def resolve_entity(
        self,
        db: AsyncSession,
        session_id: int,
        name_or_alias: str | int,
    ) -> StoryEntity | None:
        if isinstance(name_or_alias, int) and not isinstance(name_or_alias, bool):
            entity = await db.get(StoryEntity, name_or_alias)
            if entity is not None and entity.session_id == session_id:
                return entity
            return None

        raw_query = str(name_or_alias or "").strip()
        if not raw_query:
            return None

        target_norm = normalize_entity_name(raw_query)
        raw_folded = _WHITESPACE_RE.sub(" ", raw_query).casefold()

        rows = (
            await db.execute(
                select(StoryEntity)
                .where(StoryEntity.session_id == session_id)
                .order_by(StoryEntity.id.asc())
            )
        ).scalars().all()

        exact_canonical_match: StoryEntity | None = None
        alias_match: StoryEntity | None = None
        for entity in rows:
            canonical_folded = _WHITESPACE_RE.sub(" ", entity.canonical_name.strip()).casefold()
            canonical_norm = normalize_entity_name(entity.canonical_name)
            if canonical_folded == raw_folded or canonical_norm == target_norm:
                exact_canonical_match = entity
                break
            aliases = _json_loads(entity.aliases_json, [])
            for alias in aliases:
                alias_str = str(alias or "").strip()
                if not alias_str:
                    continue
                if (
                    _WHITESPACE_RE.sub(" ", alias_str).casefold() == raw_folded
                    or normalize_entity_name(alias_str) == target_norm
                ):
                    alias_match = entity
                    break
            if alias_match is not None:
                break

        return exact_canonical_match or alias_match

    async def _resolve_or_create_entity_id(
        self,
        db: AsyncSession,
        session_id: int,
        ref: Any,
        turn_number: int = 0,
    ) -> int | None:
        if ref is None:
            return None
        if isinstance(ref, int) and not isinstance(ref, bool):
            entity = await self.resolve_entity(db, session_id, ref)
            return entity.id if entity is not None else None
        raw = str(ref).strip()
        if not raw:
            return None
        if raw.isdigit():
            entity = await self.resolve_entity(db, session_id, int(raw))
            if entity is not None:
                return entity.id
        entity = await self.resolve_entity(db, session_id, raw)
        if entity is None:
            stripped = _strip_parenthetical_suffix(raw)
            entity = await self.upsert_entity(
                db,
                session_id,
                canonical_name=stripped,
                aliases=[raw] if raw != stripped else [],
                turn_number=turn_number,
            )
        return entity.id

    async def upsert_entity(
        self,
        db: AsyncSession,
        session_id: int,
        canonical_name: str,
        *,
        entity_type: str | None = None,
        aliases: Sequence[str] | None = None,
        tier: str | None = None,
        static_card: Mapping[str, Any] | None = None,
        dynamic_state: Mapping[str, Any] | None = None,
        intimate_profile: str | None = None,
        turn_number: int | None = None,
        is_active: bool | None = None,
    ) -> StoryEntity:
        cleaned_input = _WHITESPACE_RE.sub(" ", str(canonical_name or "").strip())
        canonical_clean = _strip_parenthetical_suffix(cleaned_input)
        if not canonical_clean:
            raise ValueError("canonical_name cannot be empty")

        candidate_aliases = list(aliases or [])
        if cleaned_input and cleaned_input != canonical_clean:
            candidate_aliases.append(cleaned_input)

        existing = await self.resolve_entity(db, session_id, canonical_clean)
        if existing is None:
            for alias in candidate_aliases:
                existing = await self.resolve_entity(db, session_id, alias)
                if existing is not None:
                    break

        if existing is None:
            merged_aliases = [
                alias
                for alias in _dedupe_strings(candidate_aliases)
                if alias.casefold() != canonical_clean.casefold()
            ]
            seen_turn = int(turn_number or 0)
            entity = StoryEntity(
                session_id=session_id,
                canonical_name=canonical_clean,
                entity_type=str(entity_type or "character"),
                aliases_json=_json_dumps(merged_aliases),
                tier=str(tier or "supporting"),
                static_card_json=_json_dumps(dict(static_card or {})),
                dynamic_state_json=_json_dumps(dict(dynamic_state or {})),
                intimate_profile=str(intimate_profile or ""),
                first_seen_turn=seen_turn,
                last_seen_turn=seen_turn,
                is_active=True if is_active is None else bool(is_active),
            )
            db.add(entity)
            await db.flush()
            await self._index_entity(db, entity)
            return entity

        existing_aliases = _json_loads(existing.aliases_json, [])
        if normalize_entity_name(canonical_clean) != normalize_entity_name(
            existing.canonical_name
        ):
            candidate_aliases.append(canonical_clean)
        merged_aliases = [
            alias
            for alias in _dedupe_strings([*existing_aliases, *candidate_aliases])
            if alias.casefold() != existing.canonical_name.casefold()
        ]
        existing.aliases_json = _json_dumps(merged_aliases)

        if entity_type:
            existing.entity_type = str(entity_type)
        if tier:
            existing.tier = str(tier)
        if static_card:
            merged_static = _json_loads(existing.static_card_json, {})
            for key, value in static_card.items():
                if value is not None and value != "":
                    merged_static[str(key)] = value
            existing.static_card_json = _json_dumps(merged_static)
        if dynamic_state:
            merged_dynamic = _json_loads(existing.dynamic_state_json, {})
            for key, value in dynamic_state.items():
                if value is not None:
                    merged_dynamic[str(key)] = value
            existing.dynamic_state_json = _json_dumps(merged_dynamic)
        if intimate_profile is not None and intimate_profile != "":
            existing.intimate_profile = str(intimate_profile)
        if turn_number is not None:
            numeric_turn = int(turn_number)
            if existing.first_seen_turn == 0 or (
                numeric_turn > 0 and numeric_turn < existing.first_seen_turn
            ):
                existing.first_seen_turn = numeric_turn
            if numeric_turn > existing.last_seen_turn:
                existing.last_seen_turn = numeric_turn
        if is_active is not None:
            existing.is_active = bool(is_active)

        await db.flush()
        await self._index_entity(db, existing)
        return existing

    async def merge_entities(
        self,
        db: AsyncSession,
        session_id: int,
        source_id: int,
        target_id: int,
    ) -> StoryEntity:
        if source_id == target_id:
            target = await db.get(StoryEntity, target_id)
            if target is None or target.session_id != session_id:
                raise ValueError("target entity not found")
            return target

        source = await db.get(StoryEntity, source_id)
        target = await db.get(StoryEntity, target_id)
        if (
            source is None
            or target is None
            or source.session_id != session_id
            or target.session_id != session_id
        ):
            raise ValueError("source or target entity not found in session")

        source_aliases = _json_loads(source.aliases_json, [])
        target_aliases = _json_loads(target.aliases_json, [])
        merged_aliases = [
            alias
            for alias in _dedupe_strings(
                [*target_aliases, source.canonical_name, *source_aliases]
            )
            if alias.casefold() != target.canonical_name.casefold()
        ]
        target.aliases_json = _json_dumps(merged_aliases)

        merged_static = _json_loads(source.static_card_json, {})
        merged_static.update(_json_loads(target.static_card_json, {}))
        target.static_card_json = _json_dumps(merged_static)

        merged_dynamic = _json_loads(source.dynamic_state_json, {})
        merged_dynamic.update(_json_loads(target.dynamic_state_json, {}))
        target.dynamic_state_json = _json_dumps(merged_dynamic)

        if not target.intimate_profile and source.intimate_profile:
            target.intimate_profile = source.intimate_profile
        elif (
            target.intimate_profile
            and source.intimate_profile
            and source.intimate_profile not in target.intimate_profile
        ):
            target.intimate_profile = (
                f"{target.intimate_profile}\n{source.intimate_profile}"
            )

        if source.first_seen_turn and (
            target.first_seen_turn == 0
            or source.first_seen_turn < target.first_seen_turn
        ):
            target.first_seen_turn = source.first_seen_turn
        target.last_seen_turn = max(target.last_seen_turn, source.last_seen_turn)

        relationships = (
            await db.execute(
                select(StoryRelationship).where(
                    StoryRelationship.session_id == session_id
                )
            )
        ).scalars().all()
        rel_by_pair: dict[tuple[int, int], StoryRelationship] = {
            (rel.source_entity_id, rel.target_entity_id): rel
            for rel in relationships
        }
        for rel in list(relationships):
            if rel.source_entity_id != source_id and rel.target_entity_id != source_id:
                continue
            new_source = target_id if rel.source_entity_id == source_id else rel.source_entity_id
            new_target = target_id if rel.target_entity_id == source_id else rel.target_entity_id
            rel_by_pair.pop((rel.source_entity_id, rel.target_entity_id), None)
            if new_source == new_target:
                await db.delete(rel)
                continue
            existing_rel = rel_by_pair.get((new_source, new_target))
            if existing_rel is not None:
                if rel.last_updated_turn > existing_rel.last_updated_turn:
                    existing_rel.relation_type = rel.relation_type
                    existing_rel.affection = rel.affection
                    existing_rel.trust = rel.trust
                    existing_rel.tension = rel.tension
                    existing_rel.power_dynamic = rel.power_dynamic
                    existing_rel.stance_summary = (
                        rel.stance_summary or existing_rel.stance_summary
                    )
                    existing_rel.last_updated_turn = rel.last_updated_turn
                elif not existing_rel.stance_summary and rel.stance_summary:
                    existing_rel.stance_summary = rel.stance_summary
                await db.delete(rel)
            else:
                rel.source_entity_id = new_source
                rel.target_entity_id = new_target
                rel_by_pair[(new_source, new_target)] = rel

        inventory_items = (
            await db.execute(
                select(InventoryItem).where(
                    InventoryItem.session_id == session_id,
                    InventoryItem.owner_entity_id == source_id,
                )
            )
        ).scalars().all()
        for item in inventory_items:
            item.owner_entity_id = target_id

        knowledge_items = (
            await db.execute(
                select(KnowledgeItem).where(KnowledgeItem.session_id == session_id)
            )
        ).scalars().all()
        for fact in knowledge_items:
            known_ids = _dedupe_ints(
                target_id if entity_id == source_id else entity_id
                for entity_id in _json_loads(fact.known_by_json, [])
            )
            unknown_ids = [
                entity_id
                for entity_id in _dedupe_ints(
                    target_id if entity_id == source_id else entity_id
                    for entity_id in _json_loads(fact.unknown_by_json, [])
                )
                if entity_id not in known_ids
            ]
            fact.known_by_json = _json_dumps(known_ids)
            fact.unknown_by_json = _json_dumps(unknown_ids)

        plot_arcs = (
            await db.execute(
                select(PlotArc).where(PlotArc.session_id == session_id)
            )
        ).scalars().all()
        for arc in plot_arcs:
            involved = _dedupe_ints(
                target_id if entity_id == source_id else entity_id
                for entity_id in _json_loads(arc.involved_entities_json, [])
            )
            arc.involved_entities_json = _json_dumps(involved)

        turns = (
            await db.execute(
                select(StoryTurn).where(StoryTurn.session_id == session_id)
            )
        ).scalars().all()
        for turn in turns:
            present = _dedupe_ints(
                target_id if entity_id == source_id else entity_id
                for entity_id in _json_loads(turn.present_entity_ids, [])
            )
            turn.present_entity_ids = _json_dumps(present)

        snapshots = (
            await db.execute(
                select(WorldStateSnapshot).where(
                    WorldStateSnapshot.session_id == session_id
                )
            )
        ).scalars().all()
        for snap in snapshots:
            present = _dedupe_ints(
                target_id if entity_id == source_id else entity_id
                for entity_id in _json_loads(snap.present_entity_ids_json, [])
            )
            snap.present_entity_ids_json = _json_dumps(present)

        await self._delete_fts_doc(db, session_id, "entity", source_id)
        await db.delete(source)
        await db.flush()
        await self._index_entity(db, target)
        return target

    async def get_world_snapshot(
        self,
        db: AsyncSession,
        session_id: int,
        branch: str = "main",
        *,
        include_intimate: bool = False,
    ) -> dict[str, Any]:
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

        session_row = await db.get(Session, session_id)
        active_branch = (
            session_row.current_branch
            if session_row is not None and session_row.current_branch
            else "main"
        )
        blob_override = (
            _json_loads(latest_snapshot.state_blob_json, {})
            if latest_snapshot is not None and branch != active_branch
            else None
        )
        if blob_override:
            return await self._build_snapshot_from_blob(
                db,
                session_id,
                branch,
                latest_snapshot,
                blob_override,
                include_intimate=include_intimate,
            )

        entities = (
            await db.execute(
                select(StoryEntity)
                .where(
                    StoryEntity.session_id == session_id,
                    StoryEntity.is_active == True,  # noqa: E712
                )
                .order_by(StoryEntity.id.asc())
            )
        ).scalars().all()
        entity_map = {entity.id: entity for entity in entities}

        present_ids = _dedupe_ints(
            _json_loads(
                latest_snapshot.present_entity_ids_json if latest_snapshot else "[]",
                [],
            )
        )
        present_entities = [
            self._serialize_entity(
                entity_map[entity_id], include_intimate=include_intimate
            )
            for entity_id in present_ids
            if entity_id in entity_map
        ]

        relationships = (
            await db.execute(
                select(StoryRelationship)
                .where(StoryRelationship.session_id == session_id)
                .order_by(StoryRelationship.id.asc())
            )
        ).scalars().all()

        knowledge_rows = (
            await db.execute(
                select(KnowledgeItem)
                .where(
                    KnowledgeItem.session_id == session_id,
                    KnowledgeItem.is_active == True,  # noqa: E712
                )
                .order_by(KnowledgeItem.id.asc())
            )
        ).scalars().all()

        present_set = set(present_ids)
        knowledge_for_present: list[dict[str, Any]] = []
        all_knowledge: list[dict[str, Any]] = []
        for item in knowledge_rows:
            known_by = _dedupe_ints(_json_loads(item.known_by_json, []))
            unknown_by = _dedupe_ints(_json_loads(item.unknown_by_json, []))
            serialized = {
                "id": item.id,
                "fact_key": item.fact_key,
                "fact_text": item.fact_text,
                "secret_level": item.secret_level,
                "known_by": known_by,
                "unknown_by": unknown_by,
                "known_by_names": [
                    entity_map[eid].canonical_name
                    for eid in known_by
                    if eid in entity_map
                ],
                "unknown_by_names": [
                    entity_map[eid].canonical_name
                    for eid in unknown_by
                    if eid in entity_map
                ],
                "source_turn": item.source_turn,
            }
            all_knowledge.append(serialized)
            if not present_set or (
                set(known_by) & present_set or set(unknown_by) & present_set
            ):
                knowledge_for_present.append(serialized)

        plot_arcs = (
            await db.execute(
                select(PlotArc)
                .where(PlotArc.session_id == session_id)
                .order_by(PlotArc.id.asc())
            )
        ).scalars().all()
        active_arcs = [
            self._serialize_arc(arc, entity_map)
            for arc in plot_arcs
            if arc.status in {"active", "dormant"}
        ]

        inventory_rows = (
            await db.execute(
                select(InventoryItem)
                .where(InventoryItem.session_id == session_id)
                .order_by(InventoryItem.id.asc())
            )
        ).scalars().all()

        recent_turns = (
            await db.execute(
                select(StoryTurn)
                .where(
                    StoryTurn.session_id == session_id,
                    StoryTurn.branch == branch,
                )
                .order_by(StoryTurn.turn_number.desc())
                .limit(10)
            )
        ).scalars().all()
        recent_turns = list(reversed(recent_turns))

        director_notes = (
            await db.execute(
                select(DirectorNote)
                .where(
                    DirectorNote.session_id == session_id,
                    DirectorNote.active == True,  # noqa: E712
                    DirectorNote.remaining_turns > 0,
                )
                .order_by(DirectorNote.id.asc())
            )
        ).scalars().all()

        return {
            "session_id": session_id,
            "branch": branch,
            "turn_number": latest_snapshot.turn_number if latest_snapshot else (
                recent_turns[-1].turn_number if recent_turns else 0
            ),
            "in_game_time": latest_snapshot.in_game_time if latest_snapshot else "",
            "location": latest_snapshot.location if latest_snapshot else "",
            "present_entity_ids": present_ids,
            "present_entities": present_entities,
            "entities": [
                self._serialize_entity(entity, include_intimate=include_intimate)
                for entity in entities
            ],
            "pacing": {
                "phase": latest_snapshot.pacing_phase if latest_snapshot else "calm",
                "stagnation_count": (
                    latest_snapshot.stagnation_count if latest_snapshot else 0
                ),
                "tension_level": (
                    latest_snapshot.tension_level if latest_snapshot else 20
                ),
            },
            "pacing_phase": latest_snapshot.pacing_phase if latest_snapshot else "calm",
            "stagnation_count": (
                latest_snapshot.stagnation_count if latest_snapshot else 0
            ),
            "tension_level": latest_snapshot.tension_level if latest_snapshot else 20,
            "active_arcs": active_arcs,
            "relationships": [
                self._serialize_relationship(rel, entity_map)
                for rel in relationships
            ],
            "knowledge_for_present": knowledge_for_present,
            "knowledge": all_knowledge,
            "inventory": [
                self._serialize_inventory_item(item, entity_map)
                for item in inventory_rows
            ],
            "overall_summary_sfw": (
                latest_snapshot.overall_summary_sfw if latest_snapshot else ""
            ),
            "recent_canon_events": [
                {
                    "turn_number": turn.turn_number,
                    "scene_mode": turn.scene_mode,
                    "in_game_time": turn.in_game_time,
                    "location": turn.location,
                    "summary": turn.canon_event_summary,
                }
                for turn in recent_turns
                if turn.canon_event_summary
            ],
            "director_notes": [
                {
                    "id": note.id,
                    "content": note.content,
                    "remaining_turns": note.remaining_turns,
                    "created_turn": note.created_turn,
                }
                for note in director_notes
            ],
        }

    async def _build_snapshot_from_blob(
        self,
        db: AsyncSession,
        session_id: int,
        branch: str,
        latest_snapshot: WorldStateSnapshot,
        blob: Mapping[str, Any],
        *,
        include_intimate: bool = False,
    ) -> dict[str, Any]:
        entity_dicts: list[dict[str, Any]] = []
        entity_name_map: dict[int, str] = {}
        entity_by_id: dict[int, dict[str, Any]] = {}
        for raw in blob.get("entities") or []:
            if not bool(raw.get("is_active", True)):
                continue
            eid = int(raw["id"])
            item = {
                "id": eid,
                "canonical_name": str(raw["canonical_name"]),
                "entity_type": str(raw.get("entity_type") or "character"),
                "aliases": _json_loads(raw.get("aliases_json"), []),
                "tier": str(raw.get("tier") or "supporting"),
                "static_card": _json_loads(raw.get("static_card_json"), {}),
                "dynamic_state": _json_loads(raw.get("dynamic_state_json"), {}),
                "first_seen_turn": int(raw.get("first_seen_turn") or 0),
                "last_seen_turn": int(raw.get("last_seen_turn") or 0),
                "is_active": True,
            }
            if include_intimate:
                item["intimate_profile"] = str(raw.get("intimate_profile") or "")
            entity_dicts.append(item)
            entity_by_id[eid] = item
            entity_name_map[eid] = item["canonical_name"]

        present_ids = _dedupe_ints(
            _json_loads(latest_snapshot.present_entity_ids_json, [])
        )
        present_entities = [
            entity_by_id[eid] for eid in present_ids if eid in entity_by_id
        ]
        present_set = set(present_ids)

        relationships = [
            {
                "id": int(raw.get("id", 0)),
                "source_entity_id": int(raw["source_entity_id"]),
                "target_entity_id": int(raw["target_entity_id"]),
                "source_name": entity_name_map.get(
                    int(raw["source_entity_id"]), str(raw["source_entity_id"])
                ),
                "target_name": entity_name_map.get(
                    int(raw["target_entity_id"]), str(raw["target_entity_id"])
                ),
                "relation_type": str(raw.get("relation_type") or "acquaintance"),
                "affection": int(raw.get("affection", 50)),
                "trust": int(raw.get("trust", 50)),
                "tension": int(raw.get("tension", 20)),
                "power_dynamic": str(raw.get("power_dynamic") or "balanced"),
                "stance_summary": str(raw.get("stance_summary") or ""),
                "last_updated_turn": int(raw.get("last_updated_turn") or 0),
            }
            for raw in blob.get("relationships") or []
        ]

        all_knowledge: list[dict[str, Any]] = []
        knowledge_for_present: list[dict[str, Any]] = []
        for raw in blob.get("knowledge_items") or []:
            if not bool(raw.get("is_active", True)):
                continue
            known_by = _dedupe_ints(_json_loads(raw.get("known_by_json"), []))
            unknown_by = _dedupe_ints(_json_loads(raw.get("unknown_by_json"), []))
            serialized = {
                "id": int(raw.get("id", 0)),
                "fact_key": str(raw["fact_key"]),
                "fact_text": str(raw.get("fact_text") or ""),
                "secret_level": str(raw.get("secret_level") or "public"),
                "known_by": known_by,
                "unknown_by": unknown_by,
                "known_by_names": [
                    entity_name_map[eid] for eid in known_by if eid in entity_name_map
                ],
                "unknown_by_names": [
                    entity_name_map[eid] for eid in unknown_by if eid in entity_name_map
                ],
                "source_turn": int(raw.get("source_turn") or 0),
            }
            all_knowledge.append(serialized)
            if not present_set or (
                set(known_by) & present_set or set(unknown_by) & present_set
            ):
                knowledge_for_present.append(serialized)

        active_arcs = []
        for raw in blob.get("plot_arcs") or []:
            status = str(raw.get("status") or "active")
            if status not in {"active", "dormant"}:
                continue
            involved = _dedupe_ints(_json_loads(raw.get("involved_entities_json"), []))
            active_arcs.append(
                {
                    "id": int(raw.get("id", 0)),
                    "arc_type": str(raw.get("arc_type") or "sub_quest"),
                    "title": str(raw["title"]),
                    "objective": str(raw.get("objective") or ""),
                    "current_stage": str(raw.get("current_stage") or "open"),
                    "status": status,
                    "stakes": str(raw.get("stakes") or ""),
                    "involved_entities": involved,
                    "involved_entity_names": [
                        entity_name_map[eid]
                        for eid in involved
                        if eid in entity_name_map
                    ],
                    "due_trigger": str(raw.get("due_trigger") or ""),
                    "created_turn": int(raw.get("created_turn") or 0),
                    "last_touched_turn": int(raw.get("last_touched_turn") or 0),
                    "evidence_quote": str(raw.get("evidence_quote") or ""),
                }
            )

        inventory = [
            {
                "id": int(raw.get("id", 0)),
                "owner_entity_id": raw.get("owner_entity_id"),
                "owner_name": (
                    entity_name_map.get(int(raw["owner_entity_id"]))
                    if raw.get("owner_entity_id") is not None
                    else None
                ),
                "item_key": str(raw["item_key"]),
                "name": str(raw["name"]),
                "category": str(raw.get("category") or "item"),
                "quantity": float(raw.get("quantity", 1.0)),
                "unit": str(raw.get("unit") or ""),
                "description": str(raw.get("description") or ""),
                "last_updated_turn": int(raw.get("last_updated_turn") or 0),
            }
            for raw in blob.get("inventory_items") or []
        ]

        director_notes = [
            {
                "id": int(raw.get("id", 0)),
                "content": str(raw.get("content") or ""),
                "remaining_turns": int(raw.get("remaining_turns", 3)),
                "created_turn": int(raw.get("created_turn") or 0),
            }
            for raw in blob.get("director_notes") or []
            if bool(raw.get("active", True)) and int(raw.get("remaining_turns", 0)) > 0
        ]

        recent_turns = (
            await db.execute(
                select(StoryTurn)
                .where(
                    StoryTurn.session_id == session_id,
                    StoryTurn.branch == branch,
                )
                .order_by(StoryTurn.turn_number.desc())
                .limit(10)
            )
        ).scalars().all()
        recent_turns = list(reversed(recent_turns))

        return {
            "session_id": session_id,
            "branch": branch,
            "turn_number": latest_snapshot.turn_number,
            "in_game_time": latest_snapshot.in_game_time,
            "location": latest_snapshot.location,
            "present_entity_ids": present_ids,
            "present_entities": present_entities,
            "entities": entity_dicts,
            "pacing": {
                "phase": latest_snapshot.pacing_phase,
                "stagnation_count": latest_snapshot.stagnation_count,
                "tension_level": latest_snapshot.tension_level,
            },
            "pacing_phase": latest_snapshot.pacing_phase,
            "stagnation_count": latest_snapshot.stagnation_count,
            "tension_level": latest_snapshot.tension_level,
            "active_arcs": active_arcs,
            "relationships": relationships,
            "knowledge_for_present": knowledge_for_present,
            "knowledge": all_knowledge,
            "inventory": inventory,
            "overall_summary_sfw": latest_snapshot.overall_summary_sfw,
            "recent_canon_events": [
                {
                    "turn_number": turn.turn_number,
                    "scene_mode": turn.scene_mode,
                    "in_game_time": turn.in_game_time,
                    "location": turn.location,
                    "summary": turn.canon_event_summary,
                }
                for turn in recent_turns
                if turn.canon_event_summary
            ],
            "director_notes": director_notes,
        }

    async def apply_state_delta(
        self,
        db: AsyncSession,
        session_id: int,
        turn_number: int,
        delta_dict: Mapping[str, Any],
        branch: str = "main",
    ) -> WorldStateSnapshot:
        delta = dict(delta_dict or {})
        previous_snapshot = (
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

        for entity_payload in delta.get("entities") or delta.get("entity_updates") or []:
            if not isinstance(entity_payload, Mapping):
                continue
            name = (
                entity_payload.get("canonical_name")
                or entity_payload.get("name")
                or ""
            )
            if not str(name).strip():
                continue
            await self.upsert_entity(
                db,
                session_id,
                str(name),
                entity_type=entity_payload.get("entity_type"),
                aliases=entity_payload.get("aliases"),
                tier=entity_payload.get("tier"),
                static_card=entity_payload.get("static_card"),
                dynamic_state=entity_payload.get("dynamic_state"),
                intimate_profile=entity_payload.get("intimate_profile"),
                turn_number=turn_number,
                is_active=entity_payload.get("is_active"),
            )

        for rel_payload in (
            delta.get("relationships") or delta.get("relationship_deltas") or []
        ):
            if not isinstance(rel_payload, Mapping):
                continue
            source_ref = (
                rel_payload.get("source_entity_id")
                or rel_payload.get("source")
                or rel_payload.get("source_name")
            )
            target_ref = (
                rel_payload.get("target_entity_id")
                or rel_payload.get("target")
                or rel_payload.get("target_name")
            )
            source_id = await self._resolve_or_create_entity_id(
                db, session_id, source_ref, turn_number
            )
            target_id = await self._resolve_or_create_entity_id(
                db, session_id, target_ref, turn_number
            )
            if source_id is None or target_id is None or source_id == target_id:
                continue

            rel = (
                await db.execute(
                    select(StoryRelationship).where(
                        StoryRelationship.session_id == session_id,
                        StoryRelationship.source_entity_id == source_id,
                        StoryRelationship.target_entity_id == target_id,
                    )
                )
            ).scalar_one_or_none()
            if rel is None:
                rel = StoryRelationship(
                    session_id=session_id,
                    source_entity_id=source_id,
                    target_entity_id=target_id,
                    relation_type=str(rel_payload.get("relation_type") or "acquaintance"),
                    affection=50,
                    trust=50,
                    tension=20,
                    power_dynamic=str(rel_payload.get("power_dynamic") or "balanced"),
                    stance_summary=str(rel_payload.get("stance_summary") or ""),
                    last_updated_turn=turn_number,
                )
                db.add(rel)

            if rel_payload.get("relation_type"):
                rel.relation_type = str(rel_payload["relation_type"])
            if rel_payload.get("power_dynamic"):
                rel.power_dynamic = str(rel_payload["power_dynamic"])
            if "stance_summary" in rel_payload and rel_payload["stance_summary"] is not None:
                rel.stance_summary = str(rel_payload["stance_summary"])

            if "affection" in rel_payload and rel_payload["affection"] is not None:
                rel.affection = _clamp_int(rel_payload["affection"], 0, 100, rel.affection)
            elif "affection_delta" in rel_payload and rel_payload["affection_delta"] is not None:
                rel.affection = _clamp_int(
                    rel.affection + float(rel_payload["affection_delta"]),
                    0,
                    100,
                    rel.affection,
                )

            if "trust" in rel_payload and rel_payload["trust"] is not None:
                rel.trust = _clamp_int(rel_payload["trust"], 0, 100, rel.trust)
            elif "trust_delta" in rel_payload and rel_payload["trust_delta"] is not None:
                rel.trust = _clamp_int(
                    rel.trust + float(rel_payload["trust_delta"]),
                    0,
                    100,
                    rel.trust,
                )

            if "tension" in rel_payload and rel_payload["tension"] is not None:
                rel.tension = _clamp_int(rel_payload["tension"], 0, 100, rel.tension)
            elif "tension_delta" in rel_payload and rel_payload["tension_delta"] is not None:
                rel.tension = _clamp_int(
                    rel.tension + float(rel_payload["tension_delta"]),
                    0,
                    100,
                    rel.tension,
                )

            rel.last_updated_turn = turn_number

        for fact_payload in (
            delta.get("knowledge") or delta.get("knowledge_updates") or []
        ):
            if not isinstance(fact_payload, Mapping):
                continue
            fact_key = str(fact_payload.get("fact_key") or "").strip()
            if not fact_key:
                continue
            fact = (
                await db.execute(
                    select(KnowledgeItem).where(
                        KnowledgeItem.session_id == session_id,
                        KnowledgeItem.fact_key == fact_key,
                    )
                )
            ).scalar_one_or_none()
            if fact is None:
                fact = KnowledgeItem(
                    session_id=session_id,
                    fact_key=fact_key,
                    fact_text=str(fact_payload.get("fact_text") or ""),
                    secret_level=str(fact_payload.get("secret_level") or "public"),
                    known_by_json="[]",
                    unknown_by_json="[]",
                    source_turn=int(fact_payload.get("source_turn") or turn_number),
                    is_active=bool(fact_payload.get("is_active", True)),
                )
                db.add(fact)
                await db.flush()
            else:
                if fact_payload.get("fact_text"):
                    fact.fact_text = str(fact_payload["fact_text"])
                if fact_payload.get("secret_level"):
                    fact.secret_level = str(fact_payload["secret_level"])
                if "is_active" in fact_payload:
                    fact.is_active = bool(fact_payload["is_active"])

            known_ids = _dedupe_ints(_json_loads(fact.known_by_json, []))
            unknown_ids = _dedupe_ints(_json_loads(fact.unknown_by_json, []))

            if "known_by" in fact_payload and fact_payload["known_by"] is not None:
                resolved_known: list[int] = []
                for ref in fact_payload["known_by"]:
                    eid = await self._resolve_or_create_entity_id(
                        db, session_id, ref, turn_number
                    )
                    if eid is not None:
                        resolved_known.append(eid)
                known_ids = _dedupe_ints(resolved_known)

            if "unknown_by" in fact_payload and fact_payload["unknown_by"] is not None:
                resolved_unknown: list[int] = []
                for ref in fact_payload["unknown_by"]:
                    eid = await self._resolve_or_create_entity_id(
                        db, session_id, ref, turn_number
                    )
                    if eid is not None:
                        resolved_unknown.append(eid)
                unknown_ids = _dedupe_ints(resolved_unknown)

            for ref in fact_payload.get("add_known_by") or fact_payload.get("revealed_to") or []:
                eid = await self._resolve_or_create_entity_id(
                    db, session_id, ref, turn_number
                )
                if eid is not None:
                    known_ids = _dedupe_ints([*known_ids, eid])
                    unknown_ids = [uid for uid in unknown_ids if uid != eid]

            for ref in fact_payload.get("add_unknown_by") or []:
                eid = await self._resolve_or_create_entity_id(
                    db, session_id, ref, turn_number
                )
                if eid is not None and eid not in known_ids:
                    unknown_ids = _dedupe_ints([*unknown_ids, eid])

            unknown_ids = [uid for uid in unknown_ids if uid not in known_ids]
            fact.known_by_json = _json_dumps(known_ids)
            fact.unknown_by_json = _json_dumps(unknown_ids)
            await db.flush()
            await self._index_knowledge(db, fact)

        for arc_payload in delta.get("plot_arcs") or delta.get("arc_updates") or []:
            if not isinstance(arc_payload, Mapping):
                continue
            title = str(arc_payload.get("title") or "").strip()
            arc_id = arc_payload.get("id")
            arc: PlotArc | None = None
            if arc_id is not None:
                candidate = await db.get(PlotArc, int(arc_id))
                if candidate is not None and candidate.session_id == session_id:
                    arc = candidate
            if arc is None and title:
                arc = (
                    await db.execute(
                        select(PlotArc).where(
                            PlotArc.session_id == session_id,
                            PlotArc.title == title,
                        )
                    )
                ).scalar_one_or_none()

            involved_ids: list[int] | None = None
            if "involved_entities" in arc_payload and arc_payload["involved_entities"] is not None:
                resolved_involved: list[int] = []
                for ref in arc_payload["involved_entities"]:
                    eid = await self._resolve_or_create_entity_id(
                        db, session_id, ref, turn_number
                    )
                    if eid is not None:
                        resolved_involved.append(eid)
                involved_ids = _dedupe_ints(resolved_involved)

            if arc is None:
                if not title:
                    continue
                arc = PlotArc(
                    session_id=session_id,
                    arc_type=str(arc_payload.get("arc_type") or "sub_quest"),
                    title=title,
                    objective=str(arc_payload.get("objective") or ""),
                    current_stage=str(arc_payload.get("current_stage") or "open"),
                    status=str(arc_payload.get("status") or "active"),
                    stakes=str(arc_payload.get("stakes") or ""),
                    involved_entities_json=_json_dumps(involved_ids or []),
                    due_trigger=str(arc_payload.get("due_trigger") or ""),
                    created_turn=int(arc_payload.get("created_turn") or turn_number),
                    last_touched_turn=turn_number,
                    evidence_quote=str(arc_payload.get("evidence_quote") or ""),
                )
                db.add(arc)
                await db.flush()
            else:
                if arc_payload.get("arc_type"):
                    arc.arc_type = str(arc_payload["arc_type"])
                if arc_payload.get("objective"):
                    arc.objective = str(arc_payload["objective"])
                if arc_payload.get("current_stage"):
                    arc.current_stage = str(arc_payload["current_stage"])
                if arc_payload.get("status"):
                    arc.status = str(arc_payload["status"])
                if arc_payload.get("stakes"):
                    arc.stakes = str(arc_payload["stakes"])
                if involved_ids is not None:
                    arc.involved_entities_json = _json_dumps(involved_ids)
                if "due_trigger" in arc_payload and arc_payload["due_trigger"] is not None:
                    arc.due_trigger = str(arc_payload["due_trigger"])
                if arc_payload.get("evidence_quote"):
                    arc.evidence_quote = str(arc_payload["evidence_quote"])
                arc.last_touched_turn = turn_number
                await db.flush()
            await self._index_arc(db, arc)

        for item_payload in (
            delta.get("inventory") or delta.get("inventory_deltas") or []
        ):
            if not isinstance(item_payload, Mapping):
                continue
            item_name = str(
                item_payload.get("name") or item_payload.get("item_key") or ""
            ).strip()
            item_key = _normalize_item_key(
                item_payload.get("item_key"),
                item_name,
            )
            if not item_key:
                continue

            owner_id: int | None = None
            if "owner_entity_id" in item_payload and item_payload["owner_entity_id"] is not None:
                owner_id = await self._resolve_or_create_entity_id(
                    db, session_id, item_payload["owner_entity_id"], turn_number
                )
            elif item_payload.get("owner"):
                owner_id = await self._resolve_or_create_entity_id(
                    db, session_id, item_payload["owner"], turn_number
                )

            item = (
                await db.execute(
                    select(InventoryItem).where(
                        InventoryItem.session_id == session_id,
                        InventoryItem.item_key == item_key,
                    )
                )
            ).scalar_one_or_none()
            allow_negative = bool(item_payload.get("allow_negative", False))
            if item is None:
                initial_qty = 0.0
                if "quantity" in item_payload and item_payload["quantity"] is not None:
                    initial_qty = float(item_payload["quantity"])
                elif "quantity_delta" in item_payload and item_payload["quantity_delta"] is not None:
                    initial_qty = float(item_payload["quantity_delta"])
                elif "delta" in item_payload and item_payload["delta"] is not None:
                    initial_qty = float(item_payload["delta"])
                else:
                    initial_qty = 1.0
                if not allow_negative:
                    initial_qty = max(0.0, initial_qty)
                item = InventoryItem(
                    session_id=session_id,
                    owner_entity_id=owner_id,
                    item_key=item_key,
                    name=item_name or item_key,
                    category=str(item_payload.get("category") or "item"),
                    quantity=initial_qty,
                    unit=str(item_payload.get("unit") or ""),
                    description=str(item_payload.get("description") or ""),
                    last_updated_turn=turn_number,
                )
                db.add(item)
            else:
                if item_name:
                    item.name = item_name
                if item_payload.get("category"):
                    item.category = str(item_payload["category"])
                if "unit" in item_payload and item_payload["unit"] is not None:
                    item.unit = str(item_payload["unit"])
                if "description" in item_payload and item_payload["description"] is not None:
                    item.description = str(item_payload["description"])
                if owner_id is not None:
                    item.owner_entity_id = owner_id

                if "quantity" in item_payload and item_payload["quantity"] is not None:
                    new_qty = float(item_payload["quantity"])
                elif "quantity_delta" in item_payload and item_payload["quantity_delta"] is not None:
                    new_qty = float(item.quantity) + float(item_payload["quantity_delta"])
                elif "delta" in item_payload and item_payload["delta"] is not None:
                    new_qty = float(item.quantity) + float(item_payload["delta"])
                else:
                    new_qty = float(item.quantity)
                if not allow_negative:
                    new_qty = max(0.0, new_qty)
                item.quantity = new_qty
                item.last_updated_turn = turn_number

        for note_payload in delta.get("director_notes") or []:
            if isinstance(note_payload, str) and note_payload.strip():
                db.add(
                    DirectorNote(
                        session_id=session_id,
                        content=note_payload.strip(),
                        remaining_turns=3,
                        created_turn=turn_number,
                        active=True,
                    )
                )
            elif isinstance(note_payload, Mapping) and str(note_payload.get("content") or "").strip():
                db.add(
                    DirectorNote(
                        session_id=session_id,
                        content=str(note_payload["content"]).strip(),
                        remaining_turns=max(1, int(note_payload.get("remaining_turns", 3))),
                        created_turn=turn_number,
                        active=bool(note_payload.get("active", True)),
                    )
                )

        if delta.get("tick_director_notes", False):
            active_notes = (
                await db.execute(
                    select(DirectorNote).where(
                        DirectorNote.session_id == session_id,
                        DirectorNote.active == True,  # noqa: E712
                    )
                )
            ).scalars().all()
            for note in active_notes:
                if note.created_turn == turn_number:
                    continue
                note.remaining_turns = max(0, note.remaining_turns - 1)
                if note.remaining_turns <= 0:
                    note.active = False

        scene = delta.get("scene") if isinstance(delta.get("scene"), Mapping) else {}
        in_game_time = str(
            delta.get("in_game_time")
            or scene.get("in_game_time")
            or (previous_snapshot.in_game_time if previous_snapshot else "")
        )
        location = str(
            delta.get("location")
            or scene.get("location")
            or (previous_snapshot.location if previous_snapshot else "")
        )

        present_refs = (
            delta.get("present_entities")
            if "present_entities" in delta
            else delta.get("present_entity_ids")
            if "present_entity_ids" in delta
            else scene.get("present_entities")
            if "present_entities" in scene
            else scene.get("present_entity_ids")
        )
        if present_refs is not None:
            present_ids: list[int] = []
            for ref in present_refs:
                eid = await self._resolve_or_create_entity_id(
                    db, session_id, ref, turn_number
                )
                if eid is not None:
                    present_ids.append(eid)
            present_ids = _dedupe_ints(present_ids)
        elif previous_snapshot is not None:
            present_ids = _dedupe_ints(
                _json_loads(previous_snapshot.present_entity_ids_json, [])
            )
        else:
            present_ids = []

        pacing_payload = delta.get("pacing") if isinstance(delta.get("pacing"), Mapping) else {}
        pacing_phase = str(
            delta.get("pacing_phase")
            or pacing_payload.get("phase")
            or (previous_snapshot.pacing_phase if previous_snapshot else "calm")
        ).strip().lower()
        if pacing_phase not in _PACING_PHASES:
            pacing_phase = "calm"

        if "stagnation_count" in delta and delta["stagnation_count"] is not None:
            stagnation_count = max(0, int(delta["stagnation_count"]))
        elif "stagnation_count" in pacing_payload and pacing_payload["stagnation_count"] is not None:
            stagnation_count = max(0, int(pacing_payload["stagnation_count"]))
        elif "stagnation_delta" in delta and delta["stagnation_delta"] is not None:
            base_stag = previous_snapshot.stagnation_count if previous_snapshot else 0
            stagnation_count = max(0, base_stag + int(delta["stagnation_delta"]))
        elif delta.get("reset_stagnation"):
            stagnation_count = 0
        else:
            stagnation_count = (
                previous_snapshot.stagnation_count if previous_snapshot else 0
            )

        if "tension_level" in delta and delta["tension_level"] is not None:
            tension_level = _clamp_int(delta["tension_level"], 0, 100, 20)
        elif "tension_level" in pacing_payload and pacing_payload["tension_level"] is not None:
            tension_level = _clamp_int(pacing_payload["tension_level"], 0, 100, 20)
        elif "tension_delta" in delta and delta["tension_delta"] is not None:
            base_tension = previous_snapshot.tension_level if previous_snapshot else 20
            tension_level = _clamp_int(
                base_tension + float(delta["tension_delta"]), 0, 100, base_tension
            )
        else:
            tension_level = previous_snapshot.tension_level if previous_snapshot else 20

        overall_summary_sfw = str(
            delta.get("overall_summary_sfw")
            if delta.get("overall_summary_sfw") is not None
            else (previous_snapshot.overall_summary_sfw if previous_snapshot else "")
        )

        await db.flush()
        state_blob = await self._capture_state_blob(db, session_id)

        existing_snapshot = (
            await db.execute(
                select(WorldStateSnapshot).where(
                    WorldStateSnapshot.session_id == session_id,
                    WorldStateSnapshot.branch == branch,
                    WorldStateSnapshot.turn_number == turn_number,
                    WorldStateSnapshot.label.is_(None),
                )
            )
        ).scalar_one_or_none()

        if existing_snapshot is not None:
            snapshot = existing_snapshot
            snapshot.in_game_time = in_game_time
            snapshot.location = location
            snapshot.present_entity_ids_json = _json_dumps(present_ids)
            snapshot.pacing_phase = pacing_phase
            snapshot.stagnation_count = stagnation_count
            snapshot.tension_level = tension_level
            snapshot.overall_summary_sfw = overall_summary_sfw
            snapshot.state_blob_json = _json_dumps(state_blob)
        else:
            snapshot = WorldStateSnapshot(
                session_id=session_id,
                branch=branch,
                turn_number=turn_number,
                label=None,
                in_game_time=in_game_time,
                location=location,
                present_entity_ids_json=_json_dumps(present_ids),
                pacing_phase=pacing_phase,
                stagnation_count=stagnation_count,
                tension_level=tension_level,
                overall_summary_sfw=overall_summary_sfw,
                state_blob_json=_json_dumps(state_blob),
            )
            db.add(snapshot)

        await db.flush()
        return snapshot

    async def record_turn(
        self,
        db: AsyncSession,
        session_id: int,
        turn_number: int,
        *,
        branch: str = "main",
        user_raw: str = "",
        assistant_raw: str = "",
        canon_event_summary: str = "",
        scene_mode: str = "plot",
        content_rating: str = "sfw",
        in_game_time: str = "",
        location: str = "",
        present_entity_ids: Sequence[int] | None = None,
        plan_json: Mapping[str, Any] | str | None = None,
        delta_json: Mapping[str, Any] | str | None = None,
        action_suggestions: Sequence[Any] | str | None = None,
        writer_model: str = "",
        director_model: str = "",
        msg_type: str = "ic",
    ) -> StoryTurn:
        present_serialized = _json_dumps(_dedupe_ints(present_entity_ids or []))
        plan_serialized = (
            plan_json if isinstance(plan_json, str) else _json_dumps(dict(plan_json or {}))
        )
        delta_serialized = (
            delta_json
            if isinstance(delta_json, str)
            else _json_dumps(dict(delta_json or {}))
        )
        suggestions_serialized = (
            action_suggestions
            if isinstance(action_suggestions, str)
            else _json_dumps(list(action_suggestions or []))
        )

        existing = (
            await db.execute(
                select(StoryTurn).where(
                    StoryTurn.session_id == session_id,
                    StoryTurn.branch == branch,
                    StoryTurn.turn_number == turn_number,
                )
            )
        ).scalar_one_or_none()

        if existing is None:
            turn = StoryTurn(
                session_id=session_id,
                branch=branch,
                turn_number=turn_number,
                user_raw=user_raw,
                assistant_raw=assistant_raw,
                canon_event_summary=canon_event_summary,
                scene_mode=scene_mode,
                content_rating=content_rating,
                in_game_time=in_game_time,
                location=location,
                present_entity_ids=present_serialized,
                plan_json=plan_serialized,
                delta_json=delta_serialized,
                action_suggestions=suggestions_serialized,
                writer_model=writer_model,
                director_model=director_model,
                msg_type=msg_type,
            )
            db.add(turn)
        else:
            turn = existing
            turn.user_raw = user_raw
            turn.assistant_raw = assistant_raw
            turn.canon_event_summary = canon_event_summary
            turn.scene_mode = scene_mode
            turn.content_rating = content_rating
            turn.in_game_time = in_game_time
            turn.location = location
            turn.present_entity_ids = present_serialized
            turn.plan_json = plan_serialized
            turn.delta_json = delta_serialized
            turn.action_suggestions = suggestions_serialized
            turn.writer_model = writer_model
            turn.director_model = director_model
            turn.msg_type = msg_type

        await db.flush()
        await self._index_turn(db, turn)
        return turn

    async def search_canon(
        self,
        db: AsyncSession,
        session_id: int,
        query: str,
        limit: int = 5,
        doc_types: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        cleaned_query = str(query or "").strip()
        if not cleaned_query or limit <= 0:
            return []

        allowed_types = (
            [str(doc_type).strip() for doc_type in doc_types if str(doc_type).strip()]
            if doc_types
            else None
        )

        results: list[dict[str, Any]] = []
        fts_query = _build_fts_query(cleaned_query)
        if fts_query:
            try:
                params: dict[str, Any] = {
                    "session_id": session_id,
                    "query": fts_query,
                    "limit": int(limit),
                }
                type_clause = ""
                if allowed_types:
                    placeholders = ", ".join(
                        f":doc_type_{index}" for index in range(len(allowed_types))
                    )
                    type_clause = f" AND doc_type IN ({placeholders})"
                    for index, doc_type in enumerate(allowed_types):
                        params[f"doc_type_{index}"] = doc_type

                rows = (
                    await db.execute(
                        text(
                            "SELECT doc_type, ref_id, title, body, bm25(story_search_fts) AS rank "
                            "FROM story_search_fts "
                            "WHERE session_id = :session_id"
                            f"{type_clause} "
                            "AND story_search_fts MATCH :query "
                            "ORDER BY rank ASC "
                            "LIMIT :limit"
                        ),
                        params,
                    )
                ).fetchall()
                for row in rows:
                    doc_type = str(row[0])
                    ref_id = int(row[1])
                    hydrated = await self._hydrate_search_hit(
                        db,
                        session_id,
                        doc_type,
                        ref_id,
                        fallback_title=str(row[2] or ""),
                        fallback_body=str(row[3] or ""),
                    )
                    if hydrated is not None:
                        results.append(
                            {
                                **hydrated,
                                "score": float(row[4]),
                                "source": "fts5",
                            }
                        )
            except OperationalError as exc:
                logger.debug("FTS5 query failed; falling back to LIKE search: %s", exc)

        if results:
            return results[:limit]

        return await self._fallback_like_search(
            db, session_id, cleaned_query, limit, allowed_types
        )

    async def rollback_to_turn(
        self,
        db: AsyncSession,
        session_id: int,
        target_turn: int,
        branch: str = "main",
    ) -> WorldStateSnapshot | None:
        snapshot = (
            await db.execute(
                select(WorldStateSnapshot)
                .where(
                    WorldStateSnapshot.session_id == session_id,
                    WorldStateSnapshot.branch == branch,
                    WorldStateSnapshot.turn_number <= target_turn,
                )
                .order_by(
                    WorldStateSnapshot.turn_number.desc(),
                    WorldStateSnapshot.id.desc(),
                )
                .limit(1)
            )
        ).scalar_one_or_none()

        deleted_turn_ids = (
            await db.execute(
                select(StoryTurn.id).where(
                    StoryTurn.session_id == session_id,
                    StoryTurn.branch == branch,
                    StoryTurn.turn_number > target_turn,
                )
            )
        ).scalars().all()
        for turn_id in deleted_turn_ids:
            await self._delete_fts_doc(db, session_id, "turn", int(turn_id))

        deleted_episode_ids = (
            await db.execute(
                select(StoryEpisode.id).where(
                    StoryEpisode.session_id == session_id,
                    StoryEpisode.branch == branch,
                    StoryEpisode.end_turn > target_turn,
                )
            )
        ).scalars().all()
        for episode_id in deleted_episode_ids:
            await self._delete_fts_doc(db, session_id, "episode", int(episode_id))

        await db.execute(
            delete(StoryTurn).where(
                StoryTurn.session_id == session_id,
                StoryTurn.branch == branch,
                StoryTurn.turn_number > target_turn,
            )
        )
        await db.execute(
            delete(StoryEpisode).where(
                StoryEpisode.session_id == session_id,
                StoryEpisode.branch == branch,
                StoryEpisode.end_turn > target_turn,
            )
        )
        await db.execute(
            delete(WorldStateSnapshot).where(
                WorldStateSnapshot.session_id == session_id,
                WorldStateSnapshot.branch == branch,
                WorldStateSnapshot.turn_number > target_turn,
            )
        )

        if snapshot is not None:
            blob = _json_loads(snapshot.state_blob_json, {})
            await self._restore_state_blob(db, session_id, blob)
        else:
            await self._restore_state_blob(db, session_id, {})

        await db.flush()
        return snapshot

    async def save_checkpoint(
        self,
        db: AsyncSession,
        session_id: int,
        label: str,
        branch: str = "main",
    ) -> WorldStateSnapshot:
        cleaned_label = str(label or "").strip()
        if not cleaned_label:
            raise ValueError("checkpoint label cannot be empty")

        latest = (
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

        latest_turn = (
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

        turn_number = (
            latest.turn_number
            if latest is not None
            else int(latest_turn or 0)
        )
        state_blob = await self._capture_state_blob(db, session_id)

        existing_label = (
            await db.execute(
                select(WorldStateSnapshot).where(
                    WorldStateSnapshot.session_id == session_id,
                    WorldStateSnapshot.label == cleaned_label,
                )
            )
        ).scalar_one_or_none()

        if existing_label is not None:
            checkpoint = existing_label
            checkpoint.branch = branch
            checkpoint.turn_number = turn_number
            checkpoint.in_game_time = latest.in_game_time if latest else ""
            checkpoint.location = latest.location if latest else ""
            checkpoint.present_entity_ids_json = (
                latest.present_entity_ids_json if latest else "[]"
            )
            checkpoint.pacing_phase = latest.pacing_phase if latest else "calm"
            checkpoint.stagnation_count = latest.stagnation_count if latest else 0
            checkpoint.tension_level = latest.tension_level if latest else 20
            checkpoint.overall_summary_sfw = (
                latest.overall_summary_sfw if latest else ""
            )
            checkpoint.state_blob_json = _json_dumps(state_blob)
        else:
            checkpoint = WorldStateSnapshot(
                session_id=session_id,
                branch=branch,
                turn_number=turn_number,
                label=cleaned_label,
                in_game_time=latest.in_game_time if latest else "",
                location=latest.location if latest else "",
                present_entity_ids_json=(
                    latest.present_entity_ids_json if latest else "[]"
                ),
                pacing_phase=latest.pacing_phase if latest else "calm",
                stagnation_count=latest.stagnation_count if latest else 0,
                tension_level=latest.tension_level if latest else 20,
                overall_summary_sfw=(
                    latest.overall_summary_sfw if latest else ""
                ),
                state_blob_json=_json_dumps(state_blob),
            )
            db.add(checkpoint)

        await db.flush()
        return checkpoint

    async def load_checkpoint(
        self,
        db: AsyncSession,
        session_id: int,
        label: str,
    ) -> WorldStateSnapshot:
        cleaned_label = str(label or "").strip()
        checkpoint = (
            await db.execute(
                select(WorldStateSnapshot)
                .where(
                    WorldStateSnapshot.session_id == session_id,
                    WorldStateSnapshot.label == cleaned_label,
                )
                .order_by(WorldStateSnapshot.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if checkpoint is None:
            raise ValueError(f"checkpoint '{cleaned_label}' not found")

        await self.rollback_to_turn(
            db,
            session_id,
            checkpoint.turn_number,
            branch=checkpoint.branch,
        )
        blob = _json_loads(checkpoint.state_blob_json, {})
        await self._restore_state_blob(db, session_id, blob)

        session_row = await db.get(Session, session_id)
        if session_row is not None:
            session_row.current_branch = checkpoint.branch

        await db.flush()
        return checkpoint

    async def create_branch(
        self,
        db: AsyncSession,
        session_id: int,
        new_branch: str,
        from_label_or_turn: str | int | None = None,
    ) -> WorldStateSnapshot:
        cleaned_branch = str(new_branch or "").strip()
        if not cleaned_branch:
            raise ValueError("new_branch cannot be empty")

        session_row = await db.get(Session, session_id)
        source_branch = (
            session_row.current_branch
            if session_row is not None and session_row.current_branch
            else "main"
        )

        source_snapshot: WorldStateSnapshot | None = None
        if isinstance(from_label_or_turn, int) and not isinstance(
            from_label_or_turn, bool
        ):
            source_snapshot = (
                await db.execute(
                    select(WorldStateSnapshot)
                    .where(
                        WorldStateSnapshot.session_id == session_id,
                        WorldStateSnapshot.branch == source_branch,
                        WorldStateSnapshot.turn_number <= from_label_or_turn,
                    )
                    .order_by(
                        WorldStateSnapshot.turn_number.desc(),
                        WorldStateSnapshot.id.desc(),
                    )
                    .limit(1)
                )
            ).scalar_one_or_none()
            target_turn = from_label_or_turn
        elif isinstance(from_label_or_turn, str) and from_label_or_turn.strip():
            ref = from_label_or_turn.strip()
            source_snapshot = (
                await db.execute(
                    select(WorldStateSnapshot)
                    .where(
                        WorldStateSnapshot.session_id == session_id,
                        WorldStateSnapshot.label == ref,
                    )
                    .order_by(WorldStateSnapshot.id.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            if source_snapshot is None and ref.isdigit():
                turn_val = int(ref)
                source_snapshot = (
                    await db.execute(
                        select(WorldStateSnapshot)
                        .where(
                            WorldStateSnapshot.session_id == session_id,
                            WorldStateSnapshot.branch == source_branch,
                            WorldStateSnapshot.turn_number <= turn_val,
                        )
                        .order_by(
                            WorldStateSnapshot.turn_number.desc(),
                            WorldStateSnapshot.id.desc(),
                        )
                        .limit(1)
                    )
                ).scalar_one_or_none()
                target_turn = turn_val
            elif source_snapshot is not None:
                source_branch = source_snapshot.branch
                target_turn = source_snapshot.turn_number
            else:
                raise ValueError(f"branch source '{ref}' not found")
        else:
            source_snapshot = (
                await db.execute(
                    select(WorldStateSnapshot)
                    .where(
                        WorldStateSnapshot.session_id == session_id,
                        WorldStateSnapshot.branch == source_branch,
                    )
                    .order_by(
                        WorldStateSnapshot.turn_number.desc(),
                        WorldStateSnapshot.id.desc(),
                    )
                    .limit(1)
                )
            ).scalar_one_or_none()
            target_turn = source_snapshot.turn_number if source_snapshot else 0

        existing_branch_turns = (
            await db.execute(
                select(StoryTurn.id)
                .where(
                    StoryTurn.session_id == session_id,
                    StoryTurn.branch == cleaned_branch,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        existing_branch_snaps = (
            await db.execute(
                select(WorldStateSnapshot.id)
                .where(
                    WorldStateSnapshot.session_id == session_id,
                    WorldStateSnapshot.branch == cleaned_branch,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if existing_branch_turns is not None or existing_branch_snaps is not None:
            raise ValueError(f"branch '{cleaned_branch}' already exists")

        source_turns = (
            await db.execute(
                select(StoryTurn)
                .where(
                    StoryTurn.session_id == session_id,
                    StoryTurn.branch == source_branch,
                    StoryTurn.turn_number <= target_turn,
                )
                .order_by(StoryTurn.turn_number.asc())
            )
        ).scalars().all()
        for turn in source_turns:
            cloned_turn = StoryTurn(
                session_id=session_id,
                branch=cleaned_branch,
                turn_number=turn.turn_number,
                user_raw=turn.user_raw,
                assistant_raw=turn.assistant_raw,
                canon_event_summary=turn.canon_event_summary,
                scene_mode=turn.scene_mode,
                content_rating=turn.content_rating,
                in_game_time=turn.in_game_time,
                location=turn.location,
                present_entity_ids=turn.present_entity_ids,
                plan_json=turn.plan_json,
                delta_json=turn.delta_json,
                action_suggestions=turn.action_suggestions,
                writer_model=turn.writer_model,
                director_model=turn.director_model,
                msg_type=turn.msg_type,
            )
            db.add(cloned_turn)
            await db.flush()
            await self._index_turn(db, cloned_turn)

        source_episodes = (
            await db.execute(
                select(StoryEpisode)
                .where(
                    StoryEpisode.session_id == session_id,
                    StoryEpisode.branch == source_branch,
                    StoryEpisode.end_turn <= target_turn,
                )
                .order_by(StoryEpisode.episode_number.asc())
            )
        ).scalars().all()
        for episode in source_episodes:
            cloned_episode = StoryEpisode(
                session_id=session_id,
                branch=cleaned_branch,
                episode_number=episode.episode_number,
                start_turn=episode.start_turn,
                end_turn=episode.end_turn,
                title=episode.title,
                summary_sfw=episode.summary_sfw,
                state_changes=episode.state_changes,
                foreshadowing=episode.foreshadowing,
                entities_json=episode.entities_json,
            )
            db.add(cloned_episode)
            await db.flush()
            await self._index_episode(db, cloned_episode)

        blob = (
            _json_loads(source_snapshot.state_blob_json, {})
            if source_snapshot is not None
            else await self._capture_state_blob(db, session_id)
        )
        branch_snapshot = WorldStateSnapshot(
            session_id=session_id,
            branch=cleaned_branch,
            turn_number=target_turn,
            label=None,
            in_game_time=source_snapshot.in_game_time if source_snapshot else "",
            location=source_snapshot.location if source_snapshot else "",
            present_entity_ids_json=(
                source_snapshot.present_entity_ids_json if source_snapshot else "[]"
            ),
            pacing_phase=source_snapshot.pacing_phase if source_snapshot else "calm",
            stagnation_count=(
                source_snapshot.stagnation_count if source_snapshot else 0
            ),
            tension_level=source_snapshot.tension_level if source_snapshot else 20,
            overall_summary_sfw=(
                source_snapshot.overall_summary_sfw if source_snapshot else ""
            ),
            state_blob_json=_json_dumps(blob),
        )
        db.add(branch_snapshot)
        await self._restore_state_blob(db, session_id, blob)

        if session_row is not None:
            session_row.current_branch = cleaned_branch

        await db.flush()
        return branch_snapshot

    async def render_hud(
        self,
        db: AsyncSession,
        session_id: int,
        branch: str = "main",
    ) -> str:
        world = await self.get_world_snapshot(db, session_id, branch=branch)
        pacing_labels = {
            "calm": "平稳",
            "rising": "升温",
            "climax": "高潮",
            "aftermath": "余波",
        }
        phase_cn = pacing_labels.get(world["pacing_phase"], world["pacing_phase"])

        lines = [
            f"### 世界状态 HUD（分支：{world['branch']} · 第 {world['turn_number']} 回合）",
            f"- **时间**：{world['in_game_time'] or '未知'}",
            f"- **地点**：{world['location'] or '未知'}",
            f"- **节奏**：{phase_cn}（紧张度 {world['tension_level']}/100 · 停滞 {world['stagnation_count']} 回合）",
        ]

        lines.append("\n**在场角色**")
        if world["present_entities"]:
            for entity in world["present_entities"]:
                dynamic = entity.get("dynamic_state") or {}
                details: list[str] = []
                if dynamic.get("mood"):
                    details.append(f"心情：{dynamic['mood']}")
                if dynamic.get("outfit"):
                    details.append(f"穿着：{dynamic['outfit']}")
                if dynamic.get("physical_state"):
                    details.append(f"状态：{dynamic['physical_state']}")
                if dynamic.get("current_goal"):
                    details.append(f"意图：{dynamic['current_goal']}")
                suffix = f"（{'；'.join(details)}）" if details else ""
                lines.append(f"- {entity['canonical_name']}{suffix}")
        else:
            lines.append("- 暂无在场角色记录")

        lines.append("\n**进行中剧情线与承诺**")
        if world["active_arcs"]:
            for arc in world["active_arcs"][:6]:
                stage = f" · {arc['current_stage']}" if arc.get("current_stage") else ""
                objective = f"：{arc['objective']}" if arc.get("objective") else ""
                lines.append(f"- [{arc['arc_type']}] {arc['title']}{stage}{objective}")
        else:
            lines.append("- 暂无活跃剧情线")

        lines.append("\n**核心关系**")
        top_rels = sorted(
            world["relationships"],
            key=lambda rel: (
                abs(int(rel["affection"]) - 50) + int(rel["tension"]),
                int(rel["affection"]),
            ),
            reverse=True,
        )[:5]
        if top_rels:
            for rel in top_rels:
                stance = f"｜{rel['stance_summary']}" if rel.get("stance_summary") else ""
                lines.append(
                    f"- {rel['source_name']} → {rel['target_name']}（{rel['relation_type']}）"
                    f"：好感 {rel['affection']} / 信任 {rel['trust']} / 张力 {rel['tension']}{stance}"
                )
        else:
            lines.append("- 暂无关系记录")

        lines.append("\n**随身物品与资产**")
        non_zero_items = [
            item for item in world["inventory"] if float(item["quantity"]) != 0.0
        ]
        if non_zero_items:
            for item in non_zero_items[:8]:
                qty = _format_quantity(float(item["quantity"]), str(item["unit"] or ""))
                owner_tag = f"（{item['owner_name']}）" if item.get("owner_name") else ""
                lines.append(f"- {item['name']}{owner_tag}：{qty}")
        else:
            lines.append("- 暂无物品记录")

        return "\n".join(lines)

    async def export_markdown_views(
        self,
        db: AsyncSession,
        session_id: int,
        store: Any,
        branch: str = "main",
    ) -> dict[str, str]:
        world = await self.get_world_snapshot(db, session_id, branch=branch)

        present_lines = []
        for entity in world["present_entities"]:
            dynamic = entity.get("dynamic_state") or {}
            parts = [
                f"{key}: {value}"
                for key, value in (
                    ("心情", dynamic.get("mood")),
                    ("穿着", dynamic.get("outfit")),
                    ("状态", dynamic.get("physical_state")),
                    ("目标", dynamic.get("current_goal")),
                )
                if value
            ]
            detail = f"（{'，'.join(parts)}）" if parts else ""
            present_lines.append(f"- {entity['canonical_name']}{detail}")
        if not present_lines:
            present_lines.append("- 暂无在场角色记录")

        recent_lines = [
            f"- 第 {event['turn_number']} 回合：{event['summary']}"
            for event in world["recent_canon_events"][-5:]
        ]
        if not recent_lines:
            recent_lines.append("- 暂无近期变化")

        story_state_md = (
            "# Story State\n\n"
            "## 时间与地点\n\n"
            f"- 时间：{world['in_game_time'] or '未知'}\n"
            f"- 地点：{world['location'] or '未知'}\n"
            f"- 分支：{world['branch']}（第 {world['turn_number']} 回合）\n\n"
            "## 在场角色\n\n"
            f"{chr(10).join(present_lines)}\n\n"
            "## 当前场景\n\n"
            f"当前节奏阶段为 {world['pacing_phase']}，紧张度 {world['tension_level']}/100，"
            f"停滞计数 {world['stagnation_count']}。\n\n"
            "## 最近变化\n\n"
            f"{chr(10).join(recent_lines)}\n"
        )

        summary_sections: list[str] = []
        if world["overall_summary_sfw"]:
            summary_sections.append(world["overall_summary_sfw"].strip())
        if world["active_arcs"]:
            arc_lines = [
                f"- {arc['title']}（{arc['status']} / {arc['current_stage']}）：{arc['objective']}"
                for arc in world["active_arcs"]
            ]
            summary_sections.append("进行中剧情线：\n" + "\n".join(arc_lines))
        if world["recent_canon_events"] and not world["overall_summary_sfw"]:
            summary_sections.append(
                "\n".join(
                    f"- 第 {event['turn_number']} 回合：{event['summary']}"
                    for event in world["recent_canon_events"]
                )
            )
        summary_md = "\n\n".join(summary_sections).strip() or "暂无剧情摘要。"
        summary_md = f"{summary_md}\n"

        await store.write_text(session_id, "story_state.md", story_state_md)
        await store.write_text(session_id, "summary.md", summary_md)
        return {
            "story_state.md": story_state_md,
            "summary.md": summary_md,
        }

    async def _capture_state_blob(
        self,
        db: AsyncSession,
        session_id: int,
    ) -> dict[str, Any]:
        entities = (
            await db.execute(
                select(StoryEntity)
                .where(StoryEntity.session_id == session_id)
                .order_by(StoryEntity.id.asc())
            )
        ).scalars().all()
        relationships = (
            await db.execute(
                select(StoryRelationship)
                .where(StoryRelationship.session_id == session_id)
                .order_by(StoryRelationship.id.asc())
            )
        ).scalars().all()
        knowledge = (
            await db.execute(
                select(KnowledgeItem)
                .where(KnowledgeItem.session_id == session_id)
                .order_by(KnowledgeItem.id.asc())
            )
        ).scalars().all()
        arcs = (
            await db.execute(
                select(PlotArc)
                .where(PlotArc.session_id == session_id)
                .order_by(PlotArc.id.asc())
            )
        ).scalars().all()
        inventory = (
            await db.execute(
                select(InventoryItem)
                .where(InventoryItem.session_id == session_id)
                .order_by(InventoryItem.id.asc())
            )
        ).scalars().all()
        notes = (
            await db.execute(
                select(DirectorNote)
                .where(DirectorNote.session_id == session_id)
                .order_by(DirectorNote.id.asc())
            )
        ).scalars().all()

        return {
            "entities": [
                {
                    "id": entity.id,
                    "canonical_name": entity.canonical_name,
                    "entity_type": entity.entity_type,
                    "aliases_json": entity.aliases_json,
                    "tier": entity.tier,
                    "static_card_json": entity.static_card_json,
                    "dynamic_state_json": entity.dynamic_state_json,
                    "intimate_profile": entity.intimate_profile,
                    "first_seen_turn": entity.first_seen_turn,
                    "last_seen_turn": entity.last_seen_turn,
                    "is_active": bool(entity.is_active),
                }
                for entity in entities
            ],
            "relationships": [
                {
                    "id": rel.id,
                    "source_entity_id": rel.source_entity_id,
                    "target_entity_id": rel.target_entity_id,
                    "relation_type": rel.relation_type,
                    "affection": rel.affection,
                    "trust": rel.trust,
                    "tension": rel.tension,
                    "power_dynamic": rel.power_dynamic,
                    "stance_summary": rel.stance_summary,
                    "last_updated_turn": rel.last_updated_turn,
                }
                for rel in relationships
            ],
            "knowledge_items": [
                {
                    "id": item.id,
                    "fact_key": item.fact_key,
                    "fact_text": item.fact_text,
                    "secret_level": item.secret_level,
                    "known_by_json": item.known_by_json,
                    "unknown_by_json": item.unknown_by_json,
                    "source_turn": item.source_turn,
                    "is_active": bool(item.is_active),
                }
                for item in knowledge
            ],
            "plot_arcs": [
                {
                    "id": arc.id,
                    "arc_type": arc.arc_type,
                    "title": arc.title,
                    "objective": arc.objective,
                    "current_stage": arc.current_stage,
                    "status": arc.status,
                    "stakes": arc.stakes,
                    "involved_entities_json": arc.involved_entities_json,
                    "due_trigger": arc.due_trigger,
                    "created_turn": arc.created_turn,
                    "last_touched_turn": arc.last_touched_turn,
                    "evidence_quote": arc.evidence_quote,
                }
                for arc in arcs
            ],
            "inventory_items": [
                {
                    "id": item.id,
                    "owner_entity_id": item.owner_entity_id,
                    "item_key": item.item_key,
                    "name": item.name,
                    "category": item.category,
                    "quantity": item.quantity,
                    "unit": item.unit,
                    "description": item.description,
                    "last_updated_turn": item.last_updated_turn,
                }
                for item in inventory
            ],
            "director_notes": [
                {
                    "id": note.id,
                    "content": note.content,
                    "remaining_turns": note.remaining_turns,
                    "created_turn": note.created_turn,
                    "active": bool(note.active),
                }
                for note in notes
            ],
        }

    async def _restore_state_blob(
        self,
        db: AsyncSession,
        session_id: int,
        blob: Mapping[str, Any],
    ) -> None:
        await db.execute(
            delete(StoryRelationship).where(StoryRelationship.session_id == session_id)
        )
        await db.execute(
            delete(InventoryItem).where(InventoryItem.session_id == session_id)
        )
        await db.execute(
            delete(KnowledgeItem).where(KnowledgeItem.session_id == session_id)
        )
        await db.execute(delete(PlotArc).where(PlotArc.session_id == session_id))
        await db.execute(
            delete(DirectorNote).where(DirectorNote.session_id == session_id)
        )
        await db.execute(
            delete(StoryEntity).where(StoryEntity.session_id == session_id)
        )
        await self._delete_fts_by_types(
            db, session_id, ("entity", "knowledge", "arc")
        )
        await db.flush()

        for raw in blob.get("entities") or []:
            entity = StoryEntity(
                id=raw.get("id"),
                session_id=session_id,
                canonical_name=str(raw["canonical_name"]),
                entity_type=str(raw.get("entity_type") or "character"),
                aliases_json=str(raw.get("aliases_json") or "[]"),
                tier=str(raw.get("tier") or "supporting"),
                static_card_json=str(raw.get("static_card_json") or "{}"),
                dynamic_state_json=str(raw.get("dynamic_state_json") or "{}"),
                intimate_profile=str(raw.get("intimate_profile") or ""),
                first_seen_turn=int(raw.get("first_seen_turn") or 0),
                last_seen_turn=int(raw.get("last_seen_turn") or 0),
                is_active=bool(raw.get("is_active", True)),
            )
            db.add(entity)
        await db.flush()

        for raw in blob.get("relationships") or []:
            db.add(
                StoryRelationship(
                    id=raw.get("id"),
                    session_id=session_id,
                    source_entity_id=int(raw["source_entity_id"]),
                    target_entity_id=int(raw["target_entity_id"]),
                    relation_type=str(raw.get("relation_type") or "acquaintance"),
                    affection=int(raw.get("affection", 50)),
                    trust=int(raw.get("trust", 50)),
                    tension=int(raw.get("tension", 20)),
                    power_dynamic=str(raw.get("power_dynamic") or "balanced"),
                    stance_summary=str(raw.get("stance_summary") or ""),
                    last_updated_turn=int(raw.get("last_updated_turn") or 0),
                )
            )

        restored_knowledge: list[KnowledgeItem] = []
        for raw in blob.get("knowledge_items") or []:
            item = KnowledgeItem(
                id=raw.get("id"),
                session_id=session_id,
                fact_key=str(raw["fact_key"]),
                fact_text=str(raw.get("fact_text") or ""),
                secret_level=str(raw.get("secret_level") or "public"),
                known_by_json=str(raw.get("known_by_json") or "[]"),
                unknown_by_json=str(raw.get("unknown_by_json") or "[]"),
                source_turn=int(raw.get("source_turn") or 0),
                is_active=bool(raw.get("is_active", True)),
            )
            db.add(item)
            restored_knowledge.append(item)

        restored_arcs: list[PlotArc] = []
        for raw in blob.get("plot_arcs") or []:
            arc = PlotArc(
                id=raw.get("id"),
                session_id=session_id,
                arc_type=str(raw.get("arc_type") or "sub_quest"),
                title=str(raw["title"]),
                objective=str(raw.get("objective") or ""),
                current_stage=str(raw.get("current_stage") or "open"),
                status=str(raw.get("status") or "active"),
                stakes=str(raw.get("stakes") or ""),
                involved_entities_json=str(raw.get("involved_entities_json") or "[]"),
                due_trigger=str(raw.get("due_trigger") or ""),
                created_turn=int(raw.get("created_turn") or 0),
                last_touched_turn=int(raw.get("last_touched_turn") or 0),
                evidence_quote=str(raw.get("evidence_quote") or ""),
            )
            db.add(arc)
            restored_arcs.append(arc)

        for raw in blob.get("inventory_items") or []:
            db.add(
                InventoryItem(
                    id=raw.get("id"),
                    session_id=session_id,
                    owner_entity_id=raw.get("owner_entity_id"),
                    item_key=str(raw["item_key"]),
                    name=str(raw["name"]),
                    category=str(raw.get("category") or "item"),
                    quantity=float(raw.get("quantity", 1.0)),
                    unit=str(raw.get("unit") or ""),
                    description=str(raw.get("description") or ""),
                    last_updated_turn=int(raw.get("last_updated_turn") or 0),
                )
            )

        for raw in blob.get("director_notes") or []:
            db.add(
                DirectorNote(
                    id=raw.get("id"),
                    session_id=session_id,
                    content=str(raw.get("content") or ""),
                    remaining_turns=int(raw.get("remaining_turns", 3)),
                    created_turn=int(raw.get("created_turn") or 0),
                    active=bool(raw.get("active", True)),
                )
            )

        await db.flush()

        entities = (
            await db.execute(
                select(StoryEntity).where(StoryEntity.session_id == session_id)
            )
        ).scalars().all()
        for entity in entities:
            await self._index_entity(db, entity)
        for item in restored_knowledge:
            await self._index_knowledge(db, item)
        for arc in restored_arcs:
            await self._index_arc(db, arc)

    async def _upsert_fts_doc(
        self,
        db: AsyncSession,
        session_id: int,
        doc_type: str,
        ref_id: int,
        title: str,
        body: str,
    ) -> None:
        indexed_title = expand_cjk_bigrams(title)
        indexed_body = expand_cjk_bigrams(body)
        try:
            await db.execute(
                text(
                    "DELETE FROM story_search_fts "
                    "WHERE session_id = :session_id "
                    "AND doc_type = :doc_type "
                    "AND ref_id = :ref_id"
                ),
                {
                    "session_id": session_id,
                    "doc_type": doc_type,
                    "ref_id": ref_id,
                },
            )
            if indexed_title or indexed_body:
                await db.execute(
                    text(
                        "INSERT INTO story_search_fts "
                        "(session_id, doc_type, ref_id, title, body) "
                        "VALUES (:session_id, :doc_type, :ref_id, :title, :body)"
                    ),
                    {
                        "session_id": session_id,
                        "doc_type": doc_type,
                        "ref_id": ref_id,
                        "title": indexed_title,
                        "body": indexed_body,
                    },
                )
        except OperationalError as exc:
            logger.debug("Skipping FTS5 indexing because table is unavailable: %s", exc)

    async def _delete_fts_doc(
        self,
        db: AsyncSession,
        session_id: int,
        doc_type: str,
        ref_id: int,
    ) -> None:
        try:
            await db.execute(
                text(
                    "DELETE FROM story_search_fts "
                    "WHERE session_id = :session_id "
                    "AND doc_type = :doc_type "
                    "AND ref_id = :ref_id"
                ),
                {
                    "session_id": session_id,
                    "doc_type": doc_type,
                    "ref_id": ref_id,
                },
            )
        except OperationalError:
            return

    async def _delete_fts_by_types(
        self,
        db: AsyncSession,
        session_id: int,
        doc_types: Sequence[str],
    ) -> None:
        if not doc_types:
            return
        try:
            placeholders = ", ".join(f":t_{index}" for index in range(len(doc_types)))
            params: dict[str, Any] = {"session_id": session_id}
            for index, doc_type in enumerate(doc_types):
                params[f"t_{index}"] = doc_type
            await db.execute(
                text(
                    f"DELETE FROM story_search_fts "
                    f"WHERE session_id = :session_id AND doc_type IN ({placeholders})"
                ),
                params,
            )
        except OperationalError:
            return

    async def _index_turn(self, db: AsyncSession, turn: StoryTurn) -> None:
        title = f"Turn {turn.turn_number} {turn.location} {turn.in_game_time}".strip()
        body = turn.canon_event_summary.strip()
        if not body:
            await self._delete_fts_doc(db, turn.session_id, "turn", turn.id)
            return
        await self._upsert_fts_doc(db, turn.session_id, "turn", turn.id, title, body)

    async def _index_entity(self, db: AsyncSession, entity: StoryEntity) -> None:
        aliases = _json_loads(entity.aliases_json, [])
        static_card = _json_loads(entity.static_card_json, {})
        dynamic_state = _json_loads(entity.dynamic_state_json, {})
        title = " ".join([entity.canonical_name, *[str(a) for a in aliases]])
        body = " ".join(
            str(value)
            for value in [
                entity.entity_type,
                entity.tier,
                *static_card.values(),
                *dynamic_state.values(),
            ]
            if value
        )
        await self._upsert_fts_doc(
            db, entity.session_id, "entity", entity.id, title, body
        )

    async def _index_knowledge(
        self, db: AsyncSession, fact: KnowledgeItem
    ) -> None:
        await self._upsert_fts_doc(
            db,
            fact.session_id,
            "knowledge",
            fact.id,
            fact.fact_key,
            fact.fact_text,
        )

    async def _index_episode(self, db: AsyncSession, episode: StoryEpisode) -> None:
        title = episode.title or f"Episode {episode.episode_number}"
        body = " ".join(
            part
            for part in [
                episode.summary_sfw,
                episode.state_changes,
                episode.foreshadowing,
            ]
            if part
        )
        await self._upsert_fts_doc(
            db, episode.session_id, "episode", episode.id, title, body
        )

    async def _index_arc(self, db: AsyncSession, arc: PlotArc) -> None:
        body = " ".join(
            part
            for part in [
                arc.objective,
                arc.current_stage,
                arc.stakes,
                arc.due_trigger,
                arc.evidence_quote,
            ]
            if part
        )
        await self._upsert_fts_doc(db, arc.session_id, "arc", arc.id, arc.title, body)

    async def _hydrate_search_hit(
        self,
        db: AsyncSession,
        session_id: int,
        doc_type: str,
        ref_id: int,
        *,
        fallback_title: str,
        fallback_body: str,
    ) -> dict[str, Any] | None:
        if doc_type == "turn":
            turn = await db.get(StoryTurn, ref_id)
            if turn is None or turn.session_id != session_id:
                return None
            return {
                "doc_type": "turn",
                "ref_id": turn.id,
                "turn_number": turn.turn_number,
                "branch": turn.branch,
                "title": f"第 {turn.turn_number} 回合 {turn.location}".strip(),
                "body": turn.canon_event_summary,
            }
        if doc_type == "entity":
            entity = await db.get(StoryEntity, ref_id)
            if entity is None or entity.session_id != session_id:
                return None
            return {
                "doc_type": "entity",
                "ref_id": entity.id,
                "title": entity.canonical_name,
                "body": entity.static_card_json,
            }
        if doc_type == "knowledge":
            fact = await db.get(KnowledgeItem, ref_id)
            if fact is None or fact.session_id != session_id:
                return None
            return {
                "doc_type": "knowledge",
                "ref_id": fact.id,
                "title": fact.fact_key,
                "body": fact.fact_text,
            }
        if doc_type == "arc":
            arc = await db.get(PlotArc, ref_id)
            if arc is None or arc.session_id != session_id:
                return None
            return {
                "doc_type": "arc",
                "ref_id": arc.id,
                "title": arc.title,
                "body": arc.objective or arc.current_stage,
            }
        if doc_type == "episode":
            episode = await db.get(StoryEpisode, ref_id)
            if episode is None or episode.session_id != session_id:
                return None
            return {
                "doc_type": "episode",
                "ref_id": episode.id,
                "title": episode.title or f"Episode {episode.episode_number}",
                "body": episode.summary_sfw,
            }
        return {
            "doc_type": doc_type,
            "ref_id": ref_id,
            "title": fallback_title,
            "body": fallback_body,
        }

    async def _fallback_like_search(
        self,
        db: AsyncSession,
        session_id: int,
        query: str,
        limit: int,
        allowed_types: Sequence[str] | None,
    ) -> list[dict[str, Any]]:
        needle = query.casefold()
        types_to_check = set(
            allowed_types or ("turn", "entity", "knowledge", "arc", "episode")
        )
        hits: list[dict[str, Any]] = []

        if "turn" in types_to_check:
            turns = (
                await db.execute(
                    select(StoryTurn)
                    .where(StoryTurn.session_id == session_id)
                    .order_by(StoryTurn.turn_number.desc())
                )
            ).scalars().all()
            for turn in turns:
                haystack = f"{turn.location} {turn.in_game_time} {turn.canon_event_summary}".casefold()
                if needle in haystack:
                    hits.append(
                        {
                            "doc_type": "turn",
                            "ref_id": turn.id,
                            "turn_number": turn.turn_number,
                            "branch": turn.branch,
                            "title": f"第 {turn.turn_number} 回合 {turn.location}".strip(),
                            "body": turn.canon_event_summary,
                            "score": 0.0,
                            "source": "like",
                        }
                    )

        if "knowledge" in types_to_check:
            facts = (
                await db.execute(
                    select(KnowledgeItem).where(
                        KnowledgeItem.session_id == session_id,
                        KnowledgeItem.is_active == True,  # noqa: E712
                    )
                )
            ).scalars().all()
            for fact in facts:
                if needle in f"{fact.fact_key} {fact.fact_text}".casefold():
                    hits.append(
                        {
                            "doc_type": "knowledge",
                            "ref_id": fact.id,
                            "title": fact.fact_key,
                            "body": fact.fact_text,
                            "score": 0.0,
                            "source": "like",
                        }
                    )

        if "arc" in types_to_check:
            arcs = (
                await db.execute(
                    select(PlotArc).where(PlotArc.session_id == session_id)
                )
            ).scalars().all()
            for arc in arcs:
                haystack = f"{arc.title} {arc.objective} {arc.stakes} {arc.evidence_quote}".casefold()
                if needle in haystack:
                    hits.append(
                        {
                            "doc_type": "arc",
                            "ref_id": arc.id,
                            "title": arc.title,
                            "body": arc.objective or arc.current_stage,
                            "score": 0.0,
                            "source": "like",
                        }
                    )

        if "entity" in types_to_check:
            entities = (
                await db.execute(
                    select(StoryEntity).where(StoryEntity.session_id == session_id)
                )
            ).scalars().all()
            for entity in entities:
                haystack = (
                    f"{entity.canonical_name} {entity.aliases_json} "
                    f"{entity.static_card_json} {entity.dynamic_state_json}"
                ).casefold()
                if needle in haystack:
                    hits.append(
                        {
                            "doc_type": "entity",
                            "ref_id": entity.id,
                            "title": entity.canonical_name,
                            "body": entity.static_card_json,
                            "score": 0.0,
                            "source": "like",
                        }
                    )

        if "episode" in types_to_check:
            episodes = (
                await db.execute(
                    select(StoryEpisode).where(StoryEpisode.session_id == session_id)
                )
            ).scalars().all()
            for episode in episodes:
                haystack = (
                    f"{episode.title} {episode.summary_sfw} "
                    f"{episode.state_changes} {episode.foreshadowing}"
                ).casefold()
                if needle in haystack:
                    hits.append(
                        {
                            "doc_type": "episode",
                            "ref_id": episode.id,
                            "title": episode.title or f"Episode {episode.episode_number}",
                            "body": episode.summary_sfw,
                            "score": 0.0,
                            "source": "like",
                        }
                    )

        return hits[:limit]

    @staticmethod
    def _serialize_entity(
        entity: StoryEntity,
        *,
        include_intimate: bool = False,
    ) -> dict[str, Any]:
        data = {
            "id": entity.id,
            "canonical_name": entity.canonical_name,
            "entity_type": entity.entity_type,
            "aliases": _json_loads(entity.aliases_json, []),
            "tier": entity.tier,
            "static_card": _json_loads(entity.static_card_json, {}),
            "dynamic_state": _json_loads(entity.dynamic_state_json, {}),
            "first_seen_turn": entity.first_seen_turn,
            "last_seen_turn": entity.last_seen_turn,
            "is_active": bool(entity.is_active),
        }
        if include_intimate:
            data["intimate_profile"] = entity.intimate_profile
        return data

    @staticmethod
    def _serialize_relationship(
        rel: StoryRelationship,
        entity_map: Mapping[int, StoryEntity],
    ) -> dict[str, Any]:
        source = entity_map.get(rel.source_entity_id)
        target = entity_map.get(rel.target_entity_id)
        return {
            "id": rel.id,
            "source_entity_id": rel.source_entity_id,
            "target_entity_id": rel.target_entity_id,
            "source_name": source.canonical_name if source else str(rel.source_entity_id),
            "target_name": target.canonical_name if target else str(rel.target_entity_id),
            "relation_type": rel.relation_type,
            "affection": rel.affection,
            "trust": rel.trust,
            "tension": rel.tension,
            "power_dynamic": rel.power_dynamic,
            "stance_summary": rel.stance_summary,
            "last_updated_turn": rel.last_updated_turn,
        }

    @staticmethod
    def _serialize_arc(
        arc: PlotArc,
        entity_map: Mapping[int, StoryEntity],
    ) -> dict[str, Any]:
        involved_ids = _dedupe_ints(_json_loads(arc.involved_entities_json, []))
        return {
            "id": arc.id,
            "arc_type": arc.arc_type,
            "title": arc.title,
            "objective": arc.objective,
            "current_stage": arc.current_stage,
            "status": arc.status,
            "stakes": arc.stakes,
            "involved_entities": involved_ids,
            "involved_entity_names": [
                entity_map[eid].canonical_name
                for eid in involved_ids
                if eid in entity_map
            ],
            "due_trigger": arc.due_trigger,
            "created_turn": arc.created_turn,
            "last_touched_turn": arc.last_touched_turn,
            "evidence_quote": arc.evidence_quote,
        }

    @staticmethod
    def _serialize_inventory_item(
        item: InventoryItem,
        entity_map: Mapping[int, StoryEntity],
    ) -> dict[str, Any]:
        owner = (
            entity_map.get(item.owner_entity_id)
            if item.owner_entity_id is not None
            else None
        )
        return {
            "id": item.id,
            "owner_entity_id": item.owner_entity_id,
            "owner_name": owner.canonical_name if owner else None,
            "item_key": item.item_key,
            "name": item.name,
            "category": item.category,
            "quantity": item.quantity,
            "unit": item.unit,
            "description": item.description,
            "last_updated_turn": item.last_updated_turn,
        }
