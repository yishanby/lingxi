"""V3 gameplay HUD, Scene Mode, Director Notes, Checkpoints, Branches, Canon Entities, and Role Routing API."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.canon import (
    DirectorNote,
    PlotArc,
    StoryEntity,
    StoryTurn,
    WorldStateSnapshot,
)
from app.models.tables import Backend, Session
from app.routers.backends import _row_to_out as backend_row_to_out
from app.schemas.api import BackendOut
from app.schemas.v3 import (
    ActionSuggestion,
    BackendRolesUpdate,
    BranchCreateIn,
    CheckpointIn,
    DiceResult,
    DirectorNoteIn,
    ForcedMode,
    HudOut,
)
from app.services import memory as memory_service
from app.services.canon_store import CanonStore

router = APIRouter(tags=["v3"])

canon_store = CanonStore()

_VALID_FORCED_MODES = frozenset({"auto", "plot", "daily", "conflict", "intimate"})


class SceneModeUpdateIn(BaseModel):
    scene_mode: ForcedMode | None = None
    mode: ForcedMode | None = None


class EntityMergeIn(BaseModel):
    source_entity_id: int | None = None
    target_entity_id: int | None = None
    source_id: int | None = None
    target_id: int | None = None


class EntityUpsertIn(BaseModel):
    canonical_name: str = Field(..., min_length=1, max_length=256)
    entity_type: str | None = None
    aliases: list[str] | None = None
    tier: str | None = None
    static_card: dict[str, Any] | None = None
    dynamic_state: dict[str, Any] | None = None
    intimate_profile: str | None = None
    is_active: bool | None = None


class PlotArcCreateIn(BaseModel):
    title: str = Field(..., min_length=1, max_length=256)
    arc_type: str = "sub_quest"
    objective: str = ""
    current_stage: str = "open"
    status: str = "active"
    stakes: str = ""
    involved_entities: list[str] = Field(default_factory=list)
    due_trigger: str = ""


class BackendProfileUpdateIn(BaseModel):
    role_tags: list[str] | None = None
    prompt_profile: dict[str, Any] | None = None


def _json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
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


async def _require_session(db: AsyncSession, session_id: int) -> Session:
    session = await db.get(Session, session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    return session


@router.get("/api/sessions/{session_id}/hud", response_model=HudOut)
async def get_session_hud(
    session_id: int,
    branch: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> HudOut:
    session = await _require_session(db, session_id)
    active_branch = branch or session.current_branch or "main"
    world = await canon_store.get_world_snapshot(
        db, session_id, branch=active_branch, include_intimate=False
    )

    latest_turn = (
        await db.execute(
            select(StoryTurn)
            .where(
                StoryTurn.session_id == session_id,
                StoryTurn.branch == active_branch,
            )
            .order_by(StoryTurn.turn_number.desc())
            .limit(1)
        )
    ).scalar_one_or_none()

    scene_mode = "plot"
    action_suggestions: list[ActionSuggestion] = []
    last_dice_result: DiceResult | None = None
    writer_role = "plot_writer"

    if latest_turn is not None:
        if latest_turn.scene_mode in {"plot", "daily", "conflict", "intimate"}:
            scene_mode = latest_turn.scene_mode
        raw_suggestions = _json_loads(latest_turn.action_suggestions, [])
        for item in raw_suggestions:
            if isinstance(item, dict) and item.get("label") and item.get("action"):
                try:
                    action_suggestions.append(ActionSuggestion(**item))
                except Exception:
                    continue
        plan_payload = _json_loads(latest_turn.plan_json, {})
        raw_dice = plan_payload.get("dice_result") if isinstance(plan_payload, dict) else None
        if isinstance(raw_dice, dict):
            try:
                last_dice_result = DiceResult(**raw_dice)
            except Exception:
                last_dice_result = None
        if scene_mode == "intimate" and session.nsfw_writer_backend_id:
            writer_role = "nsfw_writer"

    forced_mode = (
        session.scene_mode
        if session.scene_mode in _VALID_FORCED_MODES
        else "auto"
    )
    pacing_phase = (
        world["pacing_phase"]
        if world.get("pacing_phase") in {"calm", "rising", "climax", "aftermath"}
        else "calm"
    )

    return HudOut(
        session_id=session_id,
        branch_id=active_branch,
        turn_number=int(world.get("turn_number") or 0),
        in_game_time=str(world.get("in_game_time") or ""),
        location=str(world.get("location") or ""),
        scene_mode=scene_mode,  # type: ignore[arg-type]
        pacing_phase=pacing_phase,  # type: ignore[arg-type]
        stagnation_count=int(world.get("stagnation_count") or 0),
        forced_mode=forced_mode,  # type: ignore[arg-type]
        present_entities=list(world.get("present_entities") or []),
        active_arcs=list(world.get("active_arcs") or []),
        relationships=list(world.get("relationships") or []),
        inventory=list(world.get("inventory") or []),
        recent_canon_events=list(world.get("recent_canon_events") or []),
        action_suggestions=action_suggestions,
        last_dice_result=last_dice_result,
        director_notes=[
            str(note.get("content") or "")
            for note in (world.get("director_notes") or [])
            if isinstance(note, dict) and note.get("content")
        ],
        writer_role=writer_role,
    )


@router.patch("/api/sessions/{session_id}/mode")
@router.put("/api/sessions/{session_id}/mode")
async def update_scene_mode(
    session_id: int,
    body: SceneModeUpdateIn,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    session = await _require_session(db, session_id)
    new_mode = body.scene_mode or body.mode
    if new_mode not in _VALID_FORCED_MODES:
        raise HTTPException(
            400,
            "scene_mode must be one of auto, plot, daily, conflict, intimate",
        )
    session.scene_mode = new_mode
    await db.commit()
    await db.refresh(session)
    return {"session_id": session.id, "scene_mode": session.scene_mode}


@router.get("/api/sessions/{session_id}/director-note")
async def list_director_notes(
    session_id: int,
    db: AsyncSession = Depends(get_db),
) -> list[dict[str, Any]]:
    await _require_session(db, session_id)
    notes = (
        await db.execute(
            select(DirectorNote)
            .where(
                DirectorNote.session_id == session_id,
                DirectorNote.active == True,  # noqa: E712
            )
            .order_by(DirectorNote.id.asc())
        )
    ).scalars().all()
    return [
        {
            "id": note.id,
            "content": note.content,
            "remaining_turns": note.remaining_turns,
            "created_turn": note.created_turn,
            "active": bool(note.active),
        }
        for note in notes
    ]


@router.post("/api/sessions/{session_id}/director-note", status_code=201)
async def add_director_note(
    session_id: int,
    body: DirectorNoteIn,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    session = await _require_session(db, session_id)
    if body.clear_existing:
        existing_notes = (
            await db.execute(
                select(DirectorNote).where(
                    DirectorNote.session_id == session_id,
                    DirectorNote.active == True,  # noqa: E712
                )
            )
        ).scalars().all()
        for existing in existing_notes:
            existing.active = False

    world = await canon_store.get_world_snapshot(
        db, session_id, branch=session.current_branch or "main"
    )
    remaining_turns = 3 if body.persist else 1
    note = DirectorNote(
        session_id=session_id,
        content=body.note.strip(),
        remaining_turns=remaining_turns,
        created_turn=int(world.get("turn_number") or 0),
        active=True,
    )
    db.add(note)
    await db.commit()
    await db.refresh(note)
    return {
        "id": note.id,
        "session_id": session_id,
        "content": note.content,
        "remaining_turns": note.remaining_turns,
        "created_turn": note.created_turn,
        "active": bool(note.active),
    }


@router.delete("/api/sessions/{session_id}/director-note", status_code=204)
async def clear_director_notes(
    session_id: int,
    db: AsyncSession = Depends(get_db),
):
    await _require_session(db, session_id)
    notes = (
        await db.execute(
            select(DirectorNote).where(
                DirectorNote.session_id == session_id,
                DirectorNote.active == True,  # noqa: E712
            )
        )
    ).scalars().all()
    for note in notes:
        note.active = False
    await db.commit()


@router.get("/api/sessions/{session_id}/checkpoints")
async def list_checkpoints(
    session_id: int,
    db: AsyncSession = Depends(get_db),
) -> list[dict[str, Any]]:
    await _require_session(db, session_id)
    rows = (
        await db.execute(
            select(WorldStateSnapshot)
            .where(
                WorldStateSnapshot.session_id == session_id,
                WorldStateSnapshot.label.is_not(None),
            )
            .order_by(WorldStateSnapshot.id.desc())
        )
    ).scalars().all()
    return [
        {
            "id": row.id,
            "label": row.label,
            "branch": row.branch,
            "turn_number": row.turn_number,
            "in_game_time": row.in_game_time,
            "location": row.location,
            "pacing_phase": row.pacing_phase,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
        for row in rows
    ]


@router.post("/api/sessions/{session_id}/checkpoints", status_code=201)
async def save_checkpoint(
    session_id: int,
    body: CheckpointIn,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    session = await _require_session(db, session_id)
    branch = session.current_branch or "main"
    try:
        checkpoint = await canon_store.save_checkpoint(
            db, session_id, body.label, branch=branch
        )
        await db.commit()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "id": checkpoint.id,
        "session_id": session_id,
        "label": checkpoint.label,
        "branch": checkpoint.branch,
        "turn_number": checkpoint.turn_number,
        "in_game_time": checkpoint.in_game_time,
        "location": checkpoint.location,
    }


@router.post("/api/sessions/{session_id}/checkpoints/{label}/load")
async def load_checkpoint(
    session_id: int,
    label: str,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    await _require_session(db, session_id)
    try:
        checkpoint = await canon_store.load_checkpoint(db, session_id, label)
        await db.commit()
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc

    try:
        await canon_store.export_markdown_views(
            db, session_id, memory_service.md_store, branch=checkpoint.branch
        )
    except Exception:
        pass

    return {
        "session_id": session_id,
        "label": checkpoint.label,
        "branch": checkpoint.branch,
        "turn_number": checkpoint.turn_number,
        "in_game_time": checkpoint.in_game_time,
        "location": checkpoint.location,
    }


@router.get("/api/sessions/{session_id}/branches")
async def list_branches(
    session_id: int,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    session = await _require_session(db, session_id)
    turn_branches = (
        await db.execute(
            select(StoryTurn.branch)
            .where(StoryTurn.session_id == session_id)
            .distinct()
        )
    ).scalars().all()
    snapshot_branches = (
        await db.execute(
            select(WorldStateSnapshot.branch)
            .where(WorldStateSnapshot.session_id == session_id)
            .distinct()
        )
    ).scalars().all()
    names = sorted(
        {
            *(str(name) for name in turn_branches if name),
            *(str(name) for name in snapshot_branches if name),
            session.current_branch or "main",
        }
    )
    return {
        "session_id": session_id,
        "current_branch": session.current_branch or "main",
        "branches": names,
    }


@router.post("/api/sessions/{session_id}/branches", status_code=201)
async def create_branch(
    session_id: int,
    body: BranchCreateIn,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    session = await _require_session(db, session_id)
    from_ref: str | int | None = None
    if body.from_turn_number is not None:
        from_ref = body.from_turn_number
    elif body.from_branch_id:
        session.current_branch = body.from_branch_id
        await db.flush()
    try:
        snapshot = await canon_store.create_branch(
            db,
            session_id,
            body.name,
            from_label_or_turn=from_ref,
        )
        await db.commit()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "session_id": session_id,
        "branch": snapshot.branch,
        "turn_number": snapshot.turn_number,
        "location": snapshot.location,
        "in_game_time": snapshot.in_game_time,
    }


@router.get("/api/sessions/{session_id}/entities")
async def list_entities(
    session_id: int,
    include_intimate: bool = Query(default=False),
    db: AsyncSession = Depends(get_db),
) -> list[dict[str, Any]]:
    await _require_session(db, session_id)
    rows = (
        await db.execute(
            select(StoryEntity)
            .where(
                StoryEntity.session_id == session_id,
                StoryEntity.is_active == True,  # noqa: E712
            )
            .order_by(StoryEntity.id.asc())
        )
    ).scalars().all()
    return [
        canon_store._serialize_entity(row, include_intimate=include_intimate)
        for row in rows
    ]


@router.post("/api/sessions/{session_id}/entities", status_code=201)
async def upsert_entity_endpoint(
    session_id: int,
    body: EntityUpsertIn,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    await _require_session(db, session_id)
    try:
        entity = await canon_store.upsert_entity(
            db,
            session_id,
            body.canonical_name,
            entity_type=body.entity_type,
            aliases=body.aliases,
            tier=body.tier,
            static_card=body.static_card,
            dynamic_state=body.dynamic_state,
            intimate_profile=body.intimate_profile,
            is_active=body.is_active,
        )
        await db.commit()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return canon_store._serialize_entity(entity, include_intimate=True)


@router.post("/api/sessions/{session_id}/entities/merge")
async def merge_entities_endpoint(
    session_id: int,
    body: EntityMergeIn,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    await _require_session(db, session_id)
    source_id = body.source_entity_id if body.source_entity_id is not None else body.source_id
    target_id = body.target_entity_id if body.target_entity_id is not None else body.target_id
    if source_id is None or target_id is None:
        raise HTTPException(400, "source_entity_id and target_entity_id are required")
    try:
        merged = await canon_store.merge_entities(db, session_id, source_id, target_id)
        await db.commit()
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return canon_store._serialize_entity(merged, include_intimate=True)


@router.get("/api/sessions/{session_id}/arcs")
async def list_plot_arcs(
    session_id: int,
    status: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> list[dict[str, Any]]:
    await _require_session(db, session_id)
    entities = (
        await db.execute(
            select(StoryEntity).where(StoryEntity.session_id == session_id)
        )
    ).scalars().all()
    entity_map = {entity.id: entity for entity in entities}

    query = select(PlotArc).where(PlotArc.session_id == session_id)
    if status:
        query = query.where(PlotArc.status == status)
    arcs = (await db.execute(query.order_by(PlotArc.id.asc()))).scalars().all()
    return [canon_store._serialize_arc(arc, entity_map) for arc in arcs]


@router.post("/api/sessions/{session_id}/arcs", status_code=201)
async def create_or_update_plot_arc(
    session_id: int,
    body: PlotArcCreateIn,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    session = await _require_session(db, session_id)
    branch = session.current_branch or "main"
    world = await canon_store.get_world_snapshot(db, session_id, branch=branch)
    turn_number = int(world.get("turn_number") or 0)
    await canon_store.apply_state_delta(
        db,
        session_id,
        turn_number,
        {
            "arc_updates": [
                {
                    "title": body.title,
                    "arc_type": body.arc_type,
                    "objective": body.objective,
                    "current_stage": body.current_stage,
                    "status": body.status,
                    "stakes": body.stakes,
                    "involved_entities": body.involved_entities,
                    "due_trigger": body.due_trigger,
                }
            ]
        },
        branch=branch,
    )
    await db.commit()
    arc = (
        await db.execute(
            select(PlotArc).where(
                PlotArc.session_id == session_id,
                PlotArc.title == body.title,
            )
        )
    ).scalar_one_or_none()
    if arc is None:
        raise HTTPException(500, "Failed to persist plot arc")
    entities = (
        await db.execute(
            select(StoryEntity).where(StoryEntity.session_id == session_id)
        )
    ).scalars().all()
    return canon_store._serialize_arc(arc, {entity.id: entity for entity in entities})


@router.get("/api/sessions/{session_id}/search")
async def search_canon_endpoint(
    session_id: int,
    q: str = Query(..., min_length=1),
    limit: int = Query(default=5, ge=1, le=50),
    doc_type: list[str] | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    await _require_session(db, session_id)
    hits = await canon_store.search_canon(
        db, session_id, q, limit=limit, doc_types=doc_type
    )
    return {"session_id": session_id, "query": q, "results": hits}


@router.get("/api/sessions/{session_id}/roles")
async def get_session_roles(
    session_id: int,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    session = await _require_session(db, session_id)
    return {
        "session_id": session.id,
        "director_backend_id": session.director_backend_id,
        "plot_writer_backend_id": session.plot_writer_backend_id,
        "nsfw_writer_backend_id": session.nsfw_writer_backend_id,
        "archivist_backend_id": session.archivist_backend_id,
    }


@router.put("/api/sessions/{session_id}/roles")
@router.patch("/api/sessions/{session_id}/roles")
async def update_session_roles(
    session_id: int,
    body: BackendRolesUpdate,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    session = await _require_session(db, session_id)
    update_data = body.model_dump(exclude_unset=True)
    for field_name, backend_id in update_data.items():
        if backend_id is not None:
            backend = await db.get(Backend, backend_id)
            if backend is None:
                raise HTTPException(
                    404, f"Backend {backend_id} for {field_name} not found"
                )
        setattr(session, field_name, backend_id)
    await db.commit()
    await db.refresh(session)
    return {
        "session_id": session.id,
        "director_backend_id": session.director_backend_id,
        "plot_writer_backend_id": session.plot_writer_backend_id,
        "nsfw_writer_backend_id": session.nsfw_writer_backend_id,
        "archivist_backend_id": session.archivist_backend_id,
    }


@router.put("/api/backends/{backend_id}/profile", response_model=BackendOut)
@router.patch("/api/backends/{backend_id}/profile", response_model=BackendOut)
async def update_backend_profile(
    backend_id: int,
    body: BackendProfileUpdateIn,
    db: AsyncSession = Depends(get_db),
) -> BackendOut:
    backend = await db.get(Backend, backend_id)
    if backend is None:
        raise HTTPException(404, "Backend not found")
    if body.role_tags is not None:
        backend.role_tags = json.dumps(body.role_tags, ensure_ascii=False)
    if body.prompt_profile is not None:
        backend.prompt_profile = json.dumps(body.prompt_profile, ensure_ascii=False)
    await db.commit()
    await db.refresh(backend)
    return backend_row_to_out(backend)
