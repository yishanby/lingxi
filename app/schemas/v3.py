"""Pydantic V3 schemas for Three-Brain orchestration, scene routing, and gameplay HUD."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

SceneMode = Literal["plot", "daily", "conflict", "intimate"]
ContentRating = Literal["sfw", "suggestive", "explicit"]
PacingPhase = Literal["calm", "rising", "climax", "aftermath"]
DiceOutcome = Literal[
    "critical_success",
    "success",
    "success_with_cost",
    "failure_with_twist",
]
ForcedMode = Literal["auto", "plot", "daily", "conflict", "intimate"]


class ActionSuggestion(BaseModel):
    label: str = Field(..., min_length=1, max_length=64)
    action: str = Field(..., min_length=1, max_length=300)


class DiceCheckSpec(BaseModel):
    skill: str = Field(..., min_length=1, max_length=80)
    difficulty: int = Field(default=12, ge=1, le=20)
    modifier: int = Field(default=0, ge=-10, le=10)
    reason: str = Field(default="", max_length=300)


class DiceResult(BaseModel):
    skill: str = Field(..., min_length=1, max_length=80)
    roll: int = Field(..., ge=1, le=20)
    modifier: int = Field(default=0)
    total: int
    difficulty: int = Field(..., ge=1, le=20)
    outcome: DiceOutcome
    narrative_directive: str = ""


class TurnPlan(BaseModel):
    scene_mode: SceneMode = "plot"
    content_rating: ContentRating = "sfw"
    pacing_phase: PacingPhase = "rising"
    time_advance: str = ""
    location_transition: str = ""
    active_speakers: list[str] = Field(default_factory=list)
    entrances: list[dict[str, str]] = Field(default_factory=list)
    exits: list[str] = Field(default_factory=list)
    beats: list[str] = Field(default_factory=list)
    arc_focus: str = ""
    world_event_hook: str = ""
    must_preserve_facts: list[str] = Field(default_factory=list)
    must_not_leak: list[str] = Field(default_factory=list)
    contradictions_to_avoid: list[str] = Field(default_factory=list)
    dice_check: DiceCheckSpec | None = None
    action_suggestions: list[dict[str, str]] = Field(default_factory=list)
    writer_tone_notes: str = ""
    guardrail_warnings: list[str] = Field(default_factory=list)
    unknown_entities: list[str] = Field(default_factory=list)

    @field_validator("action_suggestions", mode="before")
    @classmethod
    def _coerce_action_suggestions(cls, value: Any) -> list[dict[str, str]]:
        if not value or not isinstance(value, list):
            return []
        normalized: list[dict[str, str]] = []
        for item in value:
            if isinstance(item, ActionSuggestion):
                normalized.append({"label": item.label, "action": item.action})
            elif isinstance(item, dict):
                label = str(item.get("label") or "").strip()
                action = str(item.get("action") or "").strip()
                if label and action:
                    normalized.append({"label": label[:64], "action": action[:300]})
            elif isinstance(item, str) and item.strip():
                text = item.strip()
                normalized.append({"label": text[:20], "action": text[:300]})
            if len(normalized) >= 3:
                break
        return normalized

    @field_validator("entrances", mode="before")
    @classmethod
    def _coerce_entrances(cls, value: Any) -> list[dict[str, str]]:
        if not value or not isinstance(value, list):
            return []
        normalized: list[dict[str, str]] = []
        for item in value:
            if isinstance(item, dict):
                name = str(item.get("name") or "").strip()
                entrance_action = str(
                    item.get("entrance_action") or item.get("action") or ""
                ).strip()
                if name:
                    normalized.append(
                        {"name": name, "entrance_action": entrance_action}
                    )
            elif isinstance(item, str) and item.strip():
                normalized.append({"name": item.strip(), "entrance_action": ""})
        return normalized

    @field_validator(
        "active_speakers",
        "exits",
        "beats",
        "must_preserve_facts",
        "must_not_leak",
        "contradictions_to_avoid",
        "guardrail_warnings",
        "unknown_entities",
        mode="before",
    )
    @classmethod
    def _coerce_string_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            text = value.strip()
            return [text] if text else []
        if not isinstance(value, list):
            return []
        result: list[str] = []
        for item in value:
            text = str(item).strip()
            if text:
                result.append(text)
        return result


class StateDelta(BaseModel):
    canon_event_summary: str
    in_game_time: str = ""
    location: str = ""
    present_entities: list[str] = Field(default_factory=list)
    entity_updates: list[dict[str, Any]] = Field(default_factory=list)
    relationship_deltas: list[dict[str, Any]] = Field(default_factory=list)
    knowledge_updates: list[dict[str, Any]] = Field(default_factory=list)
    arc_updates: list[dict[str, Any]] = Field(default_factory=list)
    inventory_deltas: list[dict[str, Any]] = Field(default_factory=list)
    offscreen_moves: list[dict[str, str]] = Field(default_factory=list)

    @field_validator("present_entities", mode="before")
    @classmethod
    def _coerce_present_entities(cls, value: Any) -> list[str]:
        if not value:
            return []
        if isinstance(value, str):
            text = value.strip()
            return [text] if text else []
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    @field_validator(
        "entity_updates",
        "relationship_deltas",
        "knowledge_updates",
        "arc_updates",
        "inventory_deltas",
        mode="before",
    )
    @classmethod
    def _coerce_dict_list(cls, value: Any) -> list[dict[str, Any]]:
        if not value or not isinstance(value, list):
            return []
        return [dict(item) for item in value if isinstance(item, dict)]

    @field_validator("offscreen_moves", mode="before")
    @classmethod
    def _coerce_offscreen_moves(cls, value: Any) -> list[dict[str, str]]:
        if not value or not isinstance(value, list):
            return []
        normalized: list[dict[str, str]] = []
        for item in value:
            if isinstance(item, dict):
                normalized.append(
                    {str(key): str(val) for key, val in item.items() if val is not None}
                )
        return normalized


class HudOut(BaseModel):
    session_id: int
    branch_id: str = "main"
    turn_number: int = 0
    in_game_time: str = ""
    location: str = ""
    scene_mode: SceneMode = "plot"
    pacing_phase: PacingPhase = "calm"
    stagnation_count: int = 0
    forced_mode: ForcedMode = "auto"
    present_entities: list[dict[str, Any]] = Field(default_factory=list)
    active_arcs: list[dict[str, Any]] = Field(default_factory=list)
    relationships: list[dict[str, Any]] = Field(default_factory=list)
    inventory: list[dict[str, Any]] = Field(default_factory=list)
    recent_canon_events: list[dict[str, Any]] = Field(default_factory=list)
    action_suggestions: list[ActionSuggestion] = Field(default_factory=list)
    last_dice_result: DiceResult | None = None
    director_notes: list[str] = Field(default_factory=list)
    writer_role: str = "plot_writer"


class BranchCreateIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    from_branch_id: str | None = None
    from_turn_number: int | None = Field(default=None, ge=0)
    description: str = Field(default="", max_length=500)


class CheckpointIn(BaseModel):
    label: str = Field(..., min_length=1, max_length=120)
    turn_number: int | None = Field(default=None, ge=0)
    notes: str = Field(default="", max_length=500)


class DirectorNoteIn(BaseModel):
    note: str = Field(..., min_length=1, max_length=1000)
    persist: bool = True
    clear_existing: bool = False


class BackendRolesUpdate(BaseModel):
    director_backend_id: int | None = None
    plot_writer_backend_id: int | None = None
    nsfw_writer_backend_id: int | None = None
    archivist_backend_id: int | None = None
