"""V3 Canon DB ORM tables sharing Base with app.models.tables."""

from __future__ import annotations

import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.tables import Base


class StoryTurn(Base):
    __tablename__ = "story_turns"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "branch",
            "turn_number",
            name="uq_story_turns_session_branch_turn",
        ),
        Index(
            "ix_story_turns_session_branch_turn",
            "session_id",
            "branch",
            "turn_number",
            unique=True,
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sessions.id"), nullable=False, index=True
    )
    branch: Mapped[str] = mapped_column(String(128), nullable=False, default="main")
    turn_number: Mapped[int] = mapped_column(Integer, nullable=False)
    user_raw: Mapped[str] = mapped_column(Text, default="")
    assistant_raw: Mapped[str] = mapped_column(Text, default="")
    canon_event_summary: Mapped[str] = mapped_column(Text, default="")
    scene_mode: Mapped[str] = mapped_column(String(32), default="plot")
    content_rating: Mapped[str] = mapped_column(String(32), default="sfw")
    in_game_time: Mapped[str] = mapped_column(String(256), default="")
    location: Mapped[str] = mapped_column(String(256), default="")
    present_entity_ids: Mapped[str] = mapped_column(Text, default="[]")
    plan_json: Mapped[str] = mapped_column(Text, default="{}")
    delta_json: Mapped[str] = mapped_column(Text, default="{}")
    action_suggestions: Mapped[str] = mapped_column(Text, default="[]")
    writer_model: Mapped[str] = mapped_column(String(256), default="")
    director_model: Mapped[str] = mapped_column(String(256), default="")
    msg_type: Mapped[str] = mapped_column(String(16), default="ic")
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, server_default=func.now()
    )


class StoryEntity(Base):
    __tablename__ = "story_entities"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "canonical_name",
            name="uq_story_entities_session_canonical_name",
        ),
        Index(
            "ix_story_entities_session_canonical_name",
            "session_id",
            "canonical_name",
            unique=True,
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sessions.id"), nullable=False, index=True
    )
    canonical_name: Mapped[str] = mapped_column(String(256), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(32), default="character")
    aliases_json: Mapped[str] = mapped_column(Text, default="[]")
    tier: Mapped[str] = mapped_column(String(32), default="supporting")
    static_card_json: Mapped[str] = mapped_column(Text, default="{}")
    dynamic_state_json: Mapped[str] = mapped_column(Text, default="{}")
    intimate_profile: Mapped[str] = mapped_column(Text, default="")
    first_seen_turn: Mapped[int] = mapped_column(Integer, default=0)
    last_seen_turn: Mapped[int] = mapped_column(Integer, default=0)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class StoryRelationship(Base):
    __tablename__ = "story_relationships"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "source_entity_id",
            "target_entity_id",
            name="uq_story_relationships_session_pair",
        ),
        Index(
            "ix_story_relationships_session_pair",
            "session_id",
            "source_entity_id",
            "target_entity_id",
            unique=True,
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sessions.id"), nullable=False, index=True
    )
    source_entity_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("story_entities.id"), nullable=False
    )
    target_entity_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("story_entities.id"), nullable=False
    )
    relation_type: Mapped[str] = mapped_column(String(64), default="acquaintance")
    affection: Mapped[int] = mapped_column(Integer, default=50)
    trust: Mapped[int] = mapped_column(Integer, default=50)
    tension: Mapped[int] = mapped_column(Integer, default=20)
    power_dynamic: Mapped[str] = mapped_column(String(64), default="balanced")
    stance_summary: Mapped[str] = mapped_column(Text, default="")
    last_updated_turn: Mapped[int] = mapped_column(Integer, default=0)


class KnowledgeItem(Base):
    __tablename__ = "knowledge_items"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "fact_key",
            name="uq_knowledge_items_session_fact_key",
        ),
        Index(
            "ix_knowledge_items_session_fact_key",
            "session_id",
            "fact_key",
            unique=True,
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sessions.id"), nullable=False, index=True
    )
    fact_key: Mapped[str] = mapped_column(String(256), nullable=False)
    fact_text: Mapped[str] = mapped_column(Text, default="")
    secret_level: Mapped[str] = mapped_column(String(32), default="public")
    known_by_json: Mapped[str] = mapped_column(Text, default="[]")
    unknown_by_json: Mapped[str] = mapped_column(Text, default="[]")
    source_turn: Mapped[int] = mapped_column(Integer, default=0)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class PlotArc(Base):
    __tablename__ = "plot_arcs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sessions.id"), nullable=False, index=True
    )
    arc_type: Mapped[str] = mapped_column(String(32), default="sub_quest")
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    objective: Mapped[str] = mapped_column(Text, default="")
    current_stage: Mapped[str] = mapped_column(String(128), default="open")
    status: Mapped[str] = mapped_column(String(32), default="active")
    stakes: Mapped[str] = mapped_column(Text, default="")
    involved_entities_json: Mapped[str] = mapped_column(Text, default="[]")
    due_trigger: Mapped[str] = mapped_column(Text, default="")
    created_turn: Mapped[int] = mapped_column(Integer, default=0)
    last_touched_turn: Mapped[int] = mapped_column(Integer, default=0)
    evidence_quote: Mapped[str] = mapped_column(Text, default="")


class InventoryItem(Base):
    __tablename__ = "inventory_items"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "item_key",
            name="uq_inventory_items_session_item_key",
        ),
        Index(
            "ix_inventory_items_session_item_key",
            "session_id",
            "item_key",
            unique=True,
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sessions.id"), nullable=False, index=True
    )
    owner_entity_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("story_entities.id"), nullable=True
    )
    item_key: Mapped[str] = mapped_column(String(256), nullable=False)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    category: Mapped[str] = mapped_column(String(32), default="item")
    quantity: Mapped[float] = mapped_column(Float, default=1.0)
    unit: Mapped[str] = mapped_column(String(64), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    last_updated_turn: Mapped[int] = mapped_column(Integer, default=0)


class StoryEpisode(Base):
    __tablename__ = "story_episodes"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "branch",
            "episode_number",
            name="uq_story_episodes_session_branch_episode",
        ),
        Index(
            "ix_story_episodes_session_branch_episode",
            "session_id",
            "branch",
            "episode_number",
            unique=True,
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sessions.id"), nullable=False, index=True
    )
    branch: Mapped[str] = mapped_column(String(128), nullable=False, default="main")
    episode_number: Mapped[int] = mapped_column(Integer, nullable=False)
    start_turn: Mapped[int] = mapped_column(Integer, default=1)
    end_turn: Mapped[int] = mapped_column(Integer, default=1)
    title: Mapped[str] = mapped_column(String(256), default="")
    summary_sfw: Mapped[str] = mapped_column(Text, default="")
    state_changes: Mapped[str] = mapped_column(Text, default="")
    foreshadowing: Mapped[str] = mapped_column(Text, default="")
    entities_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, server_default=func.now()
    )


class WorldStateSnapshot(Base):
    __tablename__ = "world_state_snapshots"
    __table_args__ = (
        Index(
            "ix_world_state_snapshots_session_branch_turn",
            "session_id",
            "branch",
            "turn_number",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sessions.id"), nullable=False, index=True
    )
    branch: Mapped[str] = mapped_column(String(128), nullable=False, default="main")
    turn_number: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    label: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    in_game_time: Mapped[str] = mapped_column(String(256), default="")
    location: Mapped[str] = mapped_column(String(256), default="")
    present_entity_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    pacing_phase: Mapped[str] = mapped_column(String(32), default="calm")
    stagnation_count: Mapped[int] = mapped_column(Integer, default=0)
    tension_level: Mapped[int] = mapped_column(Integer, default=20)
    overall_summary_sfw: Mapped[str] = mapped_column(Text, default="")
    state_blob_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, server_default=func.now()
    )


class DirectorNote(Base):
    __tablename__ = "director_notes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sessions.id"), nullable=False, index=True
    )
    content: Mapped[str] = mapped_column(Text, default="")
    remaining_turns: Mapped[int] = mapped_column(Integer, default=3)
    created_turn: Mapped[int] = mapped_column(Integer, default=0)
    active: Mapped[bool] = mapped_column(Boolean, default=True)


__all__ = [
    "DirectorNote",
    "InventoryItem",
    "KnowledgeItem",
    "PlotArc",
    "StoryEntity",
    "StoryEpisode",
    "StoryRelationship",
    "StoryTurn",
    "WorldStateSnapshot",
]