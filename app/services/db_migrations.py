"""Transactional SQLite schema migrations used during application startup."""

from __future__ import annotations

import logging

from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

logger = logging.getLogger(__name__)

_SESSIONS_MIGRATION_TABLE = "sessions__md_v2_migration"
_CREATE_SESSIONS_SQL = f"""
CREATE TABLE {_SESSIONS_MIGRATION_TABLE} (
    id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    character_id INTEGER NOT NULL,
    worldbook_ids TEXT NOT NULL,
    feishu_chat_id VARCHAR(256),
    user_id VARCHAR(256),
    persona_id INTEGER,
    user_name VARCHAR(256) NOT NULL,
    user_persona TEXT NOT NULL,
    messages TEXT,
    summary TEXT NOT NULL,
    summary_up_to INTEGER NOT NULL,
    backend_id INTEGER,
    status VARCHAR(32) NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
    FOREIGN KEY(character_id) REFERENCES characters (id),
    FOREIGN KEY(persona_id) REFERENCES personas (id),
    FOREIGN KEY(backend_id) REFERENCES backends (id)
)
"""

_V3_SESSIONS_COLUMNS: tuple[tuple[str, str], ...] = (
    ("scene_mode", "VARCHAR(32) NOT NULL DEFAULT 'auto'"),
    ("director_backend_id", "INTEGER"),
    ("plot_writer_backend_id", "INTEGER"),
    ("nsfw_writer_backend_id", "INTEGER"),
    ("archivist_backend_id", "INTEGER"),
    ("current_branch", "VARCHAR(128) NOT NULL DEFAULT 'main'"),
)

_V3_BACKENDS_COLUMNS: tuple[tuple[str, str], ...] = (
    ("role_tags", "TEXT NOT NULL DEFAULT '[]'"),
    ("prompt_profile", "TEXT NOT NULL DEFAULT '{}'"),
)

_V3_TABLE_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS story_turns (
        id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        branch VARCHAR(128) NOT NULL DEFAULT 'main',
        turn_number INTEGER NOT NULL,
        user_raw TEXT NOT NULL DEFAULT '',
        assistant_raw TEXT NOT NULL DEFAULT '',
        canon_event_summary TEXT NOT NULL DEFAULT '',
        scene_mode VARCHAR(32) NOT NULL DEFAULT 'plot',
        content_rating VARCHAR(32) NOT NULL DEFAULT 'sfw',
        in_game_time VARCHAR(256) NOT NULL DEFAULT '',
        location VARCHAR(256) NOT NULL DEFAULT '',
        present_entity_ids TEXT NOT NULL DEFAULT '[]',
        plan_json TEXT NOT NULL DEFAULT '{}',
        delta_json TEXT NOT NULL DEFAULT '{}',
        action_suggestions TEXT NOT NULL DEFAULT '[]',
        writer_model VARCHAR(256) NOT NULL DEFAULT '',
        director_model VARCHAR(256) NOT NULL DEFAULT '',
        msg_type VARCHAR(16) NOT NULL DEFAULT 'ic',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
        FOREIGN KEY(session_id) REFERENCES sessions (id),
        CONSTRAINT uq_story_turns_session_branch_turn UNIQUE (session_id, branch, turn_number)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_story_turns_session_id ON story_turns (session_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS ix_story_turns_session_branch_turn ON story_turns (session_id, branch, turn_number)",
    """
    CREATE TABLE IF NOT EXISTS story_entities (
        id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        canonical_name VARCHAR(256) NOT NULL,
        entity_type VARCHAR(32) NOT NULL DEFAULT 'character',
        aliases_json TEXT NOT NULL DEFAULT '[]',
        tier VARCHAR(32) NOT NULL DEFAULT 'supporting',
        static_card_json TEXT NOT NULL DEFAULT '{}',
        dynamic_state_json TEXT NOT NULL DEFAULT '{}',
        intimate_profile TEXT NOT NULL DEFAULT '',
        first_seen_turn INTEGER NOT NULL DEFAULT 0,
        last_seen_turn INTEGER NOT NULL DEFAULT 0,
        is_active BOOLEAN NOT NULL DEFAULT 1,
        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
        FOREIGN KEY(session_id) REFERENCES sessions (id),
        CONSTRAINT uq_story_entities_session_canonical_name UNIQUE (session_id, canonical_name)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_story_entities_session_id ON story_entities (session_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS ix_story_entities_session_canonical_name ON story_entities (session_id, canonical_name)",
    """
    CREATE TABLE IF NOT EXISTS story_relationships (
        id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        source_entity_id INTEGER NOT NULL,
        target_entity_id INTEGER NOT NULL,
        relation_type VARCHAR(64) NOT NULL DEFAULT 'acquaintance',
        affection INTEGER NOT NULL DEFAULT 50,
        trust INTEGER NOT NULL DEFAULT 50,
        tension INTEGER NOT NULL DEFAULT 20,
        power_dynamic VARCHAR(64) NOT NULL DEFAULT 'balanced',
        stance_summary TEXT NOT NULL DEFAULT '',
        last_updated_turn INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY(session_id) REFERENCES sessions (id),
        FOREIGN KEY(source_entity_id) REFERENCES story_entities (id),
        FOREIGN KEY(target_entity_id) REFERENCES story_entities (id),
        CONSTRAINT uq_story_relationships_session_pair UNIQUE (session_id, source_entity_id, target_entity_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_story_relationships_session_id ON story_relationships (session_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS ix_story_relationships_session_pair ON story_relationships (session_id, source_entity_id, target_entity_id)",
    """
    CREATE TABLE IF NOT EXISTS knowledge_items (
        id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        fact_key VARCHAR(256) NOT NULL,
        fact_text TEXT NOT NULL DEFAULT '',
        secret_level VARCHAR(32) NOT NULL DEFAULT 'public',
        known_by_json TEXT NOT NULL DEFAULT '[]',
        unknown_by_json TEXT NOT NULL DEFAULT '[]',
        source_turn INTEGER NOT NULL DEFAULT 0,
        is_active BOOLEAN NOT NULL DEFAULT 1,
        FOREIGN KEY(session_id) REFERENCES sessions (id),
        CONSTRAINT uq_knowledge_items_session_fact_key UNIQUE (session_id, fact_key)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_knowledge_items_session_id ON knowledge_items (session_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS ix_knowledge_items_session_fact_key ON knowledge_items (session_id, fact_key)",
    """
    CREATE TABLE IF NOT EXISTS plot_arcs (
        id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        arc_type VARCHAR(32) NOT NULL DEFAULT 'sub_quest',
        title VARCHAR(256) NOT NULL,
        objective TEXT NOT NULL DEFAULT '',
        current_stage VARCHAR(128) NOT NULL DEFAULT 'open',
        status VARCHAR(32) NOT NULL DEFAULT 'active',
        stakes TEXT NOT NULL DEFAULT '',
        involved_entities_json TEXT NOT NULL DEFAULT '[]',
        due_trigger TEXT NOT NULL DEFAULT '',
        created_turn INTEGER NOT NULL DEFAULT 0,
        last_touched_turn INTEGER NOT NULL DEFAULT 0,
        evidence_quote TEXT NOT NULL DEFAULT '',
        FOREIGN KEY(session_id) REFERENCES sessions (id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_plot_arcs_session_id ON plot_arcs (session_id)",
    """
    CREATE TABLE IF NOT EXISTS inventory_items (
        id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        owner_entity_id INTEGER,
        item_key VARCHAR(256) NOT NULL,
        name VARCHAR(256) NOT NULL,
        category VARCHAR(32) NOT NULL DEFAULT 'item',
        quantity FLOAT NOT NULL DEFAULT 1.0,
        unit VARCHAR(64) NOT NULL DEFAULT '',
        description TEXT NOT NULL DEFAULT '',
        last_updated_turn INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY(session_id) REFERENCES sessions (id),
        FOREIGN KEY(owner_entity_id) REFERENCES story_entities (id),
        CONSTRAINT uq_inventory_items_session_item_key UNIQUE (session_id, item_key)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_inventory_items_session_id ON inventory_items (session_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS ix_inventory_items_session_item_key ON inventory_items (session_id, item_key)",
    """
    CREATE TABLE IF NOT EXISTS story_episodes (
        id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        branch VARCHAR(128) NOT NULL DEFAULT 'main',
        episode_number INTEGER NOT NULL,
        start_turn INTEGER NOT NULL DEFAULT 1,
        end_turn INTEGER NOT NULL DEFAULT 1,
        title VARCHAR(256) NOT NULL DEFAULT '',
        summary_sfw TEXT NOT NULL DEFAULT '',
        state_changes TEXT NOT NULL DEFAULT '',
        foreshadowing TEXT NOT NULL DEFAULT '',
        entities_json TEXT NOT NULL DEFAULT '[]',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
        FOREIGN KEY(session_id) REFERENCES sessions (id),
        CONSTRAINT uq_story_episodes_session_branch_episode UNIQUE (session_id, branch, episode_number)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_story_episodes_session_id ON story_episodes (session_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS ix_story_episodes_session_branch_episode ON story_episodes (session_id, branch, episode_number)",
    """
    CREATE TABLE IF NOT EXISTS world_state_snapshots (
        id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        branch VARCHAR(128) NOT NULL DEFAULT 'main',
        turn_number INTEGER NOT NULL DEFAULT 0,
        label VARCHAR(128),
        in_game_time VARCHAR(256) NOT NULL DEFAULT '',
        location VARCHAR(256) NOT NULL DEFAULT '',
        present_entity_ids_json TEXT NOT NULL DEFAULT '[]',
        pacing_phase VARCHAR(32) NOT NULL DEFAULT 'calm',
        stagnation_count INTEGER NOT NULL DEFAULT 0,
        tension_level INTEGER NOT NULL DEFAULT 20,
        overall_summary_sfw TEXT NOT NULL DEFAULT '',
        state_blob_json TEXT NOT NULL DEFAULT '{}',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
        FOREIGN KEY(session_id) REFERENCES sessions (id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_world_state_snapshots_session_id ON world_state_snapshots (session_id)",
    "CREATE INDEX IF NOT EXISTS ix_world_state_snapshots_session_branch_turn ON world_state_snapshots (session_id, branch, turn_number)",
    """
    CREATE TABLE IF NOT EXISTS director_notes (
        id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        content TEXT NOT NULL DEFAULT '',
        remaining_turns INTEGER NOT NULL DEFAULT 3,
        created_turn INTEGER NOT NULL DEFAULT 0,
        active BOOLEAN NOT NULL DEFAULT 1,
        FOREIGN KEY(session_id) REFERENCES sessions (id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_director_notes_session_id ON director_notes (session_id)",
)

_CREATE_FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS story_search_fts USING fts5(
    session_id UNINDEXED,
    doc_type UNINDEXED,
    ref_id UNINDEXED,
    title,
    body,
    tokenize='unicode61'
)
"""


async def _table_info(
    conn: AsyncConnection, table_name: str = "sessions"
) -> dict[str, tuple]:
    rows = (
        await conn.execute(text(f"PRAGMA table_info({table_name})"))
    ).fetchall()
    return {str(row[1]): tuple(row) for row in rows}


async def _sessions_sql(conn: AsyncConnection) -> str:
    value = (
        await conn.execute(
            text(
                "SELECT sql FROM sqlite_master "
                "WHERE type='table' AND name='sessions'"
            )
        )
    ).scalar_one_or_none()
    return str(value or "")


async def _migrate_sessions(conn: AsyncConnection) -> None:
    columns = await _table_info(conn, "sessions")
    if not columns:
        return

    if "summary" not in columns:
        await conn.execute(
            text(
                "ALTER TABLE sessions "
                "ADD COLUMN summary TEXT NOT NULL DEFAULT ''"
            )
        )
    if "summary_up_to" not in columns:
        await conn.execute(
            text(
                "ALTER TABLE sessions "
                "ADD COLUMN summary_up_to INTEGER NOT NULL DEFAULT 0"
            )
        )

    columns = await _table_info(conn, "sessions")
    messages_nullable = columns["messages"][3] == 0
    has_autoincrement = "AUTOINCREMENT" in (await _sessions_sql(conn)).upper()
    if not messages_nullable or not has_autoincrement:
        await conn.execute(text(f"DROP TABLE IF EXISTS {_SESSIONS_MIGRATION_TABLE}"))
        await conn.execute(text(_CREATE_SESSIONS_SQL))
        await conn.execute(
            text(
                f"""
                INSERT INTO {_SESSIONS_MIGRATION_TABLE} (
                    id, character_id, worldbook_ids, feishu_chat_id, user_id,
                    persona_id, user_name, user_persona, messages, summary,
                    summary_up_to, backend_id, status, created_at
                )
                SELECT
                    id, character_id, worldbook_ids, feishu_chat_id, user_id,
                    persona_id, user_name, user_persona, messages,
                    COALESCE(summary, ''), COALESCE(summary_up_to, 0),
                    backend_id, status, created_at
                FROM sessions
                """
            )
        )
        await conn.execute(text("DROP TABLE sessions"))
        await conn.execute(
            text(f"ALTER TABLE {_SESSIONS_MIGRATION_TABLE} RENAME TO sessions")
        )

    await conn.execute(
        text(
            "CREATE INDEX IF NOT EXISTS ix_sessions_feishu_chat_id "
            "ON sessions (feishu_chat_id)"
        )
    )
    violations = (await conn.execute(text("PRAGMA foreign_key_check"))).fetchall()
    if violations:
        raise RuntimeError("database foreign key check failed")


async def _migrate_v3_columns(conn: AsyncConnection) -> None:
    session_columns = await _table_info(conn, "sessions")
    if session_columns:
        for column_name, column_def in _V3_SESSIONS_COLUMNS:
            if column_name not in session_columns:
                await conn.execute(
                    text(
                        f"ALTER TABLE sessions ADD COLUMN {column_name} {column_def}"
                    )
                )

    backend_columns = await _table_info(conn, "backends")
    if backend_columns:
        for column_name, column_def in _V3_BACKENDS_COLUMNS:
            if column_name not in backend_columns:
                await conn.execute(
                    text(
                        f"ALTER TABLE backends ADD COLUMN {column_name} {column_def}"
                    )
                )


async def _create_v3_tables(conn: AsyncConnection) -> None:
    for statement in _V3_TABLE_STATEMENTS:
        await conn.execute(text(statement))


async def _create_fts_tables(conn: AsyncConnection) -> bool:
    try:
        await conn.execute(text(_CREATE_FTS_SQL))
        return True
    except OperationalError as exc:
        logger.warning("SQLite FTS5 unavailable; falling back to LIKE search: %s", exc)
        return False


async def migrate_database(engine: AsyncEngine) -> None:
    """Idempotently migrate SQLite tables without exposing a partial rebuild."""
    async with engine.connect() as conn:
        foreign_keys = int(
            (await conn.execute(text("PRAGMA foreign_keys"))).scalar_one()
        )
        await conn.commit()
        if foreign_keys:
            await conn.execute(text("PRAGMA foreign_keys=OFF"))
            await conn.commit()
        try:
            await conn.exec_driver_sql("BEGIN IMMEDIATE")
            try:
                await _migrate_sessions(conn)
                await _migrate_v3_columns(conn)
                await _create_v3_tables(conn)
                await _create_fts_tables(conn)
                violations = (
                    await conn.execute(text("PRAGMA foreign_key_check"))
                ).fetchall()
                if violations:
                    raise RuntimeError("database foreign key check failed")
            except BaseException:
                await conn.rollback()
                raise
            else:
                await conn.commit()
        finally:
            if conn.in_transaction():
                await conn.rollback()
            await conn.execute(
                text(f"PRAGMA foreign_keys={'ON' if foreign_keys else 'OFF'}")
            )
            await conn.commit()