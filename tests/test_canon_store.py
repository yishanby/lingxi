from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import Settings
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
from app.models.tables import Backend, Base, Character, Session
from app.services.canon_store import CanonStore, expand_cjk_bigrams
from app.services.db_migrations import migrate_database
from app.services.md_store import MarkdownMemoryStore
from app.services.prompt_policy import (
    REQUIRED_OPENING,
    PromptProfile,
    build_invariant_prompt,
    build_writer_invariant,
    parse_prompt_profile,
)


async def _setup_db(tmp_path: Path, name: str = "canon.db") -> tuple[AsyncEngine, async_sessionmaker[AsyncSession], int]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / name}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await migrate_database(engine)

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as db:
        char = Character(name="林清秋")
        db.add(char)
        await db.flush()
        session = Session(
            character_id=char.id,
            worldbook_ids="[]",
            user_name="沈砚",
            user_persona="落魄书生",
            messages=None,
            summary="",
            summary_up_to=0,
            status="active",
        )
        db.add(session)
        await db.commit()
        session_id = session.id

    return engine, factory, session_id


def test_v3_settings_preserve_legacy_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_key in (
        "REPLY_TOKEN_RESERVE",
        "DUAL_MODEL_ENABLED",
        "PLOT_PLANNER_BACKEND_ID",
        "BACKGROUND_BACKEND_ID",
        "V3_ENGINE_ENABLED",
        "DIRECTOR_BACKEND_ID",
        "PLOT_WRITER_BACKEND_ID",
        "NSFW_WRITER_BACKEND_ID",
        "ARCHIVIST_BACKEND_ID",
        "DIRECTOR_MAX_OUTPUT_TOKENS",
        "ARCHIVIST_MAX_OUTPUT_TOKENS",
        "PACING_STAGNATION_TURNS",
        "WORLD_TICK_INTERVAL_TURNS",
        "ENABLE_ACTION_SUGGESTIONS",
        "ENABLE_DICE_CHECKS",
        "CANON_EPISODE_SIZE_TURNS",
        "DEFAULT_SCENE_MODE",
    ):
        monkeypatch.delenv(env_key, raising=False)
    cfg = Settings(_env_file=None)
    assert cfg.reply_token_reserve == 4096
    assert cfg.dual_model_enabled is False
    assert cfg.plot_planner_backend_id is None
    assert cfg.v3_engine_enabled is True
    assert cfg.director_backend_id is None
    assert cfg.plot_writer_backend_id is None
    assert cfg.nsfw_writer_backend_id is None
    assert cfg.archivist_backend_id is None
    assert cfg.director_max_output_tokens == 1800
    assert cfg.archivist_max_output_tokens == 1600
    assert cfg.pacing_stagnation_turns == 3
    assert cfg.world_tick_interval_turns == 6
    assert cfg.enable_action_suggestions is True
    assert cfg.enable_dice_checks is True
    assert cfg.canon_episode_size_turns == 10
    assert cfg.default_scene_mode == "auto"

    fallback_cfg = Settings(
        _env_file=None,
        plot_planner_backend_id=7,
        background_backend_id=2,
    )
    assert fallback_cfg.resolved_director_backend_id == 7
    assert fallback_cfg.resolved_archivist_backend_id == 2
    explicit_cfg = Settings(
        _env_file=None,
        plot_planner_backend_id=7,
        background_backend_id=2,
        director_backend_id=9,
        archivist_backend_id=10,
    )
    assert explicit_cfg.resolved_director_backend_id == 9
    assert explicit_cfg.resolved_archivist_backend_id == 10


@pytest.mark.asyncio
async def test_v3_migration_idempotency_from_legacy_schema(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'legacy_v3.db'}")
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE TABLE characters (id INTEGER PRIMARY KEY)"))
            await conn.execute(text("CREATE TABLE personas (id INTEGER PRIMARY KEY)"))
            await conn.execute(
                text(
                    """
                    CREATE TABLE backends (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name VARCHAR(256) NOT NULL,
                        provider VARCHAR(64) NOT NULL,
                        api_key TEXT NOT NULL DEFAULT '',
                        model VARCHAR(256) NOT NULL DEFAULT '',
                        base_url TEXT NOT NULL DEFAULT '',
                        params TEXT NOT NULL DEFAULT '{}',
                        is_default BOOLEAN NOT NULL DEFAULT 0
                    )
                    """
                )
            )
            await conn.execute(
                text(
                    """
                    CREATE TABLE sessions (
                        id INTEGER NOT NULL,
                        character_id INTEGER NOT NULL,
                        worldbook_ids TEXT NOT NULL,
                        feishu_chat_id VARCHAR(256),
                        user_id VARCHAR(256),
                        persona_id INTEGER,
                        user_name VARCHAR(256) NOT NULL,
                        user_persona TEXT NOT NULL,
                        messages TEXT NOT NULL,
                        backend_id INTEGER,
                        status VARCHAR(32) NOT NULL,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                        PRIMARY KEY (id),
                        FOREIGN KEY(character_id) REFERENCES characters (id),
                        FOREIGN KEY(persona_id) REFERENCES personas (id),
                        FOREIGN KEY(backend_id) REFERENCES backends (id)
                    )
                    """
                )
            )
            await conn.execute(text("INSERT INTO characters (id) VALUES (1)"))
            await conn.execute(
                text(
                    "INSERT INTO backends (name, provider, model) "
                    "VALUES ('default', 'openai', 'gpt-4o')"
                )
            )
            await conn.execute(
                text(
                    "INSERT INTO sessions ("
                    "id, character_id, worldbook_ids, user_name, user_persona, messages, status"
                    ") VALUES (1, 1, '[]', '主角', '', '[]', 'active')"
                )
            )

        await migrate_database(engine)
        await migrate_database(engine)

        async with engine.connect() as conn:
            session_cols = {
                row[1]
                for row in (await conn.execute(text("PRAGMA table_info(sessions)"))).fetchall()
            }
            backend_cols = {
                row[1]
                for row in (await conn.execute(text("PRAGMA table_info(backends)"))).fetchall()
            }
            tables = {
                row[0]
                for row in (
                    await conn.execute(
                        text("SELECT name FROM sqlite_master WHERE type='table'")
                    )
                ).fetchall()
            }
            assert {
                "scene_mode",
                "director_backend_id",
                "plot_writer_backend_id",
                "nsfw_writer_backend_id",
                "archivist_backend_id",
                "current_branch",
            }.issubset(session_cols)
            assert {"role_tags", "prompt_profile"}.issubset(backend_cols)
            assert {
                "story_turns",
                "story_entities",
                "story_relationships",
                "knowledge_items",
                "plot_arcs",
                "inventory_items",
                "story_episodes",
                "world_state_snapshots",
                "director_notes",
                "story_search_fts",
            }.issubset(tables)

            row = (
                await conn.execute(
                    text("SELECT scene_mode, current_branch FROM sessions WHERE id=1")
                )
            ).one()
            assert row == ("auto", "main")
            backend_row = (
                await conn.execute(
                    text("SELECT role_tags, prompt_profile FROM backends WHERE id=1")
                )
            ).one()
            assert backend_row == ("[]", "{}")
            assert (await conn.execute(text("PRAGMA foreign_key_check"))).fetchall() == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_entity_alias_resolution_dedup_and_merge(tmp_path: Path) -> None:
    engine, factory, session_id = await _setup_db(tmp_path, "entities.db")
    store = CanonStore()
    try:
        async with factory() as db:
            lin = await store.upsert_entity(
                db,
                session_id,
                "林清秋（升级档案）",
                aliases=["清秋", "林小姐"],
                tier="major",
                static_card={"identity": "藏书阁掌事"},
                dynamic_state={"mood": "平静"},
                turn_number=1,
            )
            assert lin.canonical_name == "林清秋"

            resolved_by_suffix = await store.resolve_entity(db, session_id, "林清秋(初次登场)")
            resolved_by_alias = await store.resolve_entity(db, session_id, "清秋")
            assert resolved_by_suffix is not None and resolved_by_suffix.id == lin.id
            assert resolved_by_alias is not None and resolved_by_alias.id == lin.id

            updated = await store.upsert_entity(
                db,
                session_id,
                "清秋",
                dynamic_state={"outfit": "素色长裙", "mood": "欣喜"},
                intimate_profile="偏好轻声低语",
                turn_number=3,
            )
            assert updated.id == lin.id
            assert updated.last_seen_turn == 3
            assert json.loads(updated.dynamic_state_json)["outfit"] == "素色长裙"

            protagonist = await store.upsert_entity(
                db, session_id, "沈砚", tier="protagonist", turn_number=1
            )
            dup = await store.upsert_entity(
                db,
                session_id,
                "青衣剑客",
                aliases=["无名剑客"],
                static_card={"voice": "冷淡"},
                turn_number=2,
            )
            await store.apply_state_delta(
                db,
                session_id,
                turn_number=2,
                delta_dict={
                    "present_entities": [protagonist.id, dup.id],
                    "relationships": [
                        {
                            "source": protagonist.id,
                            "target": dup.id,
                            "relation_type": "ally",
                            "affection": 70,
                            "trust": 65,
                            "tension": 15,
                            "stance_summary": "并肩作战",
                        }
                    ],
                    "knowledge": [
                        {
                            "fact_key": "sword_origin",
                            "fact_text": "青衣剑客实为林清秋旧友",
                            "secret_level": "secret",
                            "known_by": [dup.id],
                            "unknown_by": [protagonist.id],
                        }
                    ],
                    "inventory": [
                        {
                            "item_key": "jade_pendant",
                            "name": "青玉佩",
                            "owner_entity_id": dup.id,
                            "quantity": 1,
                        }
                    ],
                },
            )
            await db.commit()

            merged = await store.merge_entities(db, session_id, dup.id, lin.id)
            await db.commit()

            assert merged.id == lin.id
            assert await db.get(StoryEntity, dup.id) is None
            assert "青衣剑客" in json.loads(merged.aliases_json)
            assert "无名剑客" in json.loads(merged.aliases_json)
            assert json.loads(merged.static_card_json)["voice"] == "冷淡"

            resolved_merged = await store.resolve_entity(db, session_id, "无名剑客")
            assert resolved_merged is not None and resolved_merged.id == lin.id

            rel = (
                await db.execute(
                    select(StoryRelationship).where(
                        StoryRelationship.session_id == session_id,
                        StoryRelationship.source_entity_id == protagonist.id,
                        StoryRelationship.target_entity_id == lin.id,
                    )
                )
            ).scalar_one()
            assert rel.affection == 70
            assert rel.stance_summary == "并肩作战"

            item = (
                await db.execute(
                    select(InventoryItem).where(
                        InventoryItem.session_id == session_id,
                        InventoryItem.item_key == "jade_pendant",
                    )
                )
            ).scalar_one()
            assert item.owner_entity_id == lin.id

            fact = (
                await db.execute(
                    select(KnowledgeItem).where(
                        KnowledgeItem.session_id == session_id,
                        KnowledgeItem.fact_key == "sword_origin",
                    )
                )
            ).scalar_one()
            assert lin.id in json.loads(fact.known_by_json)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_apply_state_delta_clamping_inventory_knowledge_arcs_and_hud(
    tmp_path: Path,
) -> None:
    engine, factory, session_id = await _setup_db(tmp_path, "delta.db")
    store = CanonStore()
    try:
        async with factory() as db:
            await store.apply_state_delta(
                db,
                session_id,
                turn_number=1,
                delta_dict={
                    "in_game_time": "秋夜·亥时",
                    "location": "姑苏烟雨茶楼",
                    "present_entities": ["沈砚", "林清秋"],
                    "pacing_phase": "rising",
                    "tension_level": 45,
                    "overall_summary_sfw": "沈砚与林清秋在姑苏茶楼密谈玉佩线索。",
                    "entities": [
                        {
                            "canonical_name": "沈砚",
                            "tier": "protagonist",
                            "dynamic_state": {"mood": "警觉", "outfit": "青衫"},
                        },
                        {
                            "canonical_name": "林清秋",
                            "tier": "major",
                            "dynamic_state": {"mood": "试探", "outfit": "月白披风"},
                        },
                    ],
                    "relationships": [
                        {
                            "source": "林清秋",
                            "target": "沈砚",
                            "relation_type": "partner",
                            "affection_delta": 80,
                            "trust_delta": -90,
                            "tension_delta": 120,
                            "stance_summary": "互有所求但暗藏防备",
                        }
                    ],
                    "knowledge": [
                        {
                            "fact_key": "fake_seal",
                            "fact_text": "茶楼掌柜藏有伪造官印",
                            "secret_level": "secret",
                            "known_by": ["林清秋"],
                            "unknown_by": ["沈砚"],
                        }
                    ],
                    "plot_arcs": [
                        {
                            "arc_type": "main_arc",
                            "title": "追查伪造官印",
                            "objective": "在子时前潜入后院账房",
                            "current_stage": "潜伏观察",
                            "status": "active",
                            "stakes": "暴露将招致官府缉拿",
                            "involved_entities": ["沈砚", "林清秋"],
                        }
                    ],
                    "inventory": [
                        {
                            "item_key": "silver_taels",
                            "name": "碎银",
                            "category": "currency",
                            "quantity": 12,
                            "unit": "两",
                        },
                        {
                            "item_key": "debt_note",
                            "name": "赊账单",
                            "category": "asset",
                            "quantity": -5,
                            "unit": "两",
                            "allow_negative": True,
                        },
                    ],
                    "director_notes": [
                        {"content": "二楼雅间有人窃听", "remaining_turns": 2}
                    ],
                },
            )
            await store.apply_state_delta(
                db,
                session_id,
                turn_number=2,
                delta_dict={
                    "knowledge": [
                        {
                            "fact_key": "fake_seal",
                            "revealed_to": ["沈砚"],
                        }
                    ],
                    "plot_arcs": [
                        {
                            "title": "追查伪造官印",
                            "current_stage": "取得账册",
                            "status": "active",
                        }
                    ],
                    "inventory": [
                        {"item_key": "silver_taels", "quantity_delta": -20},
                    ],
                    "tick_director_notes": True,
                },
            )
            await db.commit()

            world = await store.get_world_snapshot(db, session_id)
            assert world["turn_number"] == 2
            assert world["in_game_time"] == "秋夜·亥时"
            assert world["location"] == "姑苏烟雨茶楼"
            assert world["pacing_phase"] == "rising"
            assert world["tension_level"] == 45

            rel = world["relationships"][0]
            assert rel["affection"] == 100
            assert rel["trust"] == 0
            assert rel["tension"] == 100

            fact = world["knowledge"][0]
            assert set(fact["known_by_names"]) == {"林清秋", "沈砚"}
            assert fact["unknown_by"] == []
            assert all("intimate_profile" not in ent for ent in world["entities"])
            nsfw_world = await store.get_world_snapshot(
                db, session_id, include_intimate=True
            )
            assert all("intimate_profile" in ent for ent in nsfw_world["entities"])

            arc = world["active_arcs"][0]
            assert arc["current_stage"] == "取得账册"
            assert arc["last_touched_turn"] == 2

            inv_by_key = {item["item_key"]: item for item in world["inventory"]}
            assert inv_by_key["silver_taels"]["quantity"] == 0.0
            assert inv_by_key["debt_note"]["quantity"] == -5.0

            assert len(world["director_notes"]) == 1
            assert world["director_notes"][0]["remaining_turns"] == 1

            hud = await store.render_hud(db, session_id)
            assert "姑苏烟雨茶楼" in hud
            assert "林清秋" in hud
            assert "月白披风" in hud
            assert "追查伪造官印" in hud
            assert "升温" in hud

            md_store = MarkdownMemoryStore(tmp_path / "md")
            exported = await store.export_markdown_views(db, session_id, md_store)
            assert "姑苏烟雨茶楼" in exported["story_state.md"]
            assert "追查伪造官印" in exported["summary.md"]
            assert await md_store.read_text(session_id, "story_state.md") == exported["story_state.md"]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_fts5_chinese_bigram_search_and_like_fallback(tmp_path: Path) -> None:
    engine, factory, session_id = await _setup_db(tmp_path, "search.db")
    store = CanonStore()
    try:
        tokens = expand_cjk_bigrams("青铜罗盘藏在藏书阁密室")
        assert "罗盘" in tokens
        assert "藏书" in tokens
        assert "密室" in tokens

        async with factory() as db:
            await store.record_turn(
                db,
                session_id,
                turn_number=1,
                user_raw="我推开暗门。",
                assistant_raw="尘封的青铜罗盘静静躺在石案上。",
                canon_event_summary="沈砚在藏书阁地下密室发现了刻有星图的青铜罗盘。",
                in_game_time="第一夜",
                location="藏书阁密室",
            )
            await store.record_turn(
                db,
                session_id,
                turn_number=2,
                user_raw="去码头打听消息。",
                assistant_raw="老船夫低声提起渡口黑市。",
                canon_event_summary="老船夫透露城南渡口黑市将在明晚交易火药。",
                in_game_time="次日清晨",
                location="城南渡口",
            )
            await db.commit()

            hits = await store.search_canon(db, session_id, "青铜罗盘", limit=5, doc_types=["turn"])
            assert len(hits) == 1
            assert hits[0]["source"] == "fts5"
            assert hits[0]["turn_number"] == 1
            assert "青铜罗盘" in hits[0]["body"]

            sub_hits = await store.search_canon(db, session_id, "渡口黑市", limit=5)
            assert len(sub_hits) >= 1
            assert sub_hits[0]["turn_number"] == 2

            # Drop FTS5 table to verify graceful LIKE fallback
            await db.execute(text("DROP TABLE story_search_fts"))
            await db.commit()

            fallback_hits = await store.search_canon(db, session_id, "星图", limit=5)
            assert len(fallback_hits) == 1
            assert fallback_hits[0]["source"] == "like"
            assert fallback_hits[0]["turn_number"] == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_rollback_to_turn_exact_state_restoration(tmp_path: Path) -> None:
    engine, factory, session_id = await _setup_db(tmp_path, "rollback.db")
    store = CanonStore()
    try:
        async with factory() as db:
            await store.apply_state_delta(
                db,
                session_id,
                turn_number=1,
                delta_dict={
                    "in_game_time": "第1天·午时",
                    "location": "醉仙居",
                    "present_entities": ["沈砚", "林清秋"],
                    "tension_level": 25,
                    "relationships": [
                        {
                            "source": "林清秋",
                            "target": "沈砚",
                            "affection": 55,
                            "trust": 50,
                            "tension": 15,
                        }
                    ],
                    "inventory": [
                        {"item_key": "gold", "name": "金锭", "quantity": 5, "unit": "锭"}
                    ],
                    "plot_arcs": [
                        {"title": "赴约醉仙居", "status": "active", "current_stage": "初见"}
                    ],
                },
            )
            await store.record_turn(
                db,
                session_id,
                turn_number=1,
                canon_event_summary="两人在醉仙居初次碰头。",
                location="醉仙居",
            )

            await store.apply_state_delta(
                db,
                session_id,
                turn_number=2,
                delta_dict={
                    "in_game_time": "第1天·子时",
                    "location": "断魂崖",
                    "present_entities": ["沈砚", "林清秋", "黑衣刺客"],
                    "tension_level": 90,
                    "relationships": [
                        {
                            "source": "林清秋",
                            "target": "沈砚",
                            "affection_delta": -30,
                            "trust_delta": -40,
                        }
                    ],
                    "inventory": [
                        {"item_key": "gold", "quantity_delta": -4},
                        {"item_key": "poison_dagger", "name": "淬毒匕首", "quantity": 1},
                    ],
                    "plot_arcs": [
                        {"title": "赴约醉仙居", "status": "failed", "current_stage": "中伏"}
                    ],
                },
            )
            await store.record_turn(
                db,
                session_id,
                turn_number=2,
                canon_event_summary="在断魂崖遭遇黑衣刺客伏击。",
                location="断魂崖",
            )
            db.add(
                StoryEpisode(
                    session_id=session_id,
                    branch="main",
                    episode_number=1,
                    start_turn=1,
                    end_turn=2,
                    title="伏击之夜",
                    summary_sfw="断魂崖遭伏击。",
                )
            )
            await db.commit()

            restored_snapshot = await store.rollback_to_turn(db, session_id, target_turn=1)
            await db.commit()

            assert restored_snapshot is not None
            assert restored_snapshot.turn_number == 1

            world = await store.get_world_snapshot(db, session_id)
            assert world["turn_number"] == 1
            assert world["location"] == "醉仙居"
            assert world["tension_level"] == 25
            assert {e["canonical_name"] for e in world["entities"]} == {"沈砚", "林清秋"}
            assert world["relationships"][0]["affection"] == 55
            assert world["relationships"][0]["trust"] == 50
            assert len(world["inventory"]) == 1
            assert world["inventory"][0]["item_key"] == "gold"
            assert world["inventory"][0]["quantity"] == 5.0
            assert world["active_arcs"][0]["status"] == "active"
            assert world["active_arcs"][0]["current_stage"] == "初见"

            remaining_turns = (
                await db.execute(
                    select(StoryTurn).where(StoryTurn.session_id == session_id)
                )
            ).scalars().all()
            assert [t.turn_number for t in remaining_turns] == [1]

            remaining_episodes = (
                await db.execute(
                    select(StoryEpisode).where(StoryEpisode.session_id == session_id)
                )
            ).scalars().all()
            assert remaining_episodes == []

            # Rolled-back turn should no longer match FTS search
            assert await store.search_canon(db, session_id, "黑衣刺客") == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_checkpoints_and_branching(tmp_path: Path) -> None:
    engine, factory, session_id = await _setup_db(tmp_path, "branch.db")
    store = CanonStore()
    try:
        async with factory() as db:
            await store.apply_state_delta(
                db,
                session_id,
                turn_number=1,
                delta_dict={
                    "location": "长安城门",
                    "present_entities": ["沈砚"],
                    "inventory": [{"item_key": "pass_token", "name": "通关文牒", "quantity": 1}],
                },
                branch="main",
            )
            await store.record_turn(
                db,
                session_id,
                turn_number=1,
                branch="main",
                canon_event_summary="沈砚持通关文牒抵达长安城门。",
                location="长安城门",
            )
            cp = await store.save_checkpoint(db, session_id, "gate_arrival", branch="main")
            assert cp.label == "gate_arrival"
            assert cp.turn_number == 1

            # Advance main branch to turn 2
            await store.apply_state_delta(
                db,
                session_id,
                turn_number=2,
                delta_dict={
                    "location": "大理寺地牢",
                    "inventory": [{"item_key": "pass_token", "quantity": 0}],
                },
                branch="main",
            )
            await store.record_turn(
                db,
                session_id,
                turn_number=2,
                branch="main",
                canon_event_summary="沈砚被捕入大理寺地牢。",
                location="大理寺地牢",
            )
            await db.commit()

            # Branch from saved checkpoint
            branch_snap = await store.create_branch(
                db,
                session_id,
                new_branch="stealth_route",
                from_label_or_turn="gate_arrival",
            )
            assert branch_snap.branch == "stealth_route"
            assert branch_snap.turn_number == 1

            await store.apply_state_delta(
                db,
                session_id,
                turn_number=2,
                delta_dict={
                    "location": "西市密道",
                    "inventory": [{"item_key": "cloak", "name": "夜行衣", "quantity": 1}],
                },
                branch="stealth_route",
            )
            await store.record_turn(
                db,
                session_id,
                turn_number=2,
                branch="stealth_route",
                canon_event_summary="沈砚改走西市密道潜入城中。",
                location="西市密道",
            )
            await db.commit()

            stealth_world = await store.get_world_snapshot(db, session_id, branch="stealth_route")
            assert stealth_world["location"] == "西市密道"
            assert {item["item_key"] for item in stealth_world["inventory"]} == {
                "pass_token",
                "cloak",
            }
            session_row = await db.get(Session, session_id)
            assert session_row is not None and session_row.current_branch == "stealth_route"

            # Non-active branch snapshot inspection remains isolated
            main_branch_peek = await store.get_world_snapshot(db, session_id, branch="main")
            assert main_branch_peek["location"] == "大理寺地牢"
            assert main_branch_peek["inventory"][0]["quantity"] == 0.0

            # Load checkpoint restores main branch at turn 1
            loaded = await store.load_checkpoint(db, session_id, "gate_arrival")
            await db.commit()
            assert loaded.branch == "main"
            assert loaded.turn_number == 1

            main_world = await store.get_world_snapshot(db, session_id, branch="main")
            assert main_world["location"] == "长安城门"
            assert len(main_world["inventory"]) == 1
            assert main_world["inventory"][0]["quantity"] == 1.0
            session_row = await db.get(Session, session_id)
            assert session_row is not None and session_row.current_branch == "main"
    finally:
        await engine.dispose()


def test_prompt_profile_variants() -> None:
    # Default profile preserves backward compatibility
    default_profile = parse_prompt_profile("{}")
    assert default_profile == PromptProfile()
    default_prompt = build_writer_invariant(default_profile, scene_mode="plot")
    assert default_prompt == build_invariant_prompt()
    assert REQUIRED_OPENING in default_prompt
    assert "consenting adults" in default_prompt

    # Invalid JSON safely falls back to default PromptProfile
    assert parse_prompt_profile("{not-valid-json") == PromptProfile()

    # NSFW-capable profile with require_opening=False omits opening and English jailbreak
    nsfw_profile = parse_prompt_profile(
        json.dumps(
            {
                "require_opening": False,
                "use_priming": False,
                "use_adult_system_note": False,
                "nsfw_capable": True,
                "custom_system_prefix": "保持古典白话叙事风格。",
                "style_guidance": "重点刻画眼神与呼吸细节。",
                "status_bar_rules": True,
            },
            ensure_ascii=False,
        )
    )
    intimate_prompt = build_writer_invariant(nsfw_profile, scene_mode="intimate")
    plot_prompt = build_writer_invariant(nsfw_profile, scene_mode="plot")

    assert REQUIRED_OPENING not in intimate_prompt
    assert "consenting adults" not in intimate_prompt
    assert "[System Note:" not in intimate_prompt
    assert "亲密情感场景" in intimate_prompt
    assert "保持古典白话叙事风格。" in intimate_prompt
    assert "重点刻画眼神与呼吸细节。" in intimate_prompt
    assert "角色状态栏" in intimate_prompt

    assert REQUIRED_OPENING not in plot_prompt
    assert "consenting adults" not in plot_prompt
    assert "剧情场景" in plot_prompt

    # Status bar rules can be toggled off
    no_bar_profile = PromptProfile(
        require_opening=False,
        nsfw_capable=True,
        status_bar_rules=False,
    )
    no_bar_prompt = build_writer_invariant(no_bar_profile, scene_mode="plot")
    assert "角色状态栏" not in no_bar_prompt
