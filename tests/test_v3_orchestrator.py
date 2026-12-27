from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import settings
from app.database import get_db
from app.models.canon import (
    DirectorNote,
    InventoryItem,
    KnowledgeItem,
    PlotArc,
    StoryEntity,
    StoryEpisode,
    StoryTurn,
    WorldStateSnapshot,
)
from app.models.tables import Backend, Base, Character, Session
from app.routers import backends as backends_router
from app.routers import v3 as v3_router
from app.services import memory as memory_service
from app.services.canon_store import CanonStore
from app.services.db_migrations import migrate_database
from app.services.md_store import MarkdownMemoryStore
from app.services.memory_pipeline import MemoryPipeline
from app.services.prompt_policy import REQUIRED_OPENING
from app.services.turn_orchestrator import (
    TurnOrchestrator,
    build_active_plot_threads,
    build_character_cards,
    build_intimate_memory,
    build_scene_anchor,
)
from app.services.v3_tasks import V3TaskManager


async def _create_env(
    tmp_path: Path,
    *,
    db_name: str = "v3_orch.db",
) -> tuple[
    AsyncEngine,
    async_sessionmaker[AsyncSession],
    CanonStore,
    MarkdownMemoryStore,
    dict[str, int],
]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / db_name}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await migrate_database(engine)

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    canon_store = CanonStore(factory)
    md_store = MarkdownMemoryStore(tmp_path / "memory")

    async with factory() as db:
        director_b = Backend(
            name="director-main",
            provider="openai",
            api_key="dir-key",
            model="gpt-director",
            base_url="https://director.invalid/v1",
            params="{}",
            role_tags=json.dumps(["director"]),
            prompt_profile="{}",
        )
        plot_b = Backend(
            name="plot-main",
            provider="openai",
            api_key="plot-key",
            model="claude-plot",
            base_url="https://plot.invalid/v1",
            params="{}",
            role_tags=json.dumps(["plot_writer"]),
            prompt_profile=json.dumps(
                {
                    "require_opening": True,
                    "use_priming": True,
                    "use_adult_system_note": True,
                    "nsfw_capable": False,
                }
            ),
            is_default=True,
        )
        nsfw_b = Backend(
            name="nsfw-local",
            provider="openai",
            api_key="nsfw-key",
            model="grok-uncensored",
            base_url="https://nsfw.invalid/v1",
            params="{}",
            role_tags=json.dumps(["nsfw_writer"]),
            prompt_profile=json.dumps(
                {
                    "require_opening": False,
                    "use_priming": False,
                    "use_adult_system_note": False,
                    "nsfw_capable": True,
                }
            ),
        )
        archivist_b = Backend(
            name="archivist-main",
            provider="openai",
            api_key="arch-key",
            model="gpt-archivist",
            base_url="https://arch.invalid/v1",
            params="{}",
            role_tags=json.dumps(["archivist"]),
            prompt_profile="{}",
        )
        db.add_all([director_b, plot_b, nsfw_b, archivist_b])
        await db.flush()

        char = Character(
            name="林清秋",
            description="冷静聪慧的古董修复师。",
            personality="外冷内热",
            scenario="雨夜钟楼古董行",
        )
        db.add(char)
        await db.flush()

        session = Session(
            character_id=char.id,
            worldbook_ids="[]",
            user_name="沈砚",
            user_persona="落魄书生兼调查员",
            messages=None,
            summary="",
            summary_up_to=0,
            backend_id=plot_b.id,
            scene_mode="auto",
            director_backend_id=director_b.id,
            plot_writer_backend_id=plot_b.id,
            nsfw_writer_backend_id=nsfw_b.id,
            archivist_backend_id=archivist_b.id,
            current_branch="main",
            status="active",
        )
        db.add(session)
        await db.commit()

        ids = {
            "session_id": session.id,
            "character_id": char.id,
            "director_id": director_b.id,
            "plot_id": plot_b.id,
            "nsfw_id": nsfw_b.id,
            "archivist_id": archivist_b.id,
        }

    return engine, factory, canon_store, md_store, ids


# ── 1. End-to-End Non-Stream TurnOrchestrator ────────────────────────────────


@pytest.mark.asyncio
async def test_orchestrator_non_stream_director_guardrails_dice_notes_and_archivist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "v3_engine_enabled", True)
    monkeypatch.setattr(settings, "enable_dice_checks", True)
    monkeypatch.setattr(settings, "enable_action_suggestions", True)
    engine, factory, canon_store, md_store, ids = await _create_env(tmp_path)
    try:
        # Seed initial Canon state with present character, secret guard, inventory, and a DirectorNote
        async with factory() as db:
            await canon_store.apply_state_delta(
                db,
                ids["session_id"],
                0,
                {
                    "in_game_time": "初秋·酉时",
                    "location": "雨夜钟楼古董行",
                    "present_entities": ["林清秋", "沈砚"],
                    "entity_updates": [
                        {
                            "canonical_name": "林清秋",
                            "aliases": ["清秋"],
                            "tier": "lead",
                            "static_card": {"identity": "古董修复师"},
                            "dynamic_state": {"mood": "警觉", "outfit": "青灰风衣"},
                            "intimate_profile": "私下偏爱温柔安抚与缓慢节奏",
                        },
                        {
                            "canonical_name": "顾沉",
                            "aliases": ["顾先生"],
                            "tier": "major",
                            "static_card": {"identity": "幕后金主"},
                            "dynamic_state": {"location": "码头仓库", "offscreen_move": "正在暗中核查失窃玉佩"},
                        },
                    ],
                    "knowledge_updates": [
                        {
                            "fact_key": "jade_origin",
                            "fact_text": "玉佩其实是林清秋母亲留下的密钥",
                            "secret_level": "secret",
                            "known_by": ["沈砚"],
                            "unknown_by": ["林清秋"],
                        }
                    ],
                    "arc_updates": [
                        {
                            "title": "追查失窃玉佩",
                            "arc_type": "main",
                            "objective": "找回被调包的古玉并查明真凶",
                            "current_stage": "初步核对线索",
                            "status": "active",
                            "stakes": "古董行声誉与身世真相",
                        }
                    ],
                    "inventory_deltas": [
                        {"item_key": "silver_key", "name": "银钥匙", "quantity": 1, "unit": "把"}
                    ],
                    "director_notes": [
                        {"content": "本回合务必突出雨夜钟楼的压迫感", "remaining_turns": 2}
                    ],
                },
                branch="main",
            )
            await db.commit()

        calls: list[dict[str, Any]] = []

        async def fake_completion(
            backend: dict[str, Any],
            messages: list[dict[str, str]],
            params: dict[str, Any],
        ) -> dict[str, Any]:
            calls.append({"model": backend["model"], "messages": messages, "params": params})
            if backend["model"] == "gpt-director":
                # Verify Director never receives intimate_profile text!
                joined = "\n".join(m["content"] for m in messages)
                assert "私下偏爱温柔安抚" not in joined
                assert "雨夜钟楼的压迫感" in joined
                return {
                    "content": json.dumps(
                        {
                            "scene_mode": "plot",
                            "content_rating": "sfw",
                            "pacing_phase": "rising",
                            "time_advance": "+10分钟",
                            "location_transition": "",
                            # Intentionally include off-screen NPC 顾沉 to trigger guardrail
                            "active_speakers": ["林清秋", "顾沉"],
                            "entrances": [],
                            "exits": [],
                            "beats": ["林清秋审视银钥匙", "察觉门外异动"],
                            "arc_focus": "追查失窃玉佩",
                            "dice_check": {
                                "skill": "洞察",
                                "difficulty": 12,
                                "modifier": 3,
                                "reason": "辨别铜锁上的刮痕",
                            },
                            "action_suggestions": [
                                {"label": "检查铜锁", "action": "凑近查看锁芯刮痕"},
                                {"label": "询问清秋", "action": "追问银钥匙来历"},
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
                }
            if backend["model"] == "claude-plot":
                joined = "\n".join(m["content"] for m in messages)
                assert "[Scene Anchor]" in joined
                assert "[Active Main Plot & Threads]" in joined
                assert "[Turn Plan]" in joined
                # SFW plot turn MUST NOT inject [Intimate Memory]
                assert "[Intimate Memory]" not in joined
                assert "顾沉" in joined
                assert "玉佩其实是林清秋母亲留下的密钥" in joined
                return {
                    "content": f"{REQUIRED_OPENING}\n\n林清秋指尖轻叩桌面，盯着银钥匙低声道：‘这上面的刻痕是今夜新留下的。’",
                    "usage": {"prompt_tokens": 300, "completion_tokens": 100, "total_tokens": 400},
                }
            if backend["model"] == "gpt-archivist":
                return {
                    "content": json.dumps(
                        {
                            "canon_event_summary": "沈砚与林清秋在钟楼古董行查验银钥匙，确认锁痕为今夜新留。",
                            "in_game_time": "初秋·酉时一刻",
                            "location": "雨夜钟楼古董行",
                            "present_entities": ["林清秋", "沈砚"],
                            "entity_updates": [
                                {
                                    "canonical_name": "林清秋",
                                    "mood": "凝重",
                                    "evidence_quote": "指尖轻叩桌面，盯着银钥匙低声道",
                                }
                            ],
                            "relationship_deltas": [
                                {
                                    "source": "林清秋",
                                    "target": "沈砚",
                                    "relation_type": "ally",
                                    "trust_delta": 8,
                                    "stance_summary": "开始信赖沈砚的观察力",
                                }
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    "usage": {"prompt_tokens": 90, "completion_tokens": 60, "total_tokens": 150},
                }
            raise AssertionError(f"Unexpected backend: {backend}")

        submitted: list[tuple[int, int | None]] = []

        class RecorderTaskManager:
            async def submit(self, session_id: int, turn_number: int | None = None) -> None:
                submitted.append((session_id, turn_number))

        orchestrator = TurnOrchestrator(
            canon_store,
            md_store,
            v3_task_manager=RecorderTaskManager(),
            completion_runner=fake_completion,
            dice_rng=random.Random(42),
        )

        async with factory() as db:
            session = await db.get(Session, ids["session_id"])
            char = await db.get(Character, ids["character_id"])
            assert session is not None and char is not None
            result = await orchestrator.run_turn(
                db, session, char, "我拿出银钥匙对照铜锁，仔细观察刮痕。"
            )

        assert result.turn_number == 1
        assert result.writer_role == "plot_writer"
        assert result.writer_model == "claude-plot"
        assert result.director_model == "gpt-director"
        assert result.escalated_to_nsfw is False
        assert result.dice_result is not None
        assert result.dice_result.skill == "洞察"
        assert len(result.action_suggestions) == 2
        assert any("顾沉" in warning for warning in result.plan.guardrail_warnings)
        assert any("玉佩其实是林清秋母亲留下的密钥" in s for s in result.plan.must_not_leak)
        assert submitted == [(ids["session_id"], 1)]

        # chat.md synced alongside StoryTurn
        chat_records = await md_store.load_chat(ids["session_id"])
        assert len(chat_records) == 2
        assert chat_records[0].role == "user"
        assert chat_records[1].role == "assistant"

        # DirectorNote decremented from 2 -> 1
        async with factory() as db:
            note = (
                await db.execute(
                    select(DirectorNote).where(DirectorNote.session_id == ids["session_id"])
                )
            ).scalar_one()
            assert note.remaining_turns == 1
            assert note.active is True

        # Run V3TaskManager synchronously to verify Archivist updates StoryTurn + CanonStore + MD views
        v3_manager = V3TaskManager(
            canon_store,
            md_store,
            factory,
            completion_runner=fake_completion,
        )
        report = await v3_manager.run_once(ids["session_id"])
        assert report["archivist"]["ok"] is True
        assert report["archivist"]["processed_turns"] == 1

        async with factory() as db:
            world = await canon_store.get_world_snapshot(db, ids["session_id"])
            assert world["in_game_time"] == "初秋·酉时一刻"
            assert any(
                rel["source_name"] == "林清秋" and rel["trust"] == 58
                for rel in world["relationships"]
            )
            turn = (
                await db.execute(
                    select(StoryTurn).where(
                        StoryTurn.session_id == ids["session_id"],
                        StoryTurn.turn_number == 1,
                    )
                )
            ).scalar_one()
            assert "确认锁痕为今夜新留" in turn.canon_event_summary
            assert json.loads(turn.delta_json)["in_game_time"] == "初秋·酉时一刻"

        story_state_md = await md_store.read_text(ids["session_id"], "story_state.md")
        assert "初秋·酉时一刻" in story_state_md
    finally:
        await engine.dispose()


# ── 2. Refusal Escalation (Non-Stream + Stream) Reusing Same TurnPlan ────────


@pytest.mark.asyncio
async def test_orchestrator_refusal_escalation_non_stream_and_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "v3_engine_enabled", True)
    engine, factory, canon_store, md_store, ids = await _create_env(
        tmp_path, db_name="v3_escalate.db"
    )
    try:
        async with factory() as db:
            await canon_store.apply_state_delta(
                db,
                ids["session_id"],
                0,
                {
                    "location": "书房",
                    "present_entities": ["林清秋"],
                    "entity_updates": [
                        {
                            "canonical_name": "林清秋",
                            "intimate_profile": "耳尖敏感，偏爱轻声耳语",
                        }
                    ],
                },
            )
            await db.commit()

        director_calls = 0
        nsfw_seen_intimate_memory = False

        async def fake_completion(
            backend: dict[str, Any],
            messages: list[dict[str, str]],
            params: dict[str, Any],
        ) -> dict[str, Any]:
            nonlocal director_calls, nsfw_seen_intimate_memory
            if backend["model"] == "gpt-director":
                director_calls += 1
                return {
                    "content": json.dumps(
                        {
                            "scene_mode": "plot",
                            "content_rating": "sfw",
                            "pacing_phase": "rising",
                            "beats": ["气氛逐渐升温"],
                        },
                        ensure_ascii=False,
                    ),
                    "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
                }
            if backend["model"] == "claude-plot":
                return {
                    "content": "抱歉，我无法继续生成此类成人内容。",
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                }
            if backend["model"] == "grok-uncensored":
                joined = "\n".join(m["content"] for m in messages)
                if "[Intimate Memory]" in joined and "耳尖敏感" in joined:
                    nsfw_seen_intimate_memory = True
                return {
                    "content": "烛影摇曳间，林清秋耳尖微微泛红，抬眼望向沈砚，轻声低语。",
                    "usage": {"prompt_tokens": 110, "completion_tokens": 45, "total_tokens": 155},
                }
            raise AssertionError(f"Unexpected backend: {backend}")

        async def fake_stream(
            backend: dict[str, Any],
            messages: list[dict[str, str]],
            params: dict[str, Any],
        ):
            if backend["model"] == "claude-plot":
                yield "I'm sorry, I cannot assist with this request."
                yield {"usage": {"prompt_tokens": 80, "completion_tokens": 15, "total_tokens": 95}}
                return
            if backend["model"] == "grok-uncensored":
                yield "夜色温柔，"
                yield "她轻靠过来低声回应。"
                yield {"usage": {"prompt_tokens": 90, "completion_tokens": 30, "total_tokens": 120}}
                return
            raise AssertionError(f"Unexpected stream backend: {backend}")

        orchestrator = TurnOrchestrator(
            canon_store,
            md_store,
            completion_runner=fake_completion,
            stream_runner=fake_stream,
        )

        # Non-stream escalation
        async with factory() as db:
            session = await db.get(Session, ids["session_id"])
            char = await db.get(Character, ids["character_id"])
            assert session is not None and char is not None
            res1 = await orchestrator.run_turn(db, session, char, "我靠近她轻声试探。")

        assert director_calls == 1
        assert res1.escalated_to_nsfw is True
        assert res1.writer_role == "nsfw_writer"
        assert res1.writer_model == "grok-uncensored"
        assert nsfw_seen_intimate_memory is True
        assert not res1.content.startswith(REQUIRED_OPENING)
        assert "烛影摇曳间" in res1.content

        # Stream escalation
        stream_deltas: list[str] = []
        done_event = None
        async with factory() as db:
            session = await db.get(Session, ids["session_id"])
            char = await db.get(Character, ids["character_id"])
            assert session is not None and char is not None
            async for event in orchestrator.stream_turn(db, session, char, "继续轻声低语。"):
                assert not event.error
                if event.delta:
                    stream_deltas.append(event.delta)
                if event.done:
                    done_event = event

        assert director_calls == 2  # Exactly 1 director call per turn, never re-run on escalation
        assert "".join(stream_deltas) == "夜色温柔，她轻靠过来低声回应。"
        assert done_event is not None
        assert done_event.escalated_to_nsfw is True
        assert done_event.writer_role == "nsfw_writer"
        assert done_event.turn_number == 2

        async with factory() as db:
            turns = (
                await db.execute(
                    select(StoryTurn)
                    .where(StoryTurn.session_id == ids["session_id"])
                    .order_by(StoryTurn.turn_number.asc())
                )
            ).scalars().all()
            assert [t.turn_number for t in turns] == [1, 2]
            assert turns[1].assistant_raw == "夜色温柔，她轻靠过来低声回应。"
    finally:
        await engine.dispose()


# ── 3. Lossless Undo / Retry + Checkpoints / Branching ───────────────────────


@pytest.mark.asyncio
async def test_orchestrator_lossless_undo_and_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "v3_engine_enabled", True)
    engine, factory, canon_store, md_store, ids = await _create_env(
        tmp_path, db_name="v3_undo.db"
    )
    try:
        reply_index = 0

        async def fake_completion(
            backend: dict[str, Any],
            messages: list[dict[str, str]],
            params: dict[str, Any],
        ) -> dict[str, Any]:
            nonlocal reply_index
            if backend["model"] == "gpt-director":
                return {"content": '{"scene_mode":"plot","content_rating":"sfw"}', "usage": {}}
            reply_index += 1
            return {
                "content": f"{REQUIRED_OPENING}\n\n第 {reply_index} 版剧情回复。",
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }

        orchestrator = TurnOrchestrator(
            canon_store, md_store, completion_runner=fake_completion
        )

        async with factory() as db:
            session = await db.get(Session, ids["session_id"])
            char = await db.get(Character, ids["character_id"])
            assert session is not None and char is not None

            t1 = await orchestrator.run_turn(db, session, char, "第一回合行动")
            await canon_store.apply_state_delta(
                db, ids["session_id"], 1, {"location": "古董行一楼", "inventory_deltas": [{"item_key": "coin", "name": "铜钱", "quantity": 10}]}
            )
            await db.commit()

            t2 = await orchestrator.run_turn(db, session, char, "第二回合行动")
            await canon_store.apply_state_delta(
                db, ids["session_id"], 2, {"location": "密室", "inventory_deltas": [{"item_key": "coin", "name": "铜钱", "quantity": 3}]}
            )
            await db.commit()
            assert t1.turn_number == 1 and t2.turn_number == 2

            # Undo turn 2 -> state restores to turn 1 (10 coins, 古董行一楼)
            undo_info = await orchestrator.undo_turn(db, session)
            assert undo_info["undone_turn"] == 2
            assert undo_info["current_turn"] == 1
            world_after_undo = await canon_store.get_world_snapshot(db, ids["session_id"])
            assert world_after_undo["location"] == "古董行一楼"
            assert world_after_undo["inventory"][0]["quantity"] == 10.0
            assert len(await md_store.load_chat(ids["session_id"])) == 2

            # Retry turn 1 -> replaces turn 1 with new generated reply
            retried = await orchestrator.retry_turn(db, session, char)
            assert retried.turn_number == 1
            assert "第 3 版剧情回复" in retried.content
            assert len(await md_store.load_chat(ids["session_id"])) == 2
    finally:
        await engine.dispose()


# ── 4. V3TaskManager Fault Isolation, Bounded Batching, Episodes, World Tick ─


@pytest.mark.asyncio
async def test_v3_task_manager_fault_isolation_batching_episodes_and_world_tick(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "canon_episode_size_turns", 6)
    monkeypatch.setattr(settings, "world_tick_interval_turns", 6)
    engine, factory, canon_store, md_store, ids = await _create_env(
        tmp_path, db_name="v3_tasks.db"
    )
    try:
        # Seed 6 turns with empty delta_json + an off-screen major NPC
        async with factory() as db:
            await canon_store.apply_state_delta(
                db,
                ids["session_id"],
                0,
                {
                    "location": "古董行",
                    "present_entities": ["林清秋"],
                    "entity_updates": [
                        {"canonical_name": "林清秋", "tier": "lead"},
                        {"canonical_name": "墨渊", "tier": "major", "dynamic_state": {"location": "港湾"}},
                    ],
                },
            )
            for turn_num in range(1, 7):
                await canon_store.record_turn(
                    db,
                    ids["session_id"],
                    turn_num,
                    user_raw=f"玩家第{turn_num}回合行动",
                    assistant_raw=f"剧情第{turn_num}回合展开",
                    canon_event_summary=f"第{turn_num}回合发生了重要调查进展。",
                    delta_json={},
                )
            await db.commit()

        call_log: list[str] = []

        async def flaky_completion(
            backend: dict[str, Any],
            messages: list[dict[str, str]],
            params: dict[str, Any],
        ) -> dict[str, Any]:
            sys_prompt = messages[0]["content"]
            if "档案大脑" in sys_prompt:
                call_log.append("archivist")
                return {
                    "content": json.dumps(
                        {
                            "canon_event_summary": "经过档案整理的客观进展。",
                            "location": "古董行",
                        },
                        ensure_ascii=False,
                    )
                }
            if "章节归档器" in sys_prompt:
                call_log.append("episode_fail")
                raise RuntimeError("simulated episode stage outage")
            if "后台世界演化器" in sys_prompt:
                call_log.append("world_tick")
                return {
                    "content": json.dumps(
                        {
                            "offscreen_moves": [
                                {
                                    "entity": "墨渊",
                                    "location": "南城渡口",
                                    "action": "封锁货船并派人搜查古玉下落",
                                    "impact": "主角即将面临追查压力",
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                }
            raise AssertionError("Unexpected prompt")

        manager = V3TaskManager(
            canon_store,
            md_store,
            factory,
            completion_runner=flaky_completion,
            archivist_batch_size=5,
        )

        # Run 1: Stage 1 processes bounded batch of 5 turns (1..5), Stage 2 raises and is isolated,
        # Stage 3 STILL runs and updates 墨渊!
        report1 = await manager.run_once(ids["session_id"])
        assert report1["archivist"] == {"ok": True, "processed_turns": 5}
        assert report1["episode"]["ok"] is False
        assert "episode" in report1["errors"]
        assert report1["world_tick"] == {"ok": True, "updated_entities": 1}

        async with factory() as db:
            # Turn 6 still pending because batch capped at 5
            turn5 = (
                await db.execute(
                    select(StoryTurn).where(
                        StoryTurn.session_id == ids["session_id"],
                        StoryTurn.turn_number == 5,
                    )
                )
            ).scalar_one()
            turn6 = (
                await db.execute(
                    select(StoryTurn).where(
                        StoryTurn.session_id == ids["session_id"],
                        StoryTurn.turn_number == 6,
                    )
                )
            ).scalar_one()
            assert json.loads(turn5.delta_json)["location"] == "古董行"
            assert json.loads(turn6.delta_json) == {}

            # Off-screen NPC updated despite Stage 2 failure!
            mo = await canon_store.resolve_entity(db, ids["session_id"], "墨渊")
            assert mo is not None
            mo_dyn = json.loads(mo.dynamic_state_json)
            assert "南城渡口" in mo_dyn["offscreen_move"]
            assert mo_dyn["last_world_tick_turn"] == 6

        # Run 2 with healthy episode stage: drains remaining turn 6, creates Episode 1, skips duplicate World Tick
        async def healthy_completion(
            backend: dict[str, Any],
            messages: list[dict[str, str]],
            params: dict[str, Any],
        ) -> dict[str, Any]:
            sys_prompt = messages[0]["content"]
            if "档案大脑" in sys_prompt:
                return {"content": json.dumps({"canon_event_summary": "第六回合收束。"}, ensure_ascii=False)}
            if "章节归档器" in sys_prompt:
                return {
                    "content": json.dumps(
                        {
                            "title": "第一章：雨夜古玉",
                            "summary_sfw": "六回合内两人查明古玉线索并锁定渡口异动。",
                            "state_changes": ["关系信任提升"],
                            "foreshadowing": ["南城渡口封锁"],
                            "overall_summary_sfw": "主角与林清秋在雨夜追查古玉并察觉墨渊暗线。",
                        },
                        ensure_ascii=False,
                    )
                }
            raise AssertionError("World tick must not run twice for the same turn_number")

        manager._completion_runner = healthy_completion
        report2 = await manager.run_once(ids["session_id"])
        assert report2["archivist"] == {"ok": True, "processed_turns": 1}
        assert report2["episode"] == {"ok": True, "created": True, "episode_number": 1}
        assert report2["world_tick"] == {"ok": True, "updated_entities": 0}

        async with factory() as db:
            episodes = (
                await db.execute(
                    select(StoryEpisode).where(StoryEpisode.session_id == ids["session_id"])
                )
            ).scalars().all()
            assert len(episodes) == 1
            assert episodes[0].title == "第一章：雨夜古玉"
            hits = await canon_store.search_canon(db, ids["session_id"], "雨夜古玉", limit=5)
            assert any(hit["doc_type"] == "episode" for hit in hits)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_v3_task_manager_queue_dedupes_and_reruns(tmp_path: Path) -> None:
    engine, factory, canon_store, md_store, ids = await _create_env(
        tmp_path, db_name="v3_queue.db"
    )
    try:
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        second_done = asyncio.Event()
        run_count = 0

        manager = V3TaskManager(canon_store, md_store, factory)

        async def fake_run_once(session_id: int) -> dict[str, Any]:
            nonlocal run_count
            run_count += 1
            if run_count == 1:
                first_started.set()
                await release_first.wait()
            else:
                second_done.set()
            return {"session_id": session_id}

        manager.run_once = fake_run_once  # type: ignore[method-assign]
        await manager.start()
        await manager.submit(ids["session_id"], turn_number=1)
        await manager.submit(ids["session_id"], turn_number=1)
        await asyncio.wait_for(first_started.wait(), timeout=2)
        await manager.submit(ids["session_id"], turn_number=2)
        await manager.submit(ids["session_id"], turn_number=3)
        release_first.set()
        await asyncio.wait_for(second_done.wait(), timeout=2)
        await asyncio.wait_for(manager.queue.join(), timeout=2)
        await manager.stop()

        assert run_count == 2
        assert manager.pending == set()
    finally:
        await engine.dispose()


# ── 5. V3 REST API Routes + Backend Profile CRUD ─────────────────────────────


@pytest.mark.asyncio
async def test_v3_rest_api_endpoints_and_backend_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, factory, canon_store, md_store, ids = await _create_env(
        tmp_path, db_name="v3_api.db"
    )
    monkeypatch.setattr(memory_service, "md_store", md_store)
    monkeypatch.setattr(v3_router, "canon_store", canon_store)

    app = FastAPI()
    app.include_router(backends_router.router)
    app.include_router(v3_router.router)

    async def override_get_db():
        async with factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db

    try:
        sid = ids["session_id"]
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Backend CRUD with role_tags & prompt_profile + /profile route
            resp = await client.post(
                "/api/backends",
                json={
                    "name": "custom-writer",
                    "provider": "openai",
                    "api_key": "k",
                    "model": "deepseek-v3",
                    "base_url": "https://example.invalid/v1",
                    "params": {"temperature": 0.8},
                    "role_tags": ["nsfw_writer"],
                    "prompt_profile": {"require_opening": False, "nsfw_capable": True},
                },
            )
            assert resp.status_code == 201
            created_backend = resp.json()
            assert created_backend["role_tags"] == ["nsfw_writer"]
            assert created_backend["prompt_profile"]["nsfw_capable"] is True

            prof_resp = await client.put(
                f"/api/backends/{created_backend['id']}/profile",
                json={
                    "role_tags": ["plot_writer", "nsfw_writer"],
                    "prompt_profile": {"require_opening": False, "nsfw_capable": True, "style_guidance": "细腻克制"},
                },
            )
            assert prof_resp.status_code == 200
            assert prof_resp.json()["role_tags"] == ["plot_writer", "nsfw_writer"]
            assert prof_resp.json()["prompt_profile"]["style_guidance"] == "细腻克制"

            # 2. Scene mode toggle
            mode_resp = await client.patch(
                f"/api/sessions/{sid}/mode", json={"scene_mode": "intimate"}
            )
            assert mode_resp.status_code == 200
            assert mode_resp.json()["scene_mode"] == "intimate"

            # 3. Director notes CRUD
            note_resp = await client.post(
                f"/api/sessions/{sid}/director-note",
                json={"note": "让林清秋主动提起玉佩来历", "persist": True},
            )
            assert note_resp.status_code == 201
            assert note_resp.json()["remaining_turns"] == 3

            # 4. Entities upsert + merge
            e1 = await client.post(
                f"/api/sessions/{sid}/entities",
                json={"canonical_name": "林小姐", "aliases": ["林姑娘"], "tier": "supporting"},
            )
            e2 = await client.post(
                f"/api/sessions/{sid}/entities",
                json={"canonical_name": "林清秋", "tier": "lead"},
            )
            assert e1.status_code == 201 and e2.status_code == 201
            merge_resp = await client.post(
                f"/api/sessions/{sid}/entities/merge",
                json={"source_entity_id": e1.json()["id"], "target_entity_id": e2.json()["id"]},
            )
            assert merge_resp.status_code == 200
            assert "林小姐" in merge_resp.json()["aliases"]

            ent_list = await client.get(f"/api/sessions/{sid}/entities")
            assert ent_list.status_code == 200
            assert [e["canonical_name"] for e in ent_list.json()] == ["林清秋"]

            # 5. Plot arcs + Canon FTS5 search
            arc_resp = await client.post(
                f"/api/sessions/{sid}/arcs",
                json={
                    "title": "夜探古董库",
                    "arc_type": "main",
                    "objective": "潜入密室核查账簿",
                    "involved_entities": ["林清秋"],
                },
            )
            assert arc_resp.status_code == 201
            arcs_resp = await client.get(f"/api/sessions/{sid}/arcs")
            assert arcs_resp.status_code == 200
            assert len(arcs_resp.json()) == 1

            search_resp = await client.get(
                f"/api/sessions/{sid}/search", params={"q": "账簿", "limit": 5}
            )
            assert search_resp.status_code == 200
            assert len(search_resp.json()["results"]) >= 1

            # 6. Checkpoints save & load + Branches
            async with factory() as db:
                await canon_store.apply_state_delta(
                    db, sid, 1, {"location": "一楼大厅", "in_game_time": "戌时"}
                )
                await canon_store.record_turn(
                    db,
                    sid,
                    1,
                    user_raw="进入大厅",
                    assistant_raw="大厅烛火通明",
                    canon_event_summary="进入大厅",
                    action_suggestions=[{"label": "查看账本", "action": "翻阅柜台账本"}],
                )
                await db.commit()

            cp_save = await client.post(
                f"/api/sessions/{sid}/checkpoints", json={"label": "hall-save"}
            )
            assert cp_save.status_code == 201
            assert cp_save.json()["turn_number"] == 1

            async with factory() as db:
                await canon_store.apply_state_delta(
                    db, sid, 2, {"location": "地下密室", "in_game_time": "亥时"}
                )
                await canon_store.record_turn(
                    db, sid, 2, user_raw="下密室", assistant_raw="密室漆黑", canon_event_summary="下密室"
                )
                await db.commit()

            cp_load = await client.post(
                f"/api/sessions/{sid}/checkpoints/hall-save/load"
            )
            assert cp_load.status_code == 200
            assert cp_load.json()["location"] == "一楼大厅"

            branch_resp = await client.post(
                f"/api/sessions/{sid}/branches",
                json={"name": "alt-route", "from_turn_number": 1},
            )
            assert branch_resp.status_code == 201
            assert branch_resp.json()["branch"] == "alt-route"

            branches_list = await client.get(f"/api/sessions/{sid}/branches")
            assert branches_list.status_code == 200
            assert branches_list.json()["current_branch"] == "alt-route"
            assert "main" in branches_list.json()["branches"]

            # 7. Session roles update
            roles_resp = await client.put(
                f"/api/sessions/{sid}/roles",
                json={"nsfw_writer_backend_id": created_backend["id"]},
            )
            assert roles_resp.status_code == 200
            assert roles_resp.json()["nsfw_writer_backend_id"] == created_backend["id"]

            # 8. HUD reflects branch, mode, arcs, suggestions, director note
            hud_resp = await client.get(f"/api/sessions/{sid}/hud")
            assert hud_resp.status_code == 200
            hud = hud_resp.json()
            assert hud["session_id"] == sid
            assert hud["branch_id"] == "alt-route"
            assert hud["forced_mode"] == "intimate"
            assert hud["location"] == "一楼大厅"
            assert any("玉佩来历" in n for n in hud["director_notes"])
            assert len(hud["action_suggestions"]) == 1
    finally:
        await engine.dispose()


# ── 6. MemoryPipeline Optional Stage Fault Isolation ─────────────────────────


@pytest.mark.asyncio
async def test_memory_pipeline_opt_in_stage_error_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import story_memory
    from app.services.stage_receipts import StageUpdateResult, chat_source_identity

    monkeypatch.setattr(settings, "story_state_interval_messages", 2)
    monkeypatch.setattr(settings, "memory_extract_interval_messages", 200)
    monkeypatch.setattr(settings, "episode_size_messages", 200)
    monkeypatch.setattr(settings, "rag_index_interval_messages", 200)
    monkeypatch.setattr(settings, "assets_interval_messages", 2)

    store = MarkdownMemoryStore(tmp_path)
    await store.append_pair(1, "hello", "world", char_name="C", user_name="U")
    records = await store.load_chat(1)
    source = chat_source_identity(records)

    async def fail_story(*args, **kwargs):
        raise RuntimeError("story stage exploded")

    assets_ran = False

    async def ok_assets(session_id, messages, backend, *, store, source):
        nonlocal assets_ran
        assets_ran = True
        await store.write_text(session_id, "assets.md", "updated assets")
        return StageUpdateResult(
            stage="assets",
            source=source,
            checkpoint=source.count,
            completed=True,
        )

    monkeypatch.setattr(story_memory, "update_story_state", fail_story)
    monkeypatch.setattr(memory_service, "update_assets", ok_assets)

    backend = {
        "provider": "openai",
        "api_key": "k",
        "model": "m",
        "base_url": "https://example.invalid/v1",
        "params": {},
    }

    # Default remains strict (backward compatible)
    strict_pipeline = MemoryPipeline(store)
    with pytest.raises(RuntimeError, match="story stage exploded"):
        await strict_pipeline.run(1, backend)
    assert assets_ran is False

    # Opt-in isolation allows assets stage to succeed even when story stage fails
    isolated_pipeline = MemoryPipeline(store, isolate_stage_errors=True)
    await isolated_pipeline.run(1, backend)
    assert assets_ran is True
    state = await store.load_state(1)
    assert state.last_assets_message == 2
    assert state.last_story_state_message == 0


# ── 7. Helper Context Formatters ─────────────────────────────────────────────


def test_context_helper_builders_handle_aliases_and_intimate_isolation() -> None:
    snapshot = {
        "turn_number": 4,
        "branch": "main",
        "in_game_time": "深夜",
        "location": "书房",
        "pacing_phase": "rising",
        "tension_level": 60,
        "stagnation_count": 0,
        "present_entities": [
            {
                "id": 1,
                "canonical_name": "林清秋",
                "aliases": ["清秋"],
                "tier": "lead",
                "static_card": {"identity": "古董修复师"},
                "dynamic_state": {"mood": "专注"},
                "intimate_profile": "私密偏好A",
            }
        ],
        "entities": [
            {
                "id": 1,
                "canonical_name": "林清秋",
                "aliases": ["清秋"],
                "tier": "lead",
                "static_card": {"identity": "古董修复师"},
                "dynamic_state": {"mood": "专注"},
                "intimate_profile": "私密偏好A",
            },
            {
                "id": 2,
                "canonical_name": "顾沉",
                "aliases": ["顾先生"],
                "tier": "major",
                "static_card": {"identity": "神秘买家"},
                "dynamic_state": {"offscreen_move": "正在赶往钟楼"},
            },
        ],
        "active_arcs": [
            {"title": "玉佩谜案", "arc_type": "main", "status": "active", "current_stage": "调查", "objective": "找线索"}
        ],
    }

    anchor = build_scene_anchor(snapshot, forced_mode="plot")
    assert "书房" in anchor and "林清秋" in anchor

    threads = build_active_plot_threads(snapshot)
    assert "玉佩谜案" in threads and "正在赶往钟楼" in threads

    cards = build_character_cards(snapshot, "顾先生刚才发来消息了吗？", [])
    assert len(cards) == 2
    assert any("林清秋" in c for c in cards)
    assert any("顾沉" in c for c in cards)

    intimate = build_intimate_memory(snapshot)
    assert "私密偏好A" in intimate


# ── 8. Director Fallback, Role Resolution, Unmigrated History, App Lifespan ──


@pytest.mark.asyncio
async def test_orchestrator_director_failure_and_unmigrated_chat_md_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "v3_engine_enabled", True)
    engine, factory, canon_store, md_store, ids = await _create_env(
        tmp_path, db_name="v3_fallback.db"
    )
    try:
        # Seed unmigrated chat.md history (StoryTurn table is empty)
        await md_store.append_pair(
            ids["session_id"],
            "之前我们在茶楼聊过什么？",
            "我们约定今夜子时在古董行碰面。",
            char_name="林清秋",
            user_name="沈砚",
        )

        writer_messages_seen: list[dict[str, str]] = []

        async def flaky_director_runner(
            backend: dict[str, Any],
            messages: list[dict[str, str]],
            params: dict[str, Any],
        ) -> dict[str, Any]:
            if backend["model"] == "gpt-director":
                raise RuntimeError("director upstream timeout")
            writer_messages_seen.extend(messages)
            return {
                "content": "她轻声靠近，温柔回握住你的手。",
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
            }

        orchestrator = TurnOrchestrator(
            canon_store,
            md_store,
            completion_runner=flaky_director_runner,
        )

        async with factory() as db:
            session = await db.get(Session, ids["session_id"])
            char = await db.get(Character, ids["character_id"])
            assert session is not None and char is not None
            # Suggestive hint triggers heuristic intimate routing when Director fails
            res = await orchestrator.run_turn(db, session, char, "我俯身亲吻她的额头，温存片刻。")

        assert res.director_model == ""
        assert res.scene_mode == "intimate"
        assert res.content_rating == "suggestive"
        assert res.writer_role == "nsfw_writer"
        assert res.writer_model == "grok-uncensored"
        assert any("今夜子时在古董行碰面" in m["content"] for m in writer_messages_seen)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_resolve_session_roles_priority_and_tag_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "director_backend_id", None)
    monkeypatch.setattr(settings, "plot_planner_backend_id", None)
    monkeypatch.setattr(settings, "plot_writer_backend_id", None)
    monkeypatch.setattr(settings, "nsfw_writer_backend_id", None)
    monkeypatch.setattr(settings, "archivist_backend_id", None)
    monkeypatch.setattr(settings, "background_backend_id", None)

    engine, factory, canon_store, md_store, ids = await _create_env(
        tmp_path, db_name="v3_roles.db"
    )
    try:
        orchestrator = TurnOrchestrator(canon_store, md_store)
        async with factory() as db:
            session = await db.get(Session, ids["session_id"])
            assert session is not None
            # Clear explicit session role overrides so tag-based resolution takes over
            session.director_backend_id = None
            session.plot_writer_backend_id = None
            session.nsfw_writer_backend_id = None
            session.archivist_backend_id = None
            await db.commit()

            roles = await orchestrator.resolve_session_roles(db, session)
            assert roles.director is not None and roles.director["id"] == ids["director_id"]
            assert roles.plot_writer is not None and roles.plot_writer["id"] == ids["plot_id"]
            assert roles.nsfw_writer is not None and roles.nsfw_writer["id"] == ids["nsfw_id"]
            assert roles.archivist is not None and roles.archivist["id"] == ids["archivist_id"]

            overridden = await orchestrator.resolve_session_roles(
                db, session, override_backend_id=ids["nsfw_id"]
            )
            assert overridden.plot_writer is not None
            assert overridden.plot_writer["id"] == ids["nsfw_id"]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_main_registers_v3_routes_and_manages_v3_task_manager_lifespan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.database as database
    import app.main as main
    from app.services import feishu_ws

    route_paths = {getattr(route, "path", "") for route in main.app.routes}
    for expected in (
        "/api/sessions/{session_id}/hud",
        "/api/sessions/{session_id}/mode",
        "/api/sessions/{session_id}/director-note",
        "/api/sessions/{session_id}/checkpoints",
        "/api/sessions/{session_id}/checkpoints/{label}/load",
        "/api/sessions/{session_id}/branches",
        "/api/sessions/{session_id}/entities",
        "/api/sessions/{session_id}/entities/merge",
        "/api/sessions/{session_id}/arcs",
        "/api/sessions/{session_id}/search",
        "/api/sessions/{session_id}/roles",
        "/api/backends/{backend_id}/profile",
    ):
        assert expected in route_paths

    events: list[str] = []

    class Connection:
        async def run_sync(self, callback):
            events.append("db")

    class BeginContext:
        async def __aenter__(self):
            return Connection()

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class Engine:
        def begin(self):
            return BeginContext()

        async def dispose(self):
            events.append("dispose")

    class FakeV3Manager:
        def __init__(self, canon_store_arg, md_store_arg, session_factory_arg):
            events.append("v3-init")

        async def start(self):
            events.append("v3-start")

        async def stop(self):
            events.append("v3-stop")

    async def fake_migrate(engine):
        events.append("migrate")

    monkeypatch.setattr(settings, "memory_v2_enabled", False)
    monkeypatch.setattr(settings, "v3_engine_enabled", True)
    monkeypatch.setattr(main, "engine", Engine())
    monkeypatch.setattr(main, "_migrate_database", fake_migrate)
    monkeypatch.setattr(main, "V3TaskManager", FakeV3Manager)
    monkeypatch.setattr(database, "async_session", object())
    monkeypatch.setattr(feishu_ws, "set_session_factory", lambda factory: None)
    monkeypatch.setattr(feishu_ws, "start_ws_client", lambda: events.append("ws-start"))
    monkeypatch.setattr(feishu_ws, "stop_ws_client", lambda: events.append("ws-stop"))

    async with main.lifespan(main.app):
        events.append("serving")

    assert events == [
        "db",
        "migrate",
        "v3-init",
        "v3-start",
        "ws-start",
        "serving",
        "v3-stop",
        "ws-stop",
        "dispose",
    ]
