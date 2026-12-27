from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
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

from app import main
from app.config import settings
from app.database import get_db
from app.models.canon import StoryEntity, StoryTurn
from app.models.tables import Backend, Base, Character, Session
from app.routers import feishu as feishu_router
from app.routers import sessions as sessions_router
from app.routers import v3 as v3_router
from app.services import feishu_card_builder, feishu_ws_worker
from app.services import memory as memory_service
from app.services.canon_store import CanonStore
from app.services.db_migrations import migrate_database
from app.services.md_store import MarkdownMemoryStore
from app.services.prompt_policy import REQUIRED_OPENING
from app.services.web_research import CharacterResearchResult


async def _setup_v3_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    db_name: str = "v3_transport.db",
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

    monkeypatch.setattr(memory_service, "md_store", md_store)
    monkeypatch.setattr(main, "canon_store", canon_store)
    monkeypatch.setattr(main, "v3_task_manager", None)
    monkeypatch.setattr(main, "memory_task_manager", None)
    monkeypatch.setattr(settings, "v3_engine_enabled", True)
    monkeypatch.setattr(settings, "enable_action_suggestions", True)
    monkeypatch.setattr(settings, "enable_dice_checks", True)

    async def noop_usage(**kwargs):
        return None

    monkeypatch.setattr(sessions_router, "record_usage", noop_usage)
    monkeypatch.setattr(feishu_router, "record_usage", noop_usage)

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
                    "use_priming": False,
                    "use_adult_system_note": False,
                    "nsfw_capable": False,
                }
            ),
            is_default=True,
        )
        nsfw_b = Backend(
            name="nsfw-local",
            provider="openai",
            api_key="nsfw-key",
            model="grok-nsfw",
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
        db.add_all([director_b, plot_b, nsfw_b])
        await db.flush()

        char = Character(
            name="林清秋",
            description="古董行掌柜，冷静敏锐。",
            personality="外冷内热",
            scenario="细雨微凉的旧城古董行。",
            first_message="",
            example_dialogues="示例对话",
            system_prompt="",
        )
        db.add(char)
        await db.flush()

        session = Session(
            character_id=char.id,
            worldbook_ids="[]",
            feishu_chat_id="oc_v3_chat",
            user_name="沈舟",
            user_persona="古玩鉴定师",
            messages=None,
            status="active",
            scene_mode="auto",
            current_branch="main",
            director_backend_id=director_b.id,
            plot_writer_backend_id=plot_b.id,
            nsfw_writer_backend_id=nsfw_b.id,
        )
        db.add(session)
        await db.commit()
        await db.refresh(session)

        await canon_store.apply_state_delta(
            db,
            session.id,
            0,
            {
                "in_game_time": "深夜 22:30",
                "location": "古董行二楼茶室",
                "present_entities": ["林清秋"],
                "entity_updates": [
                    {
                        "canonical_name": "林清秋",
                        "tier": "lead",
                        "dynamic_state": {"mood": "警觉", "outfit": "墨青旗袍"},
                    }
                ],
                "arc_updates": [
                    {
                        "title": "失窃玉佩案",
                        "arc_type": "main_plot",
                        "objective": "查明古玉真正流向",
                        "current_stage": "线索浮现",
                    }
                ],
                "inventory_deltas": [
                    {"item_key": "jade_key", "name": "玉钥匙", "quantity": 1, "unit": "把"}
                ],
            },
        )
        await db.commit()

        ids = {
            "session_id": session.id,
            "character_id": char.id,
            "director_id": director_b.id,
            "plot_id": plot_b.id,
            "nsfw_id": nsfw_b.id,
        }

    return engine, factory, canon_store, md_store, ids


def _build_test_app(factory: async_sessionmaker[AsyncSession]) -> FastAPI:
    app = FastAPI()
    app.include_router(sessions_router.router)
    app.include_router(feishu_router.router)
    app.include_router(v3_router.router)

    async def _override_db():
        async with factory() as db:
            yield db

    app.dependency_overrides[get_db] = _override_db
    return app


# ── 1. V3 Commands via /api/sessions/{id}/message ────────────────────────────


@pytest.mark.asyncio
async def test_v3_commands_via_sessions_message_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, factory, canon_store, md_store, ids = await _setup_v3_env(
        tmp_path, monkeypatch, db_name="v3_cmds.db"
    )
    app = _build_test_app(factory)
    sid = ids["session_id"]

    async def fake_research(db, session_id, names, **kwargs):
        results = []
        for name in names:
            await canon_store.upsert_entity(
                db,
                session_id,
                canonical_name=name,
                static_card={
                    "identity": "民国著名学者",
                    "external_background": f"{name} 的公开百科资料摘要。",
                    "external_source": "zhwiki",
                },
            )
            results.append(
                CharacterResearchResult(
                    name=name,
                    canonical_title=name,
                    summary=f"{name} 的公开百科资料摘要。",
                    source="zhwiki",
                    source_url="https://zh.wikipedia.org/wiki/test",
                    fetched_at="2026-01-01T00:00:00Z",
                    found=True,
                )
            )
        return results

    monkeypatch.setattr(
        "app.services.web_research.research_and_enrich_entities",
        fake_research,
    )

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # /hud
            r_hud = await client.post(f"/api/sessions/{sid}/message", json={"content": "/hud"})
            assert r_hud.status_code == 200
            hud_body = r_hud.json()
            assert hud_body["scene_mode"] == "auto"
            assert hud_body["current_branch"] == "main"
            assert hud_body["director_backend_id"] == ids["director_id"]
            assert "古董行二楼茶室" in hud_body["messages"][-1]["content"]
            assert "失窃玉佩案" in hud_body["messages"][-1]["content"]

            # /mode
            r_mode_bad = await client.post(
                f"/api/sessions/{sid}/message", json={"content": "/mode unknown"}
            )
            assert r_mode_bad.status_code == 200
            assert "无效场景模式" in r_mode_bad.json()["messages"][-1]["content"]

            r_mode = await client.post(
                f"/api/sessions/{sid}/message", json={"content": "/mode conflict"}
            )
            assert r_mode.status_code == 200
            assert r_mode.json()["scene_mode"] == "conflict"
            assert "conflict" in r_mode.json()["messages"][-1]["content"]

            # /director add, list, clear
            r_dir_add = await client.post(
                f"/api/sessions/{sid}/message",
                json={"content": "/director 接下来安排黑衣人破窗而入"},
            )
            assert r_dir_add.status_code == 200
            assert "已注入导演指令" in r_dir_add.json()["messages"][-1]["content"]

            r_dir_list = await client.post(
                f"/api/sessions/{sid}/message", json={"content": "/director"}
            )
            assert "黑衣人破窗而入" in r_dir_list.json()["messages"][-1]["content"]

            r_dir_clear = await client.post(
                f"/api/sessions/{sid}/message", json={"content": "/director clear"}
            )
            assert "已清除" in r_dir_clear.json()["messages"][-1]["content"]

            # /save & /load
            r_save = await client.post(
                f"/api/sessions/{sid}/message", json={"content": "/save 茶室对峙前"}
            )
            assert r_save.status_code == 200
            assert "茶室对峙前" in r_save.json()["messages"][-1]["content"]

            async with factory() as db:
                await canon_store.apply_state_delta(
                    db, sid, 1, {"location": "码头仓库"}
                )
                await db.commit()

            r_load = await client.post(
                f"/api/sessions/{sid}/message", json={"content": "/load 茶室对峙前"}
            )
            assert r_load.status_code == 200
            assert "已读取存档" in r_load.json()["messages"][-1]["content"]
            async with factory() as db:
                world = await canon_store.get_world_snapshot(db, sid)
                assert world["location"] == "古董行二楼茶室"

            # /branch create, list, switch
            r_branch_new = await client.post(
                f"/api/sessions/{sid}/message", json={"content": "/branch what_if_escape"}
            )
            assert r_branch_new.status_code == 200
            assert r_branch_new.json()["current_branch"] == "what_if_escape"

            r_branch_list = await client.post(
                f"/api/sessions/{sid}/message", json={"content": "/branch"}
            )
            assert "what_if_escape" in r_branch_list.json()["messages"][-1]["content"]
            assert "main" in r_branch_list.json()["messages"][-1]["content"]

            r_branch_sw = await client.post(
                f"/api/sessions/{sid}/message", json={"content": "/branch switch main"}
            )
            assert r_branch_sw.status_code == 200
            assert r_branch_sw.json()["current_branch"] == "main"

            # /research
            r_research = await client.post(
                f"/api/sessions/{sid}/message", json={"content": "/research 梁思成"}
            )
            assert r_research.status_code == 200
            assert "梁思成" in r_research.json()["messages"][-1]["content"]
            async with factory() as db:
                entity = (
                    await db.execute(
                        select(StoryEntity).where(
                            StoryEntity.session_id == sid,
                            StoryEntity.canonical_name == "梁思成",
                        )
                    )
                ).scalar_one_or_none()
                assert entity is not None

            # /roles view, bind, clear
            r_roles = await client.post(
                f"/api/sessions/{sid}/message", json={"content": "/roles"}
            )
            assert r_roles.status_code == 200
            assert "director-main" in r_roles.json()["messages"][-1]["content"]

            r_roles_set = await client.post(
                f"/api/sessions/{sid}/message",
                json={"content": f"/roles archivist {ids['plot_id']}"},
            )
            assert r_roles_set.status_code == 200
            assert r_roles_set.json()["archivist_backend_id"] == ids["plot_id"]

            r_roles_clear = await client.post(
                f"/api/sessions/{sid}/message",
                json={"content": "/roles archivist clear"},
            )
            assert r_roles_clear.status_code == 200
            assert r_roles_clear.json()["archivist_backend_id"] is None
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_legacy_load_episode_context_caps_to_latest_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MarkdownMemoryStore(tmp_path)
    monkeypatch.setattr(memory_service, "md_store", store)
    for idx in range(1, 12):
        await store.write_text(1, f"episodes/episode-{idx:06d}.md", f"EPISODE-{idx}")

    episodes = await sessions_router._load_episode_context(1)
    assert episodes == ["EPISODE-9", "EPISODE-10", "EPISODE-11"]


# ── 2. SSE Stream meta Event with Action Suggestions & Dice Result ───────────


@pytest.mark.asyncio
async def test_sessions_stream_emits_v3_meta_event_before_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, factory, canon_store, md_store, ids = await _setup_v3_env(
        tmp_path, monkeypatch, db_name="v3_stream_meta.db"
    )
    app = _build_test_app(factory)
    sid = ids["session_id"]

    director_plan = {
        "scene_mode": "conflict",
        "content_rating": "sfw",
        "pacing_phase": "rising",
        "active_speakers": ["林清秋"],
        "beats": ["试图推开密室暗门并触发机关"],
        "dice_check": {
            "skill": "洞察",
            "difficulty": 12,
            "modifier": 3,
            "reason": "识破暗门机关",
        },
        "action_suggestions": [
            {"label": "推开暗门", "action": "我果断推开茶柜后的暗门。"},
            {"label": "询问林清秋", "action": "我转身低声询问林清秋暗门的来历。"},
        ],
    }

    async def fake_completion(**kwargs):
        return {
            "content": json.dumps(director_plan, ensure_ascii=False),
            "usage": {"prompt_tokens": 20, "completion_tokens": 30, "total_tokens": 50},
        }

    async def fake_stream(**kwargs):
        yield f"{REQUIRED_OPENING}\n\n"
        yield "林清秋伸手按住茶柜边缘，暗锁发出一声轻响。"
        yield {"usage": {"prompt_tokens": 40, "completion_tokens": 25, "total_tokens": 65}}

    monkeypatch.setattr(sessions_router, "chat_completion", fake_completion)
    monkeypatch.setattr(sessions_router, "chat_completion_stream", fake_stream)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                f"/api/sessions/{sid}/message/stream",
                json={"content": "我伸手检查茶柜后面的暗门。"},
            )
            assert resp.status_code == 200
            raw_lines = [
                line[6:]
                for line in resp.text.splitlines()
                if line.startswith("data: ")
            ]
            assert raw_lines[-1] == "[DONE]"
            json_events = [json.loads(item) for item in raw_lines[:-1]]
            deltas = [ev["delta"] for ev in json_events if "delta" in ev]
            metas = [ev["meta"] for ev in json_events if "meta" in ev]

            assert "".join(deltas).endswith("暗锁发出一声轻响。")
            assert len(metas) == 1
            assert "meta" in json_events[-1]

            meta = metas[0]
            assert meta["scene_mode"] == "conflict"
            assert meta["writer_role"] == "plot_writer"
            assert meta["escalated_to_nsfw"] is False
            assert meta["dice_result"]["skill"] == "洞察"
            assert meta["dice_result"]["difficulty"] == 12
            assert len(meta["action_suggestions"]) == 2
            assert meta["action_suggestions"][0]["label"] == "推开暗门"
    finally:
        await engine.dispose()


# ── 3. Feishu Card Builder Tests ─────────────────────────────────────────────


def test_feishu_card_builder_reply_and_hud_cards() -> None:
    dice = {
        "skill": "潜行穿过庭院",
        "roll": 17,
        "modifier": 2,
        "total": 19,
        "difficulty": 14,
        "outcome": "success",
    }
    suggestions = [
        {"label": "推门进入", "action": "推开偏厅木门进入"},
        {"label": "翻窗潜入", "action": "沿着檐角翻窗进入"},
        {"label": "原地观察", "action": "隐蔽在廊柱后继续观察"},
        {"label": "第四个应被截断", "action": "不应显示"},
    ]
    reply_card = feishu_card_builder.build_reply_card(
        "林清秋",
        "细雨顺着青瓦滑落。",
        action_suggestions=suggestions,
        dice_result=dice,
        scene_mode="conflict",
        writer_role="plot_writer",
        escalated_to_nsfw=False,
    )
    assert reply_card["header"]["title"]["content"] == "林清秋"
    assert reply_card["header"]["template"] == "orange"

    serialized = json.dumps(reply_card, ensure_ascii=False)
    assert "🎲 检定结果:" in serialized
    assert "潜行穿过庭院" in serialized
    assert "成功" in serialized

    action_elements = [el for el in reply_card["elements"] if el.get("tag") == "action"]
    assert len(action_elements) == 1
    buttons = action_elements[0]["actions"]
    assert len(buttons) == 3
    assert buttons[0]["value"]["action"] == "suggest_action"
    assert buttons[0]["value"]["text"] == "推开偏厅木门进入"

    note_elements = [el for el in reply_card["elements"] if el.get("tag") == "note"]
    assert len(note_elements) == 1
    note_text = note_elements[0]["elements"][0]["content"]
    assert "紧张冲突" in note_text
    assert "剧情写手" in note_text

    actions_card = feishu_card_builder.build_action_suggestions_card(
        suggestions, scene_mode="plot", writer_role="plot_writer"
    )
    assert actions_card is not None
    assert len(actions_card["elements"][0]["actions"]) == 3

    hud_card = feishu_card_builder.build_hud_card(
        {
            "branch_id": "main",
            "turn_number": 5,
            "in_game_time": "子夜",
            "location": "古董行二楼",
            "scene_mode": "plot",
            "forced_mode": "auto",
            "pacing_phase": "rising",
            "stagnation_count": 0,
            "present_entities": [
                {"canonical_name": "林清秋", "dynamic_state": {"mood": "专注"}}
            ],
            "active_arcs": [
                {"title": "失窃玉佩案", "arc_type": "main_plot", "current_stage": "追踪"}
            ],
            "relationships": [
                {
                    "source_name": "林清秋",
                    "target_name": "沈舟",
                    "relation_type": "partner",
                    "affection": 72,
                    "trust": 68,
                    "tension": 30,
                }
            ],
            "inventory": [{"name": "玉钥匙", "quantity": 1, "unit": "把"}],
            "director_notes": ["加快悬疑节奏"],
            "last_dice_result": dice,
            "action_suggestions": suggestions[:2],
            "writer_role": "plot_writer",
        },
        char_name="林清秋",
    )
    hud_json = json.dumps(hud_card, ensure_ascii=False)
    assert "世界状态 HUD" in hud_card["header"]["title"]["content"]
    assert "古董行二楼" in hud_json
    assert "失窃玉佩案" in hud_json
    assert "玉钥匙" in hud_json
    assert "加快悬疑节奏" in hud_json
    assert "suggest_action" in hud_json


# ── 4. Feishu Webhook Unified V3 Routing + Suggest Action Callback ───────────


@pytest.mark.asyncio
async def test_feishu_webhook_unified_v3_turn_and_suggest_action_callback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, factory, canon_store, md_store, ids = await _setup_v3_env(
        tmp_path, monkeypatch, db_name="v3_feishu_webhook.db"
    )
    app = _build_test_app(factory)

    director_plan = {
        "scene_mode": "plot",
        "content_rating": "sfw",
        "pacing_phase": "rising",
        "dice_check": {"skill": "说服", "difficulty": 11, "modifier": 2, "reason": "套出掌柜口风"},
        "action_suggestions": [
            {"label": "追问玉佩", "action": "我直视她的眼睛，追问玉佩下落。"},
            {"label": "查看账簿", "action": "我翻开案头摊开的旧账簿。"},
        ],
    }
    captured_calls: list[str] = []

    async def fake_completion(**kwargs):
        model = kwargs["model"]
        captured_calls.append(model)
        if model == "gpt-director":
            return {
                "content": json.dumps(director_plan, ensure_ascii=False),
                "usage": {"prompt_tokens": 12, "completion_tokens": 18, "total_tokens": 30},
            }
        last_user = kwargs["messages"][-1]["content"]
        return {
            "content": f"{REQUIRED_OPENING}\n\n林清秋回应了你的行动：{last_user}",
            "usage": {"prompt_tokens": 35, "completion_tokens": 25, "total_tokens": 60},
        }

    sent_cards: list[tuple[str, dict[str, Any]]] = []
    sent_texts: list[tuple[str, str]] = []

    async def fake_send_card(chat_id: str, card: dict[str, Any]):
        sent_cards.append((chat_id, card))
        return {"code": 0}

    async def fake_send_text(chat_id: str, text: str):
        sent_texts.append((chat_id, text))
        return {"code": 0}

    monkeypatch.setattr(feishu_router, "chat_completion", fake_completion)
    monkeypatch.setattr(feishu_router.feishu_client, "send_interactive_card", fake_send_card)
    monkeypatch.setattr(feishu_router.feishu_client, "send_text_message", fake_send_text)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/feishu/webhook",
                json={
                    "header": {"event_type": "im.message.receive_v1"},
                    "event": {
                        "message": {
                            "chat_id": "oc_v3_chat",
                            "message_type": "text",
                            "content": json.dumps({"text": "我轻叩桌面，试探她的口风。"}),
                        },
                        "sender": {"sender_id": {"open_id": "ou_player"}},
                    },
                },
            )
            assert resp.status_code == 200
            assert captured_calls == ["gpt-director", "claude-plot"]
            assert len(sent_cards) == 1
            card_json = json.dumps(sent_cards[0][1], ensure_ascii=False)
            assert "🎲 检定结果:" in card_json
            assert "suggest_action" in card_json
            assert "追问玉佩" in card_json

            resp_btn = await client.post(
                "/api/feishu/webhook",
                json={
                    "open_chat_id": "oc_v3_chat",
                    "open_id": "ou_player",
                    "action": {
                        "value": {
                            "action": "suggest_action",
                            "text": "我直视她的眼睛，追问玉佩下落。",
                        }
                    },
                },
            )
            assert resp_btn.status_code == 200
            assert len(sent_cards) == 2
            second_card_json = json.dumps(sent_cards[1][1], ensure_ascii=False)
            assert "追问玉佩下落" in second_card_json

            resp_hud = await client.post(
                "/api/feishu/webhook",
                json={
                    "header": {"event_type": "im.message.receive_v1"},
                    "event": {
                        "message": {
                            "chat_id": "oc_v3_chat",
                            "message_type": "text",
                            "content": json.dumps({"text": "/hud"}),
                        },
                        "sender": {"sender_id": {"open_id": "ou_player"}},
                    },
                },
            )
            assert resp_hud.status_code == 200
            assert len(sent_cards) == 3
            assert "世界状态 HUD" in sent_cards[2][1]["header"]["title"]["content"]

            resp_mode = await client.post(
                "/api/feishu/webhook",
                json={
                    "header": {"event_type": "im.message.receive_v1"},
                    "event": {
                        "message": {
                            "chat_id": "oc_v3_chat",
                            "message_type": "text",
                            "content": json.dumps({"text": "/mode daily"}),
                        },
                        "sender": {"sender_id": {"open_id": "ou_player"}},
                    },
                },
            )
            assert resp_mode.status_code == 200
            assert any("daily" in text for _, text in sent_texts)

            async with factory() as db:
                turns = (
                    await db.execute(
                        select(StoryTurn).where(StoryTurn.session_id == ids["session_id"])
                    )
                ).scalars().all()
                assert len(turns) == 2
    finally:
        await engine.dispose()


# ── 5. Feishu WS Worker: Meta Frame + Suggest Action Callback + /hud ─────────


class _FakeStreamResponse:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def iter_lines(self):
        yield from self._lines

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeHttpClient:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    @contextmanager
    def stream(self, method: str, url: str, **kwargs):
        yield _FakeStreamResponse(self._lines)


def test_ws_worker_parses_meta_frame_appends_dice_and_sends_suggestion_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meta_payload = {
        "scene_mode": "conflict",
        "writer_role": "plot_writer",
        "escalated_to_nsfw": False,
        "dice_result": {
            "skill": "闪避暗器",
            "roll": 18,
            "modifier": 1,
            "total": 19,
            "difficulty": 15,
            "outcome": "success",
        },
        "action_suggestions": [
            {"label": "顺势反击", "action": "我顺势拔出短刃反击黑影。"},
            {"label": "掩护林清秋", "action": "我先护着林清秋退到柱后。"},
        ],
    }
    sse_lines = [
        f"data: {json.dumps({'delta': '你侧身避开了飞来的铜钱。'}, ensure_ascii=False)}",
        f"data: {json.dumps({'meta': meta_payload}, ensure_ascii=False)}",
        "data: [DONE]",
    ]
    monkeypatch.setattr(
        feishu_ws_worker.httpx,
        "Client",
        lambda **kw: _FakeHttpClient(sse_lines),
    )

    final_updates: list[str] = []

    def fake_updater(card_id: str):
        class _DummyThread:
            def join(self, timeout=None):
                pass

        return (lambda text: None), (lambda text: final_updates.append(text)), _DummyThread()

    sent_cards: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(feishu_ws_worker, "_async_card_updater", fake_updater)
    monkeypatch.setattr(
        feishu_ws_worker, "send_card", lambda cid, card: sent_cards.append((cid, card))
    )
    monkeypatch.setattr("app.services.avatar.is_enabled", lambda chat_id: False)

    result = feishu_ws_worker._stream_llm_to_card(
        1, "闪避", "card_v3", chat_id="oc_ws_chat"
    )

    assert result == "你侧身避开了飞来的铜钱。"
    assert len(final_updates) == 1
    assert "🎲 检定结果:" in final_updates[0]
    assert "闪避暗器" in final_updates[0]
    assert "你侧身避开了飞来的铜钱。" in final_updates[0]

    assert len(sent_cards) == 1
    assert sent_cards[0][0] == "oc_ws_chat"
    buttons = sent_cards[0][1]["elements"][0]["actions"]
    assert len(buttons) == 2
    assert buttons[0]["value"] == {
        "action": "suggest_action",
        "text": "我顺势拔出短刃反击黑影。",
        "label": "顺势反击",
    }


def test_ws_worker_handles_suggest_action_callback_and_v3_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatched: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        feishu_ws_worker,
        "_handle_message",
        lambda chat_id, sender_id, text: dispatched.append((chat_id, sender_id, text)),
    )

    feishu_ws_worker._handle_card_action(
        "oc_ws_chat",
        action_value={"action": "suggest_action", "text": "我推开暗门走进去。"},
        sender_id="ou_123",
        async_dispatch=False,
    )
    assert dispatched == [("oc_ws_chat", "ou_123", "我推开暗门走进去。")]

    sdk_calls: list[tuple[str, Any, Any, str]] = []
    monkeypatch.setattr(
        feishu_ws_worker,
        "_handle_card_action",
        lambda cid, option=None, *, action_value=None, sender_id="", async_dispatch=False: sdk_calls.append(
            (cid, option, action_value, sender_id)
        ),
    )
    fake_event = SimpleNamespace(
        event=SimpleNamespace(
            action=SimpleNamespace(
                option=None,
                value={"action": "suggest_action", "text": "检查桌底夹层"},
            ),
            context=SimpleNamespace(open_chat_id="oc_ws_chat"),
            operator=SimpleNamespace(open_id="ou_789"),
        )
    )
    feishu_ws_worker._on_card_action(fake_event)
    assert sdk_calls == [
        (
            "oc_ws_chat",
            None,
            {"action": "suggest_action", "text": "检查桌底夹层"},
            "ou_789",
        )
    ]

    sent_cards: list[tuple[str, dict[str, Any]]] = []
    sent_texts: list[tuple[str, str]] = []
    monkeypatch.setattr(
        feishu_ws_worker, "send_card", lambda cid, card: sent_cards.append((cid, card))
    )
    monkeypatch.setattr(
        feishu_ws_worker, "send_text", lambda cid, text: sent_texts.append((cid, text))
    )

    def fake_api_get(path: str):
        if path == "/api/sessions?lite=true":
            return [
                {
                    "id": 9,
                    "feishu_chat_id": "oc_ws_chat",
                    "status": "active",
                    "character_id": 2,
                }
            ]
        if path == "/api/characters":
            return [{"id": 2, "name": "林清秋"}]
        if path == "/api/sessions/9/hud":
            return {
                "branch_id": "main",
                "turn_number": 3,
                "in_game_time": "黄昏",
                "location": "书房",
                "scene_mode": "plot",
                "forced_mode": "auto",
                "pacing_phase": "rising",
                "stagnation_count": 0,
            }
        return []

    monkeypatch.setattr(feishu_ws_worker, "api_get", fake_api_get)
    feishu_ws_worker._handle_command("/hud", "oc_ws_chat", "ou_123")
    assert len(sent_cards) == 1
    assert "世界状态 HUD" in sent_cards[0][1]["header"]["title"]["content"]

    feishu_ws_worker._handle_command("/help", "oc_ws_chat", "ou_123")
    help_msg = sent_texts[-1][1]
    for cmd_name in ("/hud", "/mode", "/director", "/save", "/load", "/branch", "/research", "/roles"):
        assert cmd_name in help_msg
