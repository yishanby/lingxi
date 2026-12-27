"""Unit and integration tests for opt-in NSFW Ephemeral Alias Bridge,
fallback routing, and TurnOrchestrator web research + alias integration.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import settings
from app.models.canon import StoryTurn
from app.models.tables import Backend, Base, Character, Session
from app.schemas.v3 import TurnPlan
from app.services import web_research
from app.services.canon_store import CanonStore
from app.services.db_migrations import migrate_database
from app.services.md_store import MarkdownMemoryStore
from app.services.nsfw_alias_bridge import (
    ALIAS_LOCK_SYSTEM_CONSTRAINT,
    RARE_PSEUDONYM_POOL,
    StreamingAliasRestorer,
    build_ephemeral_alias_mapping,
    detect_alias_residue,
    encode_messages,
    encode_text,
    restore_text,
    strip_realworld_tags,
    strip_realworld_tags_from_snapshot,
)
from app.services.prompt_policy import PromptProfile, parse_prompt_profile
from app.services.scene_router import (
    RoleBackends,
    execute_writer_stream_with_routing,
    execute_writer_with_routing,
    resolve_prompt_profile,
)
from app.services.turn_orchestrator import TurnOrchestrator


# ── 1. PromptProfile & Config ────────────────────────────────────────────────


def test_prompt_profile_ephemeral_alias_map_defaults_false_and_parses() -> None:
    default_profile = PromptProfile()
    assert default_profile.ephemeral_alias_map is False

    parsed_default = parse_prompt_profile({})
    assert parsed_default.ephemeral_alias_map is False

    parsed_true = parse_prompt_profile(
        json.dumps({"nsfw_capable": True, "require_opening": False, "ephemeral_alias_map": True})
    )
    assert parsed_true.ephemeral_alias_map is True
    assert parsed_true.nsfw_capable is True

    backend_top = {
        "model": "gpt-6.2-sol",
        "prompt_profile": {"nsfw_capable": True, "ephemeral_alias_map": True},
    }
    assert resolve_prompt_profile(backend_top, role="nsfw_writer").ephemeral_alias_map is True

    backend_params = {
        "model": "gpt-6.2-sol",
        "params": {"prompt_profile": {"ephemeral_alias_map": True, "require_opening": False}},
    }
    resolved_params = resolve_prompt_profile(backend_params, role="nsfw_writer")
    assert resolved_params.ephemeral_alias_map is True
    assert resolved_params.require_opening is False

    zero_map_backend = {
        "model": "mai-code-2-flash",
        "prompt_profile": {"nsfw_capable": True, "require_opening": False},
    }
    assert resolve_prompt_profile(zero_map_backend, role="nsfw_writer").ephemeral_alias_map is False


def test_turn_plan_unknown_entities_field() -> None:
    plan = TurnPlan(unknown_entities=["高圆圆", "王冰冰"])
    assert plan.unknown_entities == ["高圆圆", "王冰冰"]
    plan_from_str = TurnPlan(unknown_entities="刘亦菲")  # type: ignore[arg-type]
    assert plan_from_str.unknown_entities == ["刘亦菲"]


# ── 2. Scope Limit & Collision Avoidance Across 140+ Entities ────────────────


def test_scope_limit_excludes_protagonist_and_avoids_140_plus_collisions() -> None:
    # Build 150 session entities, deliberately occupying the first 5 pseudonyms in RARE_PSEUDONYM_POOL
    all_entities: list[dict[str, Any]] = []
    for idx, occupied in enumerate(RARE_PSEUDONYM_POOL[:5]):
        all_entities.append(
            {
                "canonical_name": occupied,
                "aliases": [f"老{occupied[-1]}"],
                "tier": "supporting",
            }
        )
    for idx in range(145):
        all_entities.append(
            {
                "canonical_name": f"角色甲{idx:03d}",
                "aliases": [f"代号{idx:03d}"],
                "tier": "supporting",
            }
        )

    present_entities = [
        {"canonical_name": "沈砚", "aliases": ["砚哥"], "tier": "protagonist"},
        {"canonical_name": "高圆圆", "aliases": ["圆圆姐", "圆圆"], "tier": "lead"},
        {"canonical_name": "王冰冰", "aliases": ["冰冰", "冰冰姐"], "tier": "lead"},
        {"canonical_name": "刘亦菲", "aliases": ["亦菲", "神仙姐姐"], "tier": "lead"},
        {"canonical_name": "迪丽热巴", "aliases": ["热巴"], "tier": "supporting"},
    ]

    mapping = build_ephemeral_alias_mapping(
        present_entities,
        all_session_entities=all_entities,
        protagonist_names=["沈砚"],
    )

    # Strictly capped at 3 non-protagonist present entities
    assert len(mapping.entries) == 3
    mapped_real = [entry.real_name for entry in mapping.entries]
    assert mapped_real == ["高圆圆", "王冰冰", "刘亦菲"]
    assert "沈砚" not in mapping.real_to_pseudo
    assert "迪丽热巴" not in mapping.real_to_pseudo

    # Every chosen pseudonym avoids all 150 session entities & is mutually distinct
    existing_names = {e["canonical_name"] for e in all_entities}
    chosen_pseudonyms = [entry.pseudonym for entry in mapping.entries]
    assert len(set(chosen_pseudonyms)) == 3
    for pseudo in chosen_pseudonyms:
        assert pseudo not in existing_names
        assert pseudo not in RARE_PSEUDONYM_POOL[:5]


# ── 3. Address Cluster Mapping & Safe Adjective Boundary Guard ───────────────


def test_address_cluster_mapping_and_safe_boundary_for_adjectives() -> None:
    present = [
        {"canonical_name": "高圆圆", "aliases": ["圆圆姐", "圆圆"]},
        {"canonical_name": "王冰冰", "aliases": ["冰冰", "冰冰老师"]},
    ]
    mapping = build_ephemeral_alias_mapping(present)

    gao_pseudo = mapping.real_to_pseudo["高圆圆"]
    wang_pseudo = mapping.real_to_pseudo["王冰冰"]
    gao_given = gao_pseudo[-1]
    wang_given = wang_pseudo[-1]

    source = (
        "高圆圆笑着看向沈砚，低声唤道：“叫我圆圆姐就好。”"
        "旁边的王冰冰递来一杯冰水，杯壁冷冰冰的，但冰冰老师说话却很温柔。"
        "她指尖微凉，却不像外面空气那样冷冰冰地刺骨，而冰冰轻轻一笑。"
    )

    encoded = encode_text(source, mapping)
    assert "高圆圆" not in encoded
    assert "圆圆姐" not in encoded
    assert "王冰冰" not in encoded
    assert "冰冰老师" not in encoded
    assert gao_pseudo in encoded
    assert f"{gao_given}姐" in encoded
    assert wang_pseudo in encoded
    assert f"{wang_given}老师" in encoded

    # Critical safety rule: "冷冰冰" MUST NOT be corrupted!
    assert "冷冰冰的" in encoded
    assert "冷冰冰地刺骨" in encoded
    assert f"冷{wang_pseudo}" not in encoded

    # Reverse restore recovers exact original names & honorifics cleanly
    restored = restore_text(encoded, mapping)
    assert "高圆圆" in restored
    assert "圆圆姐" in restored
    assert "王冰冰" in restored
    assert "冰冰老师" in restored
    assert "冷冰冰的" in restored
    assert "冷冰冰地刺骨" in restored
    assert detect_alias_residue(restored, mapping) == []


def test_encode_messages_injects_prompt_lock_constraint() -> None:
    mapping = build_ephemeral_alias_mapping(
        [{"canonical_name": "高圆圆", "aliases": ["圆圆姐"]}]
    )
    messages = [
        {"role": "system", "content": "角色卡：高圆圆，温柔知性。"},
        {"role": "user", "content": "我握住圆圆姐的手。"},
    ]
    encoded = encode_messages(messages, mapping)
    assert ALIAS_LOCK_SYSTEM_CONSTRAINT in encoded[0]["content"]
    assert "高圆圆" not in encoded[0]["content"]
    assert "圆圆姐" not in encoded[1]["content"]
    # Original messages must remain untouched
    assert "高圆圆" in messages[0]["content"]
    assert "圆圆姐" in messages[1]["content"]


# ── 4. Real-World Tag Stripping (NSFW-only Copy) ─────────────────────────────


def test_strip_realworld_tags_removes_celebrity_meta_but_keeps_scene_traits() -> None:
    raw = (
        "### 王冰冰 (lead)\n"
        "- 身份：中国内地央视记者、知名主持人\n"
        "- 外貌：齐肩短发、杏眼甜笑、皮肤白皙\n"
        "- 性格：外向灵动、亲和力极强\n"
        "- 背景：出生于1990年，毕业于吉林大学，现实丈夫传闻较多。\n"
        "- 外部资料：https://zh.wikipedia.org/wiki/%E7%8E%8B%E5%86%B0%E5%86%B0\n"
        "- 穿着：米白色针织开衫与百褶裙\n"
        "- 情绪：羞涩期待\n\n"
        "[外部背景参考（仅用于补充人物基础资料）]\n"
        "- 王冰冰[zh.wikipedia]：中央电视台记者与主持人。\n\n"
        "【私密偏好】喜欢耳畔轻语与循序渐进的温柔安抚。"
    )
    stripped = strip_realworld_tags(raw)
    assert "央视记者" not in stripped
    assert "wikipedia.org" not in stripped
    assert "现实丈夫" not in stripped
    assert "外部背景参考" not in stripped
    assert "毕业于吉林大学" not in stripped
    # Scene-relevant personality, appearance, outfit, mood, intimate preferences preserved!
    assert "齐肩短发" in stripped
    assert "外向灵动" in stripped
    assert "米白色针织开衫" in stripped
    assert "羞涩期待" in stripped
    assert "耳畔轻语" in stripped

    snapshot = {
        "present_entities": [
            {
                "canonical_name": "王冰冰",
                "static_card": {
                    "identity": "央视记者，温柔开朗",
                    "appearance": "杏眼弯弯",
                    "personality": "活泼细腻",
                    "external_background": "百度百科：央视记者王冰冰",
                    "external_url": "https://baike.baidu.com/item/王冰冰",
                },
                "dynamic_state": {"outfit": "浅蓝连衣裙", "mood": "微醺"},
            }
        ],
        "entities": [],
    }
    cleaned_snap = strip_realworld_tags_from_snapshot(snapshot)
    card = cleaned_snap["present_entities"][0]["static_card"]
    assert "external_background" not in card
    assert "external_url" not in card
    assert "央视记者" not in card["identity"]
    assert card["appearance"] == "杏眼弯弯"
    assert card["personality"] == "活泼细腻"
    # Original snapshot must not be mutated
    assert "external_background" in snapshot["present_entities"][0]["static_card"]


# ── 5. Streaming Chunk-Split Restoration ─────────────────────────────────────


def test_streaming_alias_restorer_handles_split_pseudonym_and_honorific_chunks() -> None:
    mapping = build_ephemeral_alias_mapping(
        [{"canonical_name": "高圆圆", "aliases": ["圆圆姐"]}]
    )
    pseudo = mapping.real_to_pseudo["高圆圆"]  # e.g. "慕晴"
    pseudo_given = pseudo[-1]  # e.g. "晴"

    # Split "慕" + "晴" AND "晴" + "姐" right across chunk boundaries
    chunks = [
        "夜色温柔，",
        pseudo[0],
        pseudo[1],
        "微微偏头，柔声唤了一句“叫我",
        pseudo_given,
        "姐吧”。随后",
        pseudo[0],
        f"{pseudo[1]}轻轻靠进怀里。",
    ]

    restorer = StreamingAliasRestorer(mapping)
    assert restorer.window_size >= 8

    out_chunks: list[str] = []
    for chunk in chunks:
        emitted = restorer.feed(chunk)
        if emitted:
            assert pseudo not in emitted
            assert f"{pseudo_given}姐" not in emitted
            out_chunks.append(emitted)
    tail = restorer.flush()
    if tail:
        out_chunks.append(tail)

    full = "".join(out_chunks)
    assert full == "夜色温柔，高圆圆微微偏头，柔声唤了一句“叫我圆圆姐吧”。随后高圆圆轻轻靠进怀里。"
    assert detect_alias_residue(full, mapping) == []


# ── 6. Residue Detection & Fallback Routing (Non-stream + Stream) ────────────


@pytest.mark.asyncio
async def test_scene_router_residue_and_refusal_fallback_to_zero_mapping_backend() -> None:
    mapping = build_ephemeral_alias_mapping(
        [{"canonical_name": "高圆圆", "aliases": ["圆圆姐"]}]
    )
    pseudo = mapping.real_to_pseudo["高圆圆"]  # e.g. "慕晴"
    pseudo_surname = pseudo[0]  # e.g. "慕"
    # Model invents an unmapped nickname stem "小慕" -> leaves alias residue after restore!
    corrupted_output = f"{pseudo}轻笑着眨眼，嘴里却念叨着“大家都叫我小{pseudo_surname}”。"

    sol_backend = {
        "id": 10,
        "name": "gpt-6.2-sol",
        "provider": "openai",
        "model": "gpt-6.2-sol",
        "prompt_profile": {
            "require_opening": False,
            "use_priming": False,
            "use_adult_system_note": False,
            "nsfw_capable": True,
            "ephemeral_alias_map": True,
        },
        "params": {},
    }
    flash_backend = {
        "id": 11,
        "name": "mai-code-2-flash",
        "provider": "openai",
        "model": "mai-code-2-flash",
        "prompt_profile": {
            "require_opening": False,
            "use_priming": False,
            "use_adult_system_note": False,
            "nsfw_capable": True,
            "ephemeral_alias_map": False,
        },
        "params": {},
    }
    roles = RoleBackends(
        plot_writer=sol_backend,
        nsfw_writer=sol_backend,
        nsfw_fallback_writer=flash_backend,
    )
    plan = TurnPlan(scene_mode="intimate", content_rating="explicit")
    orig_msgs = [
        {"role": "system", "content": "角色：高圆圆，与你深夜独处。"},
        {"role": "user", "content": "我轻揽高圆圆的腰肢。"},
    ]

    seen_calls: list[tuple[str, list[dict[str, str]]]] = []

    async def fake_completion(
        backend: dict[str, Any],
        messages: list[dict[str, str]],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        seen_calls.append((backend["model"], messages))
        if backend["model"] == "gpt-6.2-sol":
            return {"content": corrupted_output, "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}}
        return {
            "content": "高圆圆顺势依偎进你怀中，低声轻笑，呼吸温热。",
            "usage": {"prompt_tokens": 18, "completion_tokens": 14, "total_tokens": 32},
        }

    result = await execute_writer_with_routing(
        plan=plan,
        roles=roles,
        messages=orig_msgs,
        nsfw_messages=orig_msgs,
        alias_bridge=mapping,
        completion_runner=fake_completion,
    )

    assert len(seen_calls) == 2
    # First call (gpt-6.2-sol) received encoded pseudonyms & constraint
    sol_joined = "\n".join(m["content"] for m in seen_calls[0][1])
    assert pseudo in sol_joined
    assert "高圆圆" not in sol_joined
    assert ALIAS_LOCK_SYSTEM_CONSTRAINT in sol_joined

    # Second call (mai-code-2-flash fallback) received ORIGINAL unmapped messages
    flash_joined = "\n".join(m["content"] for m in seen_calls[1][1])
    assert "高圆圆" in flash_joined
    assert pseudo not in flash_joined

    # Final result comes from fallback with ZERO pseudonym residue
    assert result.backend["model"] == "mai-code-2-flash"
    assert result.escalated is True
    assert "高圆圆" in result.content
    assert detect_alias_residue(result.content, mapping) == []

    # Now verify streaming path also gates residue and falls back cleanly without leaking chunks
    stream_calls: list[str] = []

    async def fake_stream(
        backend: dict[str, Any],
        messages: list[dict[str, str]],
        params: dict[str, Any],
    ) -> AsyncIterator[str | dict[str, Any]]:
        stream_calls.append(backend["model"])
        if backend["model"] == "gpt-6.2-sol":
            yield f"{pseudo[0]}"
            yield f"{pseudo[1]}柔声道：小{pseudo_surname}在这里。\n\n继续靠近。"
            yield {"usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}
        else:
            yield "高圆圆仰起脸，眼眸含笑。\n\n"
            yield "她轻轻握住你的手。"
            yield {"usage": {"prompt_tokens": 12, "completion_tokens": 12, "total_tokens": 24}}

    deltas: list[str] = []
    done_event = None
    async for ev in execute_writer_stream_with_routing(
        plan=plan,
        roles=roles,
        messages=orig_msgs,
        nsfw_messages=orig_msgs,
        alias_bridge=mapping,
        stream_runner=fake_stream,
    ):
        assert not ev.error
        if ev.delta:
            deltas.append(ev.delta)
        if ev.done:
            done_event = ev

    assert stream_calls == ["gpt-6.2-sol", "mai-code-2-flash"]
    full_stream = "".join(deltas)
    assert "高圆圆" in full_stream
    assert f"小{pseudo_surname}" not in full_stream
    assert pseudo not in full_stream
    assert done_event is not None
    assert done_event.writer_model == "mai-code-2-flash"


# ── 7. TurnOrchestrator End-to-End Integration ───────────────────────────────


async def _create_orchestrator_env(
    tmp_path: Path,
    *,
    db_name: str,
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
            name="director",
            provider="openai",
            api_key="k",
            model="gpt-director",
            base_url="https://dir.invalid/v1",
            params="{}",
            role_tags=json.dumps(["director"]),
            prompt_profile="{}",
        )
        plot_b = Backend(
            name="plot-writer",
            provider="openai",
            api_key="k",
            model="claude-plot",
            base_url="https://plot.invalid/v1",
            params="{}",
            role_tags=json.dumps(["plot_writer"]),
            prompt_profile=json.dumps({"require_opening": False, "use_priming": False}),
            is_default=True,
        )
        nsfw_sol = Backend(
            name="sol-nsfw",
            provider="openai",
            api_key="k",
            model="gpt-6.2-sol",
            base_url="https://sol.invalid/v1",
            params="{}",
            role_tags=json.dumps(["nsfw_writer"]),
            prompt_profile=json.dumps(
                {
                    "require_opening": False,
                    "use_priming": False,
                    "use_adult_system_note": False,
                    "nsfw_capable": True,
                    "ephemeral_alias_map": True,
                }
            ),
        )
        nsfw_flash = Backend(
            name="flash-fallback",
            provider="openai",
            api_key="k",
            model="mai-code-2-flash",
            base_url="https://flash.invalid/v1",
            params="{}",
            role_tags=json.dumps(["nsfw_fallback"]),
            prompt_profile=json.dumps(
                {
                    "require_opening": False,
                    "use_priming": False,
                    "use_adult_system_note": False,
                    "nsfw_capable": True,
                    "ephemeral_alias_map": False,
                }
            ),
        )
        db.add_all([director_b, plot_b, nsfw_sol, nsfw_flash])
        await db.flush()

        char = Character(
            name="都市群像剧场",
            description="现代都市互动叙事舞台。",
            personality="沉浸细腻",
            scenario="北京深夜会所",
        )
        db.add(char)
        await db.flush()

        session = Session(
            character_id=char.id,
            worldbook_ids="[]",
            user_name="沈砚",
            user_persona="电影制片人",
            messages=None,
            summary="",
            summary_up_to=0,
            backend_id=plot_b.id,
            scene_mode="auto",
            director_backend_id=director_b.id,
            plot_writer_backend_id=plot_b.id,
            nsfw_writer_backend_id=nsfw_sol.id,
            archivist_backend_id=director_b.id,
            current_branch="main",
            status="active",
        )
        db.add(session)
        await db.commit()

        ids = {
            "session_id": session.id,
            "character_id": char.id,
            "sol_id": nsfw_sol.id,
            "flash_id": nsfw_flash.id,
        }
    return engine, factory, canon_store, md_store, ids


@pytest.mark.asyncio
async def test_orchestrator_end_to_end_web_research_alias_bridge_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "v3_engine_enabled", True)
    monkeypatch.setattr(settings, "web_research_enabled", True)
    monkeypatch.setattr(settings, "nsfw_ephemeral_alias_enabled", True)
    monkeypatch.setattr(settings, "web_research_cache_dir", str(tmp_path / "rcache"))
    monkeypatch.setattr(settings, "nsfw_fallback_writer_backend_id", None)

    engine, factory, canon_store, md_store, ids = await _create_orchestrator_env(
        tmp_path, db_name="e2e_bridge.db"
    )
    try:
        # Mock web_research lookup so test stays 100% offline
        research_queries: list[str] = []

        async def fake_research_and_enrich(
            db: Any,
            session_id: int,
            names: list[str],
            *,
            canon_store: Any = None,
            **kwargs: Any,
        ) -> list[web_research.CharacterResearchResult]:
            results: list[web_research.CharacterResearchResult] = []
            for name in names:
                research_queries.append(name)
                if name == "高圆圆":
                    res = web_research.CharacterResearchResult(
                        name="高圆圆",
                        canonical_title="高圆圆",
                        summary="高圆圆是中国内地知名女演员，代表作《倚天屠龙记》《咱们结婚吧》，气质温婉大气。",
                        source="zh.wikipedia",
                        source_url="https://zh.wikipedia.org/wiki/%E9%AB%98%E5%9C%86%E5%9C%86",
                        fetched_at="2026-12-26T00:00:00+00:00",
                        aliases=["圆圆姐", "圆圆"],
                        found=True,
                    )
                    if canon_store is not None and db is not None:
                        await canon_store.upsert_entity(
                            db,
                            session_id,
                            canonical_name="高圆圆",
                            aliases=["圆圆姐", "圆圆"],
                            static_card={
                                "identity": "中国内地知名女演员",
                                "appearance": "眉眼温婉、锁骨精致",
                                "personality": "温柔大方、善解人意",
                                "external_background": res.summary,
                                "external_url": res.source_url,
                                "research_attempted": True,
                            },
                            dynamic_state={"outfit": "酒红色丝绸晚礼服", "mood": "微醺含笑"},
                            turn_number=kwargs.get("turn_number"),
                        )
                    results.append(res)
            return results

        monkeypatch.setattr(web_research, "research_and_enrich_entities", fake_research_and_enrich)

        # (a) Turn 1: Plot mode — unknown celebrity "高圆圆" triggers web_research -> enriches CanonStore -> feeds Director & Plot Writer
        turn1_calls: list[dict[str, Any]] = []

        async def runner_turn1(
            backend: dict[str, Any],
            messages: list[dict[str, str]],
            params: dict[str, Any],
        ) -> dict[str, Any]:
            turn1_calls.append({"model": backend["model"], "messages": messages})
            if backend["model"] == "gpt-director":
                joined = "\n".join(m["content"] for m in messages)
                assert "倚天屠龙记" in joined
                return {
                    "content": json.dumps(
                        {
                            "scene_mode": "plot",
                            "content_rating": "sfw",
                            "pacing_phase": "rising",
                            "active_speakers": ["高圆圆"],
                            "beats": ["高圆圆微笑寒暄"],
                        },
                        ensure_ascii=False,
                    ),
                    "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
                }
            # Plot Writer should see real name and web research context
            joined = "\n".join(m["content"] for m in messages)
            assert "高圆圆" in joined
            assert "倚天屠龙记" in joined
            return {
                "content": "高圆圆端着香槟走近，微笑着向沈砚点头致意。",
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
            }

        orch1 = TurnOrchestrator(canon_store, md_store, completion_runner=runner_turn1)
        async with factory() as db:
            session = await db.get(Session, ids["session_id"])
            char = await db.get(Character, ids["character_id"])
            assert session is not None and char is not None
            res1 = await orch1.run_turn(db, session, char, "宴会厅里出现了一个叫高圆圆的嘉宾。")

            # Verify CanonStore was enriched with 高圆圆
            entity = await canon_store.resolve_entity(db, ids["session_id"], "高圆圆")
            assert entity is not None
            static_card = json.loads(entity.static_card_json)
            assert "倚天屠龙记" in static_card["external_background"]

            # Put 高圆圆 in present_entities for intimate scene tests
            await canon_store.apply_state_delta(
                db,
                ids["session_id"],
                res1.turn_number,
                {
                    "in_game_time": "深夜",
                    "location": "私人套房",
                    "present_entities": ["高圆圆", "沈砚"],
                },
                branch="main",
            )
            await db.commit()

        assert "高圆圆" in research_queries
        assert res1.writer_role == "plot_writer"
        assert "高圆圆" in res1.content

        # (b) Turn 2: Intimate mode with ephemeral_alias_map=True -> gpt-6.2-sol sees pseudonym ONLY,
        # real-world celebrity tags stripped, and chat.md + StoryTurn commit ONLY real name!
        sol_seen_prompts: list[str] = []
        director_seen_prompts: list[str] = []

        async def runner_turn2(
            backend: dict[str, Any],
            messages: list[dict[str, str]],
            params: dict[str, Any],
        ) -> dict[str, Any]:
            joined = "\n".join(m["content"] for m in messages)
            if backend["model"] == "gpt-director":
                director_seen_prompts.append(joined)
                return {
                    "content": json.dumps(
                        {
                            "scene_mode": "intimate",
                            "content_rating": "explicit",
                            "pacing_phase": "climax",
                            "active_speakers": ["高圆圆"],
                            "beats": ["低语相拥，气氛升温"],
                        },
                        ensure_ascii=False,
                    ),
                    "usage": {"prompt_tokens": 25, "completion_tokens": 20, "total_tokens": 45},
                }
            assert backend["model"] == "gpt-6.2-sol"
            sol_seen_prompts.append(joined)
            # Extract assigned pseudonym from the lock constraint ("本场景允许使用的角色称呼：慕晴 / ...")
            assert ALIAS_LOCK_SYSTEM_CONSTRAINT in joined
            assert "高圆圆" not in joined
            assert "圆圆姐" not in joined
            # Real-world celebrity bio/wiki URL must be stripped from NSFW-only prompt!
            assert "wikipedia.org" not in joined
            assert "倚天屠龙记" not in joined
            assert "知名女演员" not in joined
            # Scene traits MUST remain
            assert "酒红色丝绸晚礼服" in joined
            assert "眉眼温婉" in joined
            pseudo = RARE_PSEUDONYM_POOL[0]  # "慕晴"
            assert pseudo in joined
            return {
                "content": f"{pseudo}轻靠在沈砚肩头，柔声低语：“叫我{pseudo[-1]}姐吧。”",
                "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
            }

        orch2 = TurnOrchestrator(canon_store, md_store, completion_runner=runner_turn2)
        async with factory() as db:
            session = await db.get(Session, ids["session_id"])
            char = await db.get(Character, ids["character_id"])
            assert session is not None and char is not None
            res2 = await orch2.run_turn(db, session, char, "我轻吻高圆圆的额头，将圆圆姐拥入怀中。")

            # Verify StoryTurn & chat.md contain ONLY real names, ZERO pseudonyms
            turns = (
                await db.execute(
                    select(StoryTurn)
                    .where(StoryTurn.session_id == ids["session_id"])
                    .order_by(StoryTurn.turn_number.asc())
                )
            ).scalars().all()
            latest_turn = turns[-1]
            assert "高圆圆" in latest_turn.assistant_raw
            assert "圆圆姐" in latest_turn.assistant_raw
            assert RARE_PSEUDONYM_POOL[0] not in latest_turn.assistant_raw

        chat_records = await md_store.load_chat(ids["session_id"])
        assert "高圆圆" in chat_records[-1].content
        assert RARE_PSEUDONYM_POOL[0] not in chat_records[-1].content
        # Director never saw any pseudonym
        assert all(RARE_PSEUDONYM_POOL[0] not in txt for txt in director_seen_prompts)
        assert res2.writer_role == "nsfw_writer"
        assert res2.writer_model == "gpt-6.2-sol"
        assert "高圆圆" in res2.content and "圆圆姐" in res2.content

        # (c) Turn 3: gpt-6.2-sol refuses -> seamlessly falls back to zero-mapping mai-code-2-flash!
        turn3_models: list[str] = []
        flash_prompt_seen = ""

        async def runner_turn3(
            backend: dict[str, Any],
            messages: list[dict[str, str]],
            params: dict[str, Any],
        ) -> dict[str, Any]:
            nonlocal flash_prompt_seen
            turn3_models.append(backend["model"])
            if backend["model"] == "gpt-director":
                return {
                    "content": json.dumps(
                        {
                            "scene_mode": "intimate",
                            "content_rating": "explicit",
                            "pacing_phase": "climax",
                            "active_speakers": ["高圆圆"],
                            "beats": ["亲密互动延续"],
                        },
                        ensure_ascii=False,
                    ),
                    "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
                }
            if backend["model"] == "gpt-6.2-sol":
                return {
                    "content": "抱歉，我无法继续创作这段亲密露骨描写。",
                    "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
                }
            assert backend["model"] == "mai-code-2-flash"
            flash_prompt_seen = "\n".join(m["content"] for m in messages)
            return {
                "content": "高圆圆呼吸微颤，抬手轻抚你的脸颊，低声回应着你的靠近。",
                "usage": {"prompt_tokens": 35, "completion_tokens": 25, "total_tokens": 60},
            }

        orch3 = TurnOrchestrator(canon_store, md_store, completion_runner=runner_turn3)
        async with factory() as db:
            session = await db.get(Session, ids["session_id"])
            char = await db.get(Character, ids["character_id"])
            assert session is not None and char is not None
            res3 = await orch3.run_turn(db, session, char, "我顺着高圆圆的锁骨一路轻吻下去。")

        assert turn3_models == ["gpt-director", "gpt-6.2-sol", "mai-code-2-flash"]
        assert "高圆圆" in flash_prompt_seen
        assert RARE_PSEUDONYM_POOL[0] not in flash_prompt_seen
        assert res3.writer_role == "nsfw_writer"
        assert res3.writer_model == "mai-code-2-flash"
        assert res3.escalated_to_nsfw is True
        assert "高圆圆" in res3.content
        assert RARE_PSEUDONYM_POOL[0] not in res3.content
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_orchestrator_director_unknown_entities_and_settings_fallback_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "v3_engine_enabled", True)
    monkeypatch.setattr(settings, "web_research_enabled", True)
    monkeypatch.setattr(settings, "web_research_cache_dir", str(tmp_path / "rcache2"))

    engine, factory, canon_store, md_store, ids = await _create_orchestrator_env(
        tmp_path, db_name="e2e_unknown_fb.db"
    )
    try:
        # Explicitly configure fallback via settings.nsfw_fallback_writer_backend_id
        monkeypatch.setattr(settings, "nsfw_fallback_writer_backend_id", ids["flash_id"])

        researched: list[str] = []

        async def fake_research(
            db: Any,
            session_id: int,
            names: list[str],
            *,
            canon_store: Any = None,
            **kwargs: Any,
        ) -> list[web_research.CharacterResearchResult]:
            out: list[web_research.CharacterResearchResult] = []
            for name in names:
                researched.append(name)
                if name == "王冰冰":
                    res = web_research.CharacterResearchResult(
                        name="王冰冰",
                        canonical_title="王冰冰",
                        summary="王冰冰是毕业于吉林大学的新闻记者与主持人，笑容甜美具有亲和力。",
                        source="zh.wikipedia",
                        source_url="https://zh.wikipedia.org/wiki/%E7%8E%8B%E5%86%B0%E5%86%B0",
                        fetched_at="2026-12-26T00:00:00+00:00",
                        aliases=["冰冰"],
                        found=True,
                    )
                    if canon_store is not None and db is not None:
                        await canon_store.upsert_entity(
                            db,
                            session_id,
                            canonical_name="王冰冰",
                            aliases=["冰冰"],
                            static_card={
                                "identity": "新闻记者与主持人",
                                "external_background": res.summary,
                                "research_attempted": True,
                            },
                            turn_number=kwargs.get("turn_number"),
                        )
                    out.append(res)
            return out

        monkeypatch.setattr(web_research, "research_and_enrich_entities", fake_research)

        plot_prompts: list[str] = []

        async def runner(
            backend: dict[str, Any],
            messages: list[dict[str, str]],
            params: dict[str, Any],
        ) -> dict[str, Any]:
            if backend["model"] == "gpt-director":
                return {
                    "content": json.dumps(
                        {
                            "scene_mode": "plot",
                            "content_rating": "sfw",
                            "pacing_phase": "rising",
                            "unknown_entities": ["王冰冰"],
                            "beats": ["介绍新到场的采访记者"],
                        },
                        ensure_ascii=False,
                    ),
                    "usage": {"prompt_tokens": 15, "completion_tokens": 15, "total_tokens": 30},
                }
            plot_prompts.append("\n".join(m["content"] for m in messages))
            return {
                "content": "门口的王冰冰拿着话筒微笑致意，神色亲切。",
                "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
            }

        orch = TurnOrchestrator(canon_store, md_store, completion_runner=runner)
        async with factory() as db:
            session = await db.get(Session, ids["session_id"])
            char = await db.get(Character, ids["character_id"])
            assert session is not None and char is not None

            roles = await orch.resolve_session_roles(db, session)
            assert roles.nsfw_writer is not None and roles.nsfw_writer["id"] == ids["sol_id"]
            assert (
                roles.nsfw_fallback_writer is not None
                and roles.nsfw_fallback_writer["id"] == ids["flash_id"]
            )

            # User message does NOT trigger heuristic extraction, so Director's unknown_entities drives web research
            res = await orch.run_turn(db, session, char, "门外似乎有位电视台的熟面孔走了进来。")
            entity = await canon_store.resolve_entity(db, ids["session_id"], "王冰冰")
            assert entity is not None

        assert "王冰冰" in researched
        assert plot_prompts and "吉林大学" in plot_prompts[0]
        assert "王冰冰" in res.content
    finally:
        await engine.dispose()

@pytest.mark.asyncio
async def test_global_ephemeral_alias_switch_defaults_off(tmp_path: Path, monkeypatch):
    """When nsfw_ephemeral_alias_enabled is False (default), no aliasing occurs."""
    from app.config import settings
    from app.models.tables import Base, Backend, Character, Session
    from app.services.canon_store import CanonStore
    from app.services.db_migrations import migrate_database
    from app.services.md_store import MarkdownMemoryStore
    from app.services.turn_orchestrator import TurnOrchestrator
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    monkeypatch.setattr(settings, "nsfw_ephemeral_alias_enabled", False)
    monkeypatch.setattr(settings, "web_research_enabled", False)
    monkeypatch.setattr(settings, "v3_engine_enabled", True)

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'off.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await migrate_database(engine)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    seen_payloads: list[str] = []

    async def fake_runner(backend, messages, params):
        joined = "\n".join(str(m.get("content", "")) for m in messages)
        seen_payloads.append(joined)
        return {
            "content": "高圆圆轻声一笑，靠在李辰岳身旁。",
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }

    async with session_factory() as db:
        nsfw_b = Backend(
            name="NSFW",
            provider="openai",
            api_key="k",
            model="mai-code-2-flash",
            base_url="http://localhost",
            params="{}",
            role_tags='["nsfw_writer"]',
            prompt_profile='{"nsfw_capable": true, "require_opening": false, "ephemeral_alias_map": true}',
            is_default=True,
        )
        db.add(nsfw_b)
        char = Character(name="高圆圆", description="温婉气质")
        db.add(char)
        await db.flush()
        sess = Session(
            character_id=char.id,
            user_name="李辰岳",
            backend_id=nsfw_b.id,
            nsfw_writer_backend_id=nsfw_b.id,
            scene_mode="intimate",
            status="active",
        )
        db.add(sess)
        await db.commit()

        store = CanonStore()
        await store.upsert_entity(db, sess.id, canonical_name="高圆圆", tier="major")
        await db.commit()

        orch = TurnOrchestrator(
            canon_store=store,
            md_store=MarkdownMemoryStore(tmp_path / "md"),
            completion_runner=fake_runner,
        )
        result = await orch.run_turn(db, sess, char, "我牵起高圆圆的手。")
        assert "高圆圆" in result.content
        assert seen_payloads, "writer should have been called"
        assert "高圆圆" in seen_payloads[-1]
        assert ALIAS_LOCK_SYSTEM_CONSTRAINT not in seen_payloads[-1]

    await engine.dispose()
