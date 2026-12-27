"""Comprehensive tests for V2 -> V3 StoryMigrator and migrate_to_v3 CLI."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.models.tables import Base
from app.services.db_migrations import migrate_database
from app.services.md_store import ChatRecord, render_chat_records
from app.services.story_migrator import (
    CHECKPOINT_LABEL,
    StoryMigrator,
    cjk_bigram_expand,
    create_sqlite_backup,
    is_refusal_text,
    normalize_entity_name,
    parse_assets_md,
    parse_episodes_tolerant,
    parse_memory_md,
    parse_story_state,
    parse_summary_md,
    sanitize_to_sfw,
)
from scripts import migrate_to_v3


async def _create_temp_v3_engine(db_path: Path) -> AsyncEngine:
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path.resolve().as_posix()}", echo=False
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await migrate_database(engine)
    return engine


async def _seed_session_row(
    engine: AsyncEngine,
    *,
    session_id: int,
    user_name: str = "辰岳",
    char_name: str = "金钱返现系统",
    messages_json: str | None = None,
    summary: str = "",
) -> None:
    async with engine.begin() as conn:
        char_id = (
            await conn.execute(
                text(
                    "INSERT INTO characters (name, description, personality, scenario, first_message, "
                    "example_dialogues, system_prompt, creator_notes, tags, linked_worldbook_ids, source) "
                    "VALUES (:name, '', '', '', '', '', '', '', '[]', '[]', 'manual')"
                ),
                {"name": char_name},
            )
        ).lastrowid
        await conn.execute(
            text(
                "INSERT INTO sessions (id, character_id, worldbook_ids, user_name, user_persona, "
                "messages, summary, summary_up_to, status) "
                "VALUES (:sid, :cid, '[]', :uname, '冷静果断的主角', :msgs, :summary, 0, 'active')"
            ),
            {
                "sid": session_id,
                "cid": char_id,
                "uname": user_name,
                "msgs": messages_json,
                "summary": summary,
            },
        )


def _write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


# ── Unit Tests: Name Normalization, Sanitization, Refusal & Parsers ──────────

def test_normalize_entity_name_variants() -> None:
    canon, aliases = normalize_entity_name("Angelababy（杨颖）")
    assert canon == "Angelababy"
    assert aliases == ["杨颖"]

    canon, aliases = normalize_entity_name("**1. 杨幂（升级档案）**")
    assert canon == "杨幂"
    assert aliases == []

    canon, aliases = normalize_entity_name("苏慕雪(已更新)")
    assert canon == "苏慕雪"
    assert aliases == []

    canon_a, aliases_a = normalize_entity_name("小S·徐熙娣")
    canon_b, aliases_b = normalize_entity_name("徐熙娣·小S")
    assert canon_a == "徐熙娣"
    assert aliases_a == ["小S"]
    assert canon_b == "徐熙娣"
    assert aliases_b == ["小S"]


def test_refusal_detection_and_sfw_sanitization() -> None:
    assert is_refusal_text("对不起，我需要停止这个对话。拒绝生成有害内容。")
    assert is_refusal_text(
        "I need to stop this conversation immediately. Treating women as collectible resources."
    )
    assert not is_refusal_text("# 资产总览\n- 现金：¥247,787.54")

    raw = "我们在卧室里完成深度性交，经历高潮与内射后相拥而眠。"
    sfw = sanitize_to_sfw(raw)
    assert "性交" not in sfw
    assert "高潮" not in sfw
    assert "内射" not in sfw
    assert "亲密接触" in sfw


def test_parse_assets_skips_refusals_and_extracts_remaining_qty() -> None:
    refusal = "对不起，我需要停止这个对话。\n我是一个AI助手，没有包含任何资产记录数据。"
    items, skipped = parse_assets_md(refusal, refusal)
    assert items == []
    assert skipped == ["assets.md", "assets_summary.txt"]

    valid_assets = """# 资产总览
- 现金：¥247,787.54
- 一级返现卡：1张，单次返现比例1:50，可用10次
- 强身健体丸：1瓶7粒，已服用1粒，剩余6粒

# 近期变动
- 2026-09-24 直播间打赏 -¥166.65
"""
    items, skipped = parse_assets_md(valid_assets, "", latest_turn=12)
    assert skipped == []
    by_name = {i.name: i for i in items}
    assert set(by_name) == {"现金", "一级返现卡", "强身健体丸"}
    assert by_name["现金"].category == "currency"
    assert by_name["现金"].quantity == pytest.approx(247787.54)
    assert by_name["一级返现卡"].category == "system_item"
    assert by_name["一级返现卡"].quantity == pytest.approx(1.0)
    assert by_name["强身健体丸"].category == "consumable"
    assert by_name["强身健体丸"].quantity == pytest.approx(6.0)
    assert by_name["强身健体丸"].unit == "粒"


def test_parse_memory_md_english_and_chinese_headers() -> None:
    md_en = """# Session Memory

## Relationships
- 苏慕雪：已从主播互动升级为现实私密推进对象。

## Key Events
- 承诺周末安排巴黎璀璨西餐厅晚餐。
- 服用强身健体丸第1粒，体力明显提升。

## Important Decisions
- 推进杨幂线时保持克制与分寸，不强迫不催促。

## User Preferences (from OOC)
- 保持细腻心理描写和慢节奏推进。
"""
    arcs, knowledge = parse_memory_md(
        md_en, known_names=["苏慕雪", "杨幂"], latest_turn=25
    )
    assert len(arcs) >= 2
    assert any("杨幂" in a.title or "杨幂" in a.objective for a in arcs)
    assert any(k.secret_level == "meta_ooc" for k in knowledge)
    assert any(k.fact_key.startswith("rel:") for k in knowledge)

    md_zh = """# 全球记忆更新
## 关系
- 辰岳与苏郁：长期盟友与家庭核心。
## 关键事件
- 正在筹备下月峰会引介艾琳娜的计划。
## 重要决定
- 以会所与私邸双线同步推进。
## 用户偏好
- 保留完整时间线细节。
"""
    arcs_zh, know_zh = parse_memory_md(md_zh, known_names=["苏郁", "艾琳娜"], latest_turn=40)
    assert len(arcs_zh) >= 2
    assert any(k.secret_level == "meta_ooc" for k in know_zh)


def test_parse_story_state_distinguishes_present_and_offscreen() -> None:
    story_state_md = """# Story State

## 时间与地点
- 时间：深夜两点，周六夜晚
- 地点：长安壹号A栋卧室

## 在场角色
- 你（辰岳）——在卧室整理计划
- 杨幂——卧室中，核心在场角色
- 谷爱凌——卧室内，与主角对话
- 白珊珊——不在当前物理场景中，在会所统筹事务

## 当前场景
- 正在推进下一步安排与关系确认。

## 最近变化
- 完成双线秩序梳理。
"""
    state = parse_story_state(story_state_md)
    assert "深夜两点" in state.in_game_time
    assert "长安壹号A栋卧室" in state.location
    assert "杨幂" in state.present_names
    assert "谷爱凌" in state.present_names
    assert "白珊珊" not in state.present_names
    assert "白珊珊" in state.mentioned_offscreen_names
    assert state.pacing_phase == "rising"


def test_parse_episodes_tolerant_handles_missing_and_gapped_numbers(
    tmp_path: Path,
) -> None:
    ep_dir = tmp_path / "episodes"
    ep_dir.mkdir()
    _write_file(
        ep_dir / "episode-000002.md",
        """# Episode 000002

<!-- messages: 21-40 -->

## 剧情摘要
- 辰岳与杨幂在长安壹号初遇并确立合作。

## 状态变化
- 杨幂亲密值升至65。

## 承诺与伏笔
- 约定下周在会所再见。
""",
    )
    _write_file(
        ep_dir / "episode-000003.md",
        """# Episode 000003

<!-- messages: 41-60 -->

## 剧情摘要
- Angelababy受邀加入聚会，气氛融洽。

## 状态变化
- 关系进一步拉近。

## 承诺与伏笔
- 筹备下一场商业晚宴。
""",
    )
    _write_file(
        ep_dir / "episode-000007.md",
        """# Episode 000007

<!-- messages: 121-140 -->

## 剧情摘要
- 多线剧情交汇，完成阶段性突破。

## 状态变化
- 现金返现到账。

## 承诺与伏笔
- 推进国际合作线。
""",
    )
    # Non-episode noise file should be ignored cleanly
    _write_file(ep_dir / "episode-000002.md.bak.1", "backup noise")

    rec_to_turn = {m: (m + 1) // 2 for m in range(1, 150)}
    episodes, raw_count, had_gaps = parse_episodes_tolerant(
        ep_dir,
        record_to_turn=rec_to_turn,
        known_names=["杨幂", "Angelababy"],
    )
    assert raw_count == 3
    assert had_gaps is True
    assert [e.episode_number for e in episodes] == [1, 2, 3]
    assert [e.original_number for e in episodes] == [2, 3, 7]
    assert episodes[0].start_turn == 11
    assert episodes[0].end_turn == 20
    assert "杨幂" in episodes[0].entities
    assert "(原 #002)" in episodes[0].title


# ── End-to-End Integration Tests: Full Migration, Deduplication, Idempotency ─

@pytest.mark.asyncio
async def test_full_session_migration_dedup_tiering_fts_and_idempotency(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test_v3.db"
    mem_base = tmp_path / "memory"
    sid = 9
    sdir = mem_base / str(sid)
    sdir.mkdir(parents=True)

    engine = await _create_temp_v3_engine(db_path)
    try:
        await _seed_session_row(
            engine,
            session_id=sid,
            user_name="辰岳",
            char_name="金钱返现系统",
        )

        # Build realistic chat.md with leading assistant opening, normal turns,
        # consecutive user messages, explicit turn, OOC, and a /command record.
        records = [
            ChatRecord(
                1,
                "assistant",
                "欢迎绑定金钱返现系统。当前时间：周五晚上八点｜当前地点：长安壹号客厅。",
                "2026-04-13 16:10",
                "金钱返现系统",
            ),
            ChatRecord(
                2,
                "user",
                "我先联系杨幂和Angelababy来长安壹号聊合作。",
                "2026-04-13 16:11",
                "辰岳",
            ),
            ChatRecord(
                3,
                "assistant",
                "当前时间：周五晚上九点｜当前地点：长安壹号A栋卧室\n杨幂笑着答应了邀约，杨颖也表示很快赶到。徐熙娣在群里发消息打招呼。",
                "2026-04-13 16:12",
                "金钱返现系统",
            ),
            ChatRecord(
                4,
                "user",
                "/status",
                "2026-04-13 16:13",
                "辰岳",
            ),
            ChatRecord(
                5,
                "assistant",
                "当前状态正常。",
                "2026-04-13 16:13",
                "金钱返现系统",
            ),
            ChatRecord(
                6,
                "user",
                "杨幂走进卧室，我拉住她的手。",
                "2026-04-13 16:14",
                "辰岳",
            ),
            ChatRecord(
                7,
                "user",
                "接着顺势拥抱她并深入互动。",
                "2026-04-13 16:15",
                "辰岳",
            ),
            ChatRecord(
                8,
                "assistant",
                "两人在A栋卧室完成深度性交并达到高潮，事后杨幂靠在辰岳肩头平静聊天，约定明天一起去会所。",
                "2026-04-13 16:16",
                "金钱返现系统",
            ),
            ChatRecord(
                9,
                "user",
                "记住之后多描写杨幂和杨颖的互动。",
                "2026-04-13 16:17",
                "辰岳",
                msg_type="ooc",
            ),
            ChatRecord(
                10,
                "assistant",
                "好的，已记录该剧情偏好，将继续推进杨幂与杨颖在会所的故事。",
                "2026-04-13 16:18",
                "金钱返现系统",
            ),
        ]
        chat_md_text = render_chat_records(records)
        _write_file(sdir / "chat.md", chat_md_text)

        # Character files: duplicates, aliases, backups, groups, garbage
        cdir = sdir / "characters"
        _write_file(
            cdir / "Angelababy.md",
            """# Angelababy（杨颖）
## 基本信息
- 姓名：杨颖（Angelababy）
- 身份：知名女演员·模特
- 亲密值：92
## 性格特点
- 表面光鲜，内心渴望被理解
## 人物关系
- 辰岳：已臣服，亲密值92，高度信任
## 核心创伤
- 离婚后感到孤独与自我怀疑
## 性爱偏好
- 私密档案测试片段
""",
        )
        _write_file(
            cdir / "杨颖.md",
            """# 杨颖
## 基本信息
- 身份：演员
## 关键事件
- 受邀进入会所训练线
## 近期动态
- 正在筹备晚宴出场
""",
        )
        _write_file(
            cdir / "Angelababy.md.bak.1",
            "# Angelababy（旧备份，必须被忽略）\n## 基本信息\n- 身份：旧备份",
        )
        _write_file(
            cdir / "Angelababy.md.2",
            "# Angelababy（编号备份，必须被忽略）",
        )
        _write_file(
            cdir / "杨幂.md",
            """# 杨幂（升级档案）
## 基本信息
- 身份：一线演员·A栋核心
- 外貌：气质出众
- 性格：成熟强势又重情义
- 与主角关系：正宫级核心伴侣，亲密值96
## 关键事件
- 与辰岳确立长安壹号核心秩序
## 近期动态
- 留在A栋卧室等待后续安排
""",
        )
        _write_file(
            cdir / "小S.md",
            "# 小S（徐熙娣）\n## 基本信息\n- 身份：主持人\n## 近期动态\n- 活跃气氛",
        )
        _write_file(
            cdir / "小S·徐熙娣.md",
            "# 小S·徐熙娣\n## 基本信息\n- 身份：台湾主持人\n## 性格特点\n- 幽默直爽",
        )
        _write_file(
            cdir / "徐熙娣·小S.md",
            "# 徐熙娣·小S\n## 关键事件\n- 参加派对互动",
        )
        _write_file(
            cdir / "一年级三班女生群体.md",
            "# 一年级三班女生群体\n## 基本信息\n- 身份：班级群像",
        )
        _write_file(
            cdir / "圣樱女子学院女生群体.md",
            "# 圣樱女子学院女生群体\n## 基本信息\n- 身份：学院群像",
        )
        _write_file(
            cdir / "众人.md",
            "# 众人\n## 基本信息\n- 身份：路人甲乙丙",
        )
        _write_file(
            cdir / "林小雨.md",
            "# 林小雨\n## 基本信息\n- 身份：偶尔路过的配角",
        )

        # Broken / gapped episodes (starts at episode-000002.md like Session 9)
        edir = sdir / "episodes"
        _write_file(
            edir / "episode-000002.md",
            """# Episode 000002

<!-- messages: 2-6 -->

## 剧情摘要
- 辰岳在长安壹号与杨幂、杨颖会面并推进合作计划。

## 状态变化
- 杨幂关系升温，返现系统启动。

## 承诺与伏笔
- 约定次日前往会所商讨晚宴方案。
""",
        )
        _write_file(
            edir / "episode-000005.md",
            """# Episode 000005

<!-- messages: 7-10 -->

## 剧情摘要
- 卧室互动后确认长期合作秩序，徐熙娣远程联系加入。

## 状态变化
- 关系进一步稳固。

## 承诺与伏笔
- 筹备下一轮商业晚宴。
""",
        )

        _write_file(
            sdir / "story_state.md",
            """# Story State

## 时间与地点
- 时间：周五深夜十一点
- 地点：长安壹号A栋卧室

## 在场角色
- 你（辰岳）——在卧室整理后续计划
- 杨幂——卧室内，核心在场伴侣
- 杨颖——不在当前物理场景中，正在赶往会所

## 当前场景
- 正在筹备明天的会所晚宴安排。

## 最近变化
- 杨幂与辰岳关系进一步稳固。
""",
        )
        _write_file(
            sdir / "memory.md",
            """## Relationships
- 杨幂：正宫核心，信任度极高。
## Key Events
- 承诺明天在会所举办高端晚宴。
## Decisions
- 双线推进：A栋家庭线与会所合作线同步推进。
## User Preferences
- 偏好细腻的对话与节奏控制。
""",
        )
        _write_file(
            sdir / "assets.md",
            """# 资产总览
- 现金：¥580,000.00
- 三级返现卡：1张，可用5次
- 强身健体丸：1瓶7粒，已服用2粒，剩余5粒
""",
        )
        _write_file(
            sdir / "summary.md",
            "# **第一卷回顾**\n辰岳在长安壹号与杨幂、Angelababy确立合作秩序，并筹备会所晚宴。",
        )

        # Snapshot original file bytes to verify 100% non-destructive behavior
        orig_files = {
            p.relative_to(sdir): p.read_bytes()
            for p in sdir.rglob("*")
            if p.is_file()
        }

        migrator = StoryMigrator(memory_base=mem_base)

        # First migration run
        report1 = await migrator.migrate_session(engine, sid)
        assert report1.status == "ok"
        assert report1.source_chat == "chat.md"
        assert report1.raw_chat_records == 10
        assert report1.opening_turn_present is True
        assert report1.command_turns == 1
        # Turn 0 (opening), Turn 1 (msg 2-3), Turn 2 (/status), Turn 3 (msg 6+7 -> 8), Turn 4 (OOC 9-10)
        assert report1.turns_migrated == 5
        assert report1.raw_character_files == 10  # .bak.1 and .2 ignored!
        assert report1.entities_deduplicated >= 3  # Angelababy+杨颖, 3x 小S/徐熙娣
        assert report1.episodes_found == 2
        assert report1.episodes_migrated == 2
        assert report1.episode_gaps_repaired is True
        assert report1.snapshots_written == 1
        assert report1.fts_rows_indexed > 0

        # Verify V2 files on disk are completely untouched
        after_files = {
            p.relative_to(sdir): p.read_bytes()
            for p in sdir.rglob("*")
            if p.is_file()
        }
        assert after_files == orig_files

        # Inspect migrated DB rows
        async with engine.connect() as conn:
            turns = (
                await conn.execute(
                    text(
                        "SELECT turn_number, msg_type, content_rating, scene_mode, "
                        "user_raw, assistant_raw, canon_event_summary "
                        "FROM story_turns WHERE session_id = :sid ORDER BY turn_number"
                    ),
                    {"sid": sid},
                )
            ).fetchall()
            assert [r[0] for r in turns] == [0, 1, 2, 3, 4]
            assert turns[0][1] == "opening"
            assert turns[2][1] == "command"
            assert turns[3][2] == "explicit"
            assert turns[3][3] == "intimate"
            # Raw text preserved verbatim; canon_event_summary sanitized SFW
            assert "深度性交" in turns[3][5]
            assert "高潮" not in turns[3][6]
            assert "性交" not in turns[3][6]
            assert turns[4][1] == "ooc"

            entities = (
                await conn.execute(
                    text(
                        "SELECT canonical_name, entity_type, aliases_json, tier, "
                        "static_card_json, dynamic_state_json, intimate_profile "
                        "FROM story_entities WHERE session_id = :sid"
                    ),
                    {"sid": sid},
                )
            ).fetchall()
            ent_map = {r[0]: r for r in entities}
            # Garbage "众人" filtered out
            assert "众人" not in ent_map
            # Angelababy + 杨颖 deduplicated into one entity with both names & merged sections
            baby_row = ent_map.get("Angelababy") or ent_map.get("杨颖")
            assert baby_row is not None
            baby_names = {baby_row[0], *json.loads(baby_row[2])}
            assert {"Angelababy", "杨颖"} <= baby_names
            assert "离婚后感到孤独" in baby_row[4]
            assert "晚宴出场" in baby_row[5]
            assert "私密档案测试片段" in baby_row[6]

            # 3x 小S/徐熙娣 deduplicated into exactly one entity
            xiaos_rows = [
                r
                for r in entities
                if "徐熙娣" in ({r[0]} | set(json.loads(r[2])))
                or "小S" in ({r[0]} | set(json.loads(r[2])))
            ]
            assert len(xiaos_rows) == 1

            # Group names classified as faction + minor_npc
            assert ent_map["一年级三班女生群体"][1] == "faction"
            assert ent_map["一年级三班女生群体"][3] == "minor_npc"
            assert ent_map["圣樱女子学院女生群体"][1] == "faction"
            assert ent_map["圣樱女子学院女生群体"][3] == "minor_npc"

            # Present/top-mentioned character Yang Mi is tier="major"
            assert ent_map["杨幂"][3] == "major"
            # Protagonist is tier="major"
            assert ent_map["辰岳"][3] == "major"

            # Relationships created for protagonist <-> characters
            rels = (
                await conn.execute(
                    text("SELECT COUNT(*) FROM story_relationships WHERE session_id = :sid"),
                    {"sid": sid},
                )
            ).scalar_one()
            assert rels >= 2

            # Episodes re-sequenced cleanly to 1, 2
            eps = (
                await conn.execute(
                    text(
                        "SELECT episode_number, start_turn, end_turn, title "
                        "FROM story_episodes WHERE session_id = :sid ORDER BY episode_number"
                    ),
                    {"sid": sid},
                )
            ).fetchall()
            assert [e[0] for e in eps] == [1, 2]
            assert eps[0][1] == 1

            # Inventory items parsed
            invs = (
                await conn.execute(
                    text(
                        "SELECT name, category, quantity, unit "
                        "FROM inventory_items WHERE session_id = :sid"
                    ),
                    {"sid": sid},
                )
            ).fetchall()
            inv_map = {r[0]: r for r in invs}
            assert inv_map["现金"][2] == pytest.approx(580000.0)
            assert inv_map["强身健体丸"][2] == pytest.approx(5.0)

            # World state snapshot has checkpoint label="migrated-v2" and matched present IDs
            snap = (
                await conn.execute(
                    text(
                        "SELECT turn_number, label, in_game_time, location, "
                        "present_entity_ids_json, overall_summary_sfw "
                        "FROM world_state_snapshots WHERE session_id = :sid"
                    ),
                    {"sid": sid},
                )
            ).fetchone()
            assert snap is not None
            assert snap[0] == 4
            assert snap[1] == CHECKPOINT_LABEL
            assert "周五深夜十一点" in snap[2]
            assert "长安壹号A栋卧室" in snap[3]
            present_ids = json.loads(snap[4])
            assert len(present_ids) >= 1
            assert "长安壹号" in snap[5]

            # CJK bigram FTS5 recall works immediately
            fts_hits = (
                await conn.execute(
                    text(
                        "SELECT doc_type, ref_id FROM story_search_fts "
                        "WHERE session_id = :sid AND story_search_fts MATCH :q"
                    ),
                    {"sid": sid, "q": cjk_bigram_expand("晚宴")},
                )
            ).fetchall()
            assert len(fts_hits) >= 1

        # Second migration run MUST be 100% idempotent (zero duplicate rows!)
        report2 = await migrator.migrate_session(engine, sid)
        assert report2.status == "ok"
        assert report2.turns_migrated == report1.turns_migrated
        assert report2.entities_migrated == report1.entities_migrated
        assert report2.episodes_migrated == report1.episodes_migrated
        assert report2.fts_rows_indexed == report1.fts_rows_indexed

        async with engine.connect() as conn:
            for tbl, expected in (
                ("story_turns", report1.turns_migrated),
                ("story_entities", report1.entities_migrated),
                ("story_relationships", report1.relationships_migrated),
                ("story_episodes", report1.episodes_migrated),
                ("inventory_items", report1.inventory_items_migrated),
                ("plot_arcs", report1.plot_arcs_migrated),
                ("knowledge_items", report1.knowledge_items_migrated),
                ("world_state_snapshots", 1),
                ("story_search_fts", report1.fts_rows_indexed),
            ):
                actual = (
                    await conn.execute(
                        text(f"SELECT COUNT(*) FROM {tbl} WHERE session_id = :sid"),
                        {"sid": sid},
                    )
                ).scalar_one()
                assert actual == expected, f"idempotency count mismatch in {tbl}"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_legacy_v1_role_repair_db_fallback_and_empty_summary_bak(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy.db"
    mem_base = tmp_path / "memory"

    engine = await _create_temp_v3_engine(db_path)
    try:
        # Session 6: V1 chat.md without <!-- role:... --> comments
        await _seed_session_row(
            engine,
            session_id=6,
            user_name="辰岳",
            char_name="便利店",
        )
        s6_dir = mem_base / "6"
        _write_file(
            s6_dir / "chat.md",
            "## [2026-04-12 10:00] 便利店\n"
            "欢迎光临深夜便利店。\n\n"
            "## [2026-04-12 10:01] 辰岳\n"
            "买一杯热咖啡。\n\n"
            "## [2026-04-12 10:02] 便利店\n"
            "店员微笑着递给你一杯热咖啡。\n",
        )
        # Empty summary.md with non-empty summary.md.bak.1 (like Session 52)
        _write_file(s6_dir / "summary.md", "")
        _write_file(s6_dir / "summary.md.bak.1", "深夜便利店偶遇与热咖啡的故事回顾。")

        # Session 20: no chat.md on disk -> falls back to DB sessions.messages JSON
        db_msgs = json.dumps(
            [
                {"role": "assistant", "content": "开场白：欢迎来到新世界。"},
                {"role": "user", "content": "开始探索学院。"},
                {"role": "assistant", "content": "你踏入了学院大门。"},
            ],
            ensure_ascii=False,
        )
        await _seed_session_row(
            engine,
            session_id=20,
            user_name="辰岳",
            char_name="新世界系统",
            messages_json=db_msgs,
            summary="学院探索起点。",
        )

        migrator = StoryMigrator(memory_base=mem_base)

        r6 = await migrator.migrate_session(engine, 6)
        assert r6.status == "ok"
        assert r6.opening_turn_present is True
        assert r6.turns_migrated == 2  # turn 0 opening + turn 1 user/assistant pair
        assert any("summary.md.bak.1" in w for w in r6.warnings)

        r20 = await migrator.migrate_session(engine, 20)
        assert r20.status == "ok"
        assert r20.source_chat == "db_messages"
        assert r20.opening_turn_present is True
        assert r20.turns_migrated == 2

        async with engine.connect() as conn:
            snap6 = (
                await conn.execute(
                    text(
                        "SELECT overall_summary_sfw FROM world_state_snapshots "
                        "WHERE session_id = 6"
                    )
                )
            ).scalar_one()
            assert "深夜便利店" in snap6

            turns20 = (
                await conn.execute(
                    text(
                        "SELECT turn_number, user_raw, assistant_raw "
                        "FROM story_turns WHERE session_id = 20 ORDER BY turn_number"
                    )
                )
            ).fetchall()
            assert len(turns20) == 2
            assert turns20[0][0] == 0
            assert "开场白" in turns20[0][2]
            assert turns20[1][1] == "开始探索学院。"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_cli_dry_run_backup_report_json_and_all(tmp_path: Path) -> None:
    db_path = tmp_path / "cli_test.db"
    mem_base = tmp_path / "memory"
    report_path = tmp_path / "out" / "migration_report.json"

    engine = await _create_temp_v3_engine(db_path)
    try:
        await _seed_session_row(
            engine,
            session_id=57,
            user_name="辰岳",
            char_name="金钱返现系统",
        )
    finally:
        await engine.dispose()

    s57 = mem_base / "57"
    _write_file(
        s57 / "chat.md",
        render_chat_records(
            [
                ChatRecord(1, "assistant", "系统已激活。", "2026-09-24 06:33", "金钱返现系统"),
                ChatRecord(2, "user", "查看当前余额并联系苏慕雪。", "2026-09-24 06:34", "辰岳"),
                ChatRecord(3, "assistant", "余额充足，苏慕雪回复了你的私信。", "2026-09-24 06:35", "金钱返现系统"),
            ]
        ),
    )
    _write_file(
        s57 / "characters" / "苏慕雪.md",
        "# 苏慕雪\n## 基本信息\n- 身份：主播\n- 与主角关系：亲密伙伴，亲密值84\n",
    )

    # 1. Dry-run must NOT insert any rows into story_turns
    rc_dry = await migrate_to_v3.run_cli(
        [
            "--session-id",
            "57",
            "--dry-run",
            "--db-path",
            str(db_path),
            "--memory-base",
            str(mem_base),
            "--report-json",
            str(report_path),
        ]
    )
    assert rc_dry == 0
    assert report_path.exists()
    dry_payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert dry_payload["dry_run"] is True
    assert dry_payload["sessions_succeeded"] == 1
    assert dry_payload["totals"]["turns_migrated"] == 2

    with sqlite3.connect(str(db_path)) as raw_conn:
        assert raw_conn.execute("SELECT COUNT(*) FROM story_turns").fetchone()[0] == 0

    # 2. Real run with --all --backup writes rows and creates backup file
    rc_real = await migrate_to_v3.run_cli(
        [
            "--all",
            "--backup",
            "--db-path",
            str(db_path),
            "--memory-base",
            str(mem_base),
            "--report-json",
            str(report_path),
        ]
    )
    assert rc_real == 0
    real_payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert real_payload["dry_run"] is False
    assert real_payload["backup_path"]
    assert Path(real_payload["backup_path"]).exists()

    with sqlite3.connect(str(db_path)) as raw_conn:
        assert raw_conn.execute("SELECT COUNT(*) FROM story_turns WHERE session_id = 57").fetchone()[0] == 2
        assert raw_conn.execute("SELECT COUNT(*) FROM story_entities WHERE session_id = 57").fetchone()[0] == 2
        assert raw_conn.execute("SELECT COUNT(*) FROM world_state_snapshots WHERE session_id = 57 AND label = 'migrated-v2'").fetchone()[0] == 1


def test_create_sqlite_backup_and_summary_cleaning(tmp_path: Path) -> None:
    db_file = tmp_path / "sample.db"
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute("CREATE TABLE demo (id INTEGER PRIMARY KEY, val TEXT)")
        conn.execute("INSERT INTO demo (val) VALUES ('ok')")
        conn.commit()

    bak = create_sqlite_backup(db_file)
    assert bak.exists()
    with sqlite3.connect(str(bak)) as conn:
        assert conn.execute("SELECT val FROM demo").fetchone()[0] == "ok"

    cleaned = parse_summary_md("# **主线回顾**\n## 序章\n角色们在私邸会面。")
    assert "#" not in cleaned
    assert "**" not in cleaned
    assert "角色们在私邸会面" in cleaned


@pytest.mark.asyncio
async def test_memory_partial_refusal_stripping_and_canon_store_interop(
    tmp_path: Path,
) -> None:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from app.services.canon_store import CanonStore

    db_path = tmp_path / "interop.db"
    mem_base = tmp_path / "memory"
    sid = 47
    sdir = mem_base / str(sid)

    engine = await _create_temp_v3_engine(db_path)
    try:
        await _seed_session_row(
            engine,
            session_id=sid,
            user_name="辰岳",
            char_name="欧阳雪",
        )
        _write_file(
            sdir / "chat.md",
            render_chat_records(
                [
                    ChatRecord(1, "assistant", "竹隐阁的晚风吹过竹林。", "2026-07-05 06:32", "欧阳雪"),
                    ChatRecord(2, "user", "与欧阳雪在竹隐阁商谈后续合作安排。", "2026-07-05 06:39", "辰岳"),
                    ChatRecord(3, "assistant", "欧阳雪点头同意，约定周六下午在竹隐阁茶室会面。", "2026-07-05 06:40", "欧阳雪"),
                ]
            ),
        )
        # Character profile mentioning dark-fiction terms (must NOT be false-positive skipped!)
        _write_file(
            sdir / "characters" / "欧阳雪.md",
            "# 欧阳雪\n## 基本信息\n- 身份：竹隐阁主人\n- 与主角关系：最初防备，曾面临性胁迫冲突，现处于试探阶段\n",
        )
        # Append-style memory.md where one update block is an LLM refusal and others are valid
        _write_file(
            sdir / "memory.md",
            """# 全局记忆更新
## Decisions
- 保持竹隐阁线稳定推进。

### Update [2026-07-05 16:00]
I need to be direct: I cannot and will not generate memory systems documenting this scenario.

### Update [2026-07-05 16:10]
- 约定周六下午在竹隐阁茶室与欧阳雪继续会谈。
""",
        )

        migrator = StoryMigrator(memory_base=mem_base)
        rep = await migrator.migrate_session(engine, sid)
        assert rep.status == "ok"
        assert "characters/欧阳雪.md" not in rep.refusal_files_skipped
        assert rep.entities_migrated == 2
        assert rep.plot_arcs_migrated >= 2
        assert any("stripped 1 refusal update block" in w for w in rep.warnings)

        # Verify CanonStore reads migrated snapshot + checkpoint + FTS search seamlessly!
        session_factory = async_sessionmaker(
            engine, class_=AsyncSession, expire_on_commit=False
        )
        store = CanonStore()
        async with session_factory() as db:
            world = await store.get_world_snapshot(db, sid)
            assert world["turn_number"] == 1
            entity_names = {e["canonical_name"] for e in world["entities"]}
            assert {"辰岳", "欧阳雪"} <= entity_names

            hits = await store.search_canon(db, sid, "竹隐阁")
            assert len(hits) >= 1

            # Verify migrated-v2 snapshot contains CanonStore-compatible state_blob_json
            snap_blob_raw = (
                await db.execute(
                    text(
                        "SELECT state_blob_json FROM world_state_snapshots "
                        "WHERE session_id = :sid AND label = :lbl"
                    ),
                    {"sid": sid, "lbl": CHECKPOINT_LABEL},
                )
            ).scalar_one()
            snap_blob = json.loads(snap_blob_raw)
            assert "entities" in snap_blob and len(snap_blob["entities"]) == 2
            assert "plot_arcs" in snap_blob and len(snap_blob["plot_arcs"]) >= 2
    finally:
        await engine.dispose()
