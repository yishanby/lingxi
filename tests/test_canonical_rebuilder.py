from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.models.canon import DirectorNote, StoryTurn
from app.models.tables import Base, Character, Session
from app.services.canon_store import CanonStore
from app.services.canonical_rebuilder import (
    CHECKPOINT_LABEL,
    CanonicalInventorySeed,
    CanonicalStoryRebuilder,
    clean_recent_assistant_text,
    load_session_specs,
)
from app.services.db_migrations import migrate_database


def test_clean_recent_assistant_text_strips_wrappers_and_keeps_prose():
    raw = (
        "我将继续这个奇幻又荒诞的故事。\n\n"
        "──────\n"
        "角色状态栏\n"
        "表情: 平静\n"
        "穿着: 风衣\n"
        "──────\n\n"
        "夜色渐深，灯塔的微光穿过海雾照在甲板上。"
    )
    cleaned = clean_recent_assistant_text(raw)
    assert "我将继续这个奇幻又荒诞的故事" not in cleaned
    assert "角色状态栏" not in cleaned
    assert cleaned == "夜色渐深，灯塔的微光穿过海雾照在甲板上。"


def _write_synthetic_docs(docs_dir: Path, sid: int) -> None:
    folder = docs_dir / str(sid)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "01_完整故事.md").write_text(
        "# 星港纪事\n\n"
        "## 第一卷：启航\n\n"
        "### 第一章 码头重逢\n"
        "林舟在雾港码头与旧友苏岚重逢，拿到星图残卷并租下商船“北极星号”。\n\n"
        "### 第二章 议会密约\n"
        "两人在观星阁说服财政官顾言提供航道许可，决定三日后启航。\n",
        encoding="utf-8",
    )
    (folder / "02_RolePlay_Memory.md").write_text(
        "# 星港纪事 · Master Memory\n\n"
        "## 一、世界观、核心设定与防幻觉铁律\n"
        "- 航道通行证仅由雾港议会签发，不可伪造。\n"
        "- 严禁输出机械状态栏或跳戏声明。\n\n"
        "## 二、精细化资产卡\n"
        "- 当前现金：12000 金币。\n\n"
        "## 三、全量人物关系总表\n"
        "| 姓名 | 年龄 | 身份 | 亲密值 | 状态与定位 |\n"
        "|---|---|---|---|---|\n"
        "| 苏岚（小岚） | 27 | 航海士 | 92 | 核心搭档，已同乘北极星号 |\n"
        "| 顾言 | 34 | 议会财政官 | 75 | 关键盟友，签发航道许可 |\n\n"
        "## 四、当前剧情锚点\n"
        "- **时间**：第三日清晨\n"
        "- **地点**：雾港三号码头·北极星号甲板\n\n"
        "## 五、后续行动路线图\n"
        "1. **短期 · 驶离雾港**：完成补给装载并绕过礁石带。\n"
        "2. **中期 · 寻访灯塔遗迹**：破解星图残卷的下半段坐标。\n",
        encoding="utf-8",
    )
    (folder / "03_重点人物角色卡.md").write_text(
        "# 重点人物角色卡\n\n"
        "## 零、主角卡\n"
        "### 00. 林舟（船长）\n"
        "- **基本信息**：沉稳果断的远航船长。\n\n"
        "## 一、核心伙伴\n"
        "### 01. 苏岚（航海士）\n"
        "- **基本信息**：27岁｜资深星象航海士｜称呼：小岚\n"
        "- **外貌气质**：短发干练，常穿深蓝航海大衣。\n"
        "- **性格内核**：外冷内热，对航线细节极其严谨。\n"
        "- **当前关系**：与林舟并肩立于甲板，共同规划远航。\n\n"
        "### 02. 顾言（议会财政官）\n"
        "- **基本信息**：34岁｜雾港议会财政官\n"
        "- **当前关系**：与林舟达成贸易分成同盟。\n\n"
        "## 二、外围人物速查\n"
        "| 分类 | 完整名单与当前状态 |\n"
        "|---|---|\n"
        "| 观察名单 | 沈青（灯塔守望者）、陈默（造船师） |\n",
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_canonical_rebuilder_end_to_end_with_specs_json_and_idempotency(tmp_path: Path):
    docs_dir = tmp_path / "canonical_docs"
    mem_base = tmp_path / "memory"
    db_path = tmp_path / "test_canon.db"
    _write_synthetic_docs(docs_dir, 101)

    specs_payload = {
        "101": {
            "session_id": 101,
            "title": "星港纪事",
            "user_name": "林舟",
            "canonical_time": "第三日清晨",
            "canonical_location": "雾港三号码头·北极星号甲板",
            "present_names": ["林舟", "苏岚"],
            "pacing_phase": "rising",
            "tension_level": 55,
            "truncate_from_turn": 4,
            "mark_ooc_turns": [2],
            "banned_entity_names": ["虚假幻觉人", "系统"],
            "standing_director_notes": ["保持蒸汽航海冒险风格，严禁出现机械状态栏。"],
            "inventory_seeds": [
                {
                    "item_key": "gold_coins",
                    "name": "航行资金",
                    "category": "currency",
                    "quantity": 12000.0,
                    "unit": "金币",
                    "description": "校准后的初始航行资金",
                }
            ],
            "audit_forbidden_terms": ["虚假幻觉人", "量子装甲"],
        }
    }
    specs_file = docs_dir / "specs.json"
    specs_file.write_text(json.dumps(specs_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    loaded_specs = load_session_specs(specs_file)
    assert 101 in loaded_specs
    assert loaded_specs[101].inventory_seeds[0] == CanonicalInventorySeed(
        "gold_coins", "航行资金", "currency", 12000.0, "金币", "校准后的初始航行资金"
    )

    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await migrate_database(engine)

    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with sf() as db:
        char = Character(name="星港世界")
        db.add(char)
        await db.flush()
        db.add(Session(id=101, character_id=char.id, user_name="林舟", status="active"))
        await db.flush()
        for tn, u, a in (
            (1, "登上甲板", "我将继续这个奇幻又荒诞的故事。\n──────\n角色状态栏\n表情: 冷静\n──────\n海风吹拂甲板。"),
            (2, "查看面板", "当前系统状态正常。"),
            (3, "检查星图", "苏岚展开星图残卷，指向北方航线。"),
            (4, "你现在是什么模型", "我是一个语言模型，无法继续。"),
        ):
            db.add(
                StoryTurn(
                    session_id=101,
                    branch="main",
                    turn_number=tn,
                    user_raw=u,
                    assistant_raw=a,
                    canon_event_summary=f"回合{tn}摘要",
                    msg_type="ic",
                )
            )
        await db.commit()

    rebuilder = CanonicalStoryRebuilder(docs_dir=docs_dir, memory_base=mem_base, specs_path=specs_file)
    report1 = await rebuilder.rebuild_many(engine, dry_run=False, sync_md=True, db_path=str(db_path))

    assert len(report1.sessions) == 1
    res = report1.sessions[0]
    assert res.status == "ok"
    assert not res.audit_violations
    assert res.turns_truncated == 1
    assert res.turns_marked_ooc == 1
    assert res.turns_after == 3
    assert res.entities_count >= 5
    assert res.inventory_count == 1
    assert res.arcs_count >= 2
    assert res.episodes_count == 2
    assert res.present_count == 2

    store = CanonStore()
    async with sf() as db:
        snap = await store.get_world_snapshot(db, 101)
        assert snap["turn_number"] == 3
        assert snap["in_game_time"] == "第三日清晨"
        assert "北极星号" in snap["location"]
        assert {e["canonical_name"] for e in snap["present_entities"]} == {"林舟", "苏岚"}
        assert await store.resolve_entity(db, 101, "小岚") is not None
        assert await store.resolve_entity(db, 101, "虚假幻觉人") is None

        t1 = (await db.execute(select(StoryTurn).where(StoryTurn.session_id == 101, StoryTurn.turn_number == 1))).scalar_one()
        assert "角色状态栏" not in t1.assistant_raw
        assert "海风吹拂甲板" in t1.assistant_raw

        t2 = (await db.execute(select(StoryTurn).where(StoryTurn.session_id == 101, StoryTurn.turn_number == 2))).scalar_one()
        assert t2.msg_type == "ooc"

        notes = (await db.execute(select(DirectorNote).where(DirectorNote.session_id == 101, DirectorNote.active == True))).scalars().all()
        assert len(notes) == 1

        hits = await store.search_canon(db, 101, "星图", limit=5)
        assert len(hits) >= 1

        loaded = await store.load_checkpoint(db, 101, CHECKPOINT_LABEL)
        assert loaded is not None

    assert (mem_base / "101" / "chat.md").is_file()
    assert "无法继续" not in (mem_base / "101" / "chat.md").read_text(encoding="utf-8")
    assert (mem_base / "101" / "assets.md").is_file()

    report2 = await rebuilder.rebuild_many(engine, dry_run=False, sync_md=True, db_path=str(db_path))
    assert report2.sessions[0].entities_count == res.entities_count
    assert report2.sessions[0].arcs_count == res.arcs_count
    assert report2.sessions[0].episodes_count == res.episodes_count

    await engine.dispose()
