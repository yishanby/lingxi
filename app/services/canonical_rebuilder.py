"""Deterministic canonical storyline rebuilder for V3 Canon DB + clean Markdown views.

Imports curated 3-document story suites (`01_完整故事.md`, `02_RolePlay_Memory.md`,
`03_重点人物角色卡.md`) into the V3 Canon SQLite tables, purges legacy model-switch
hallucinations and refused/OOC tail turns, strips mechanical status-bar shells from
recent IC turns, rebuilds FTS5 search indexes, creates a `canonical-rebuild-v3`
checkpoint, and optionally synchronizes clean Markdown views in `data/memory/<id>/`.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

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
from app.models.tables import Session
from app.services.canon_store import (
    CanonStore,
    expand_cjk_bigrams,
    normalize_entity_name,
)
from app.services.db_migrations import migrate_database
from app.services.md_store import ChatRecord, MarkdownMemoryStore, MemoryState, render_chat_records
from app.services.story_migrator import create_sqlite_backup

logger = logging.getLogger(__name__)

DEFAULT_BRANCH = "main"
CHECKPOINT_LABEL = "canonical-rebuild-v3"


@dataclass(frozen=True)
class CanonicalInventorySeed:
    item_key: str
    name: str
    category: str
    quantity: float
    unit: str
    description: str


@dataclass(frozen=True)
class SessionCanonicalSpec:
    session_id: int
    title: str
    user_name: str
    canonical_time: str
    canonical_location: str
    present_names: tuple[str, ...]
    pacing_phase: str = "rising"
    tension_level: int = 55
    truncate_from_turn: int | None = None
    mark_ooc_turns: tuple[int, ...] = ()
    banned_entity_names: tuple[str, ...] = ()
    standing_director_notes: tuple[str, ...] = ()
    inventory_seeds: tuple[CanonicalInventorySeed, ...] = ()
    audit_forbidden_terms: tuple[str, ...] = ()


def load_session_specs(specs_path: Path | str | None) -> dict[int, SessionCanonicalSpec]:
    """Load per-session rebuild specifications from a local JSON file (kept outside Git)."""
    if specs_path is None:
        return {}
    path = Path(specs_path)
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    specs: dict[int, SessionCanonicalSpec] = {}
    for key, item in raw.items():
        if not isinstance(item, dict):
            continue
        sid = int(item.get("session_id", key))
        inv_seeds = tuple(
            CanonicalInventorySeed(
                item_key=str(inv.get("item_key", "")),
                name=str(inv.get("name", "")),
                category=str(inv.get("category", "item")),
                quantity=float(inv.get("quantity", 1.0)),
                unit=str(inv.get("unit", "")),
                description=str(inv.get("description", "")),
            )
            for inv in (item.get("inventory_seeds") or [])
            if isinstance(inv, dict) and inv.get("item_key") and inv.get("name")
        )
        specs[sid] = SessionCanonicalSpec(
            session_id=sid,
            title=str(item.get("title") or f"Session {sid}"),
            user_name=str(item.get("user_name") or "用户"),
            canonical_time=str(item.get("canonical_time") or ""),
            canonical_location=str(item.get("canonical_location") or ""),
            present_names=tuple(str(x) for x in (item.get("present_names") or []) if str(x).strip()),
            pacing_phase=str(item.get("pacing_phase") or "rising"),
            tension_level=int(item.get("tension_level", 50)),
            truncate_from_turn=(
                int(item["truncate_from_turn"])
                if item.get("truncate_from_turn") is not None
                else None
            ),
            mark_ooc_turns=tuple(int(x) for x in (item.get("mark_ooc_turns") or [])),
            banned_entity_names=tuple(str(x) for x in (item.get("banned_entity_names") or [])),
            standing_director_notes=tuple(str(x) for x in (item.get("standing_director_notes") or [])),
            inventory_seeds=inv_seeds,
            audit_forbidden_terms=tuple(str(x) for x in (item.get("audit_forbidden_terms") or [])),
        )
    return specs


def _auto_spec_from_docs(session_id: int, memory_md: str, default_user: str = "用户") -> SessionCanonicalSpec:
    """Fallback generic spec derived purely from the anchor section of 02_RolePlay_Memory.md."""
    in_time = ""
    loc = ""
    for h2_title, h2_body in _split_h2_sections(memory_md):
        if any(k in h2_title for k in ("停驻点", "锚点", "Story Anchor")):
            m_t = re.search(r"(?:当前)?时间[：:]\s*([^\n]+)", h2_body)
            m_l = re.search(r"(?:当前)?地点[：:]\s*([^\n]+)", h2_body)
            if m_t:
                in_time = _strip_md(m_t.group(1))[:200]
            if m_l:
                loc = _strip_md(m_l.group(1))[:200]
            break
    return SessionCanonicalSpec(
        session_id=session_id,
        title=f"Session {session_id}",
        user_name=default_user,
        canonical_time=in_time,
        canonical_location=loc,
        present_names=(default_user,),
    )


_REQUIRED_OPENING_RE = re.compile(
    r"^(?:\s*我将继续这个奇幻又荒诞的故事[。．.!！]?\s*)+",
    re.MULTILINE,
)
_STATUS_BOX_RE = re.compile(
    r"^\s*[─━—\-=]{3,}\s*\r?\n\s*(?:角色状态栏|系统状态栏|当前状态栏)[\s\S]{0,900}?\r?\n\s*[─━—\-=]{3,}\s*",
    re.MULTILINE,
)
_INLINE_STATUS_BOX_RE = re.compile(
    r"^\s*[─━—\-=]{3,}\s*(?:角色状态栏|系统状态栏|当前状态栏)[\s\S]{0,600}?[─━—\-=]{3,}\s*"
)


def clean_recent_assistant_text(text_in: str) -> str:
    """Strip mechanical opening boilerplate and status-bar shells while preserving prose."""
    if not text_in:
        return ""
    cleaned = text_in.strip()
    cleaned = _REQUIRED_OPENING_RE.sub("", cleaned).strip()
    cleaned = _STATUS_BOX_RE.sub("", cleaned).strip()
    cleaned = _INLINE_STATUS_BOX_RE.sub("", cleaned).strip()
    cleaned = _REQUIRED_OPENING_RE.sub("", cleaned).strip()
    return cleaned if cleaned else text_in.strip()


_MARKDOWN_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_MARKDOWN_ITALIC_RE = re.compile(r"\*([^*]+)\*")
_NUM_PREFIX_RE = re.compile(r"^(?:第?[0-9０-９]+[、.．)\s]+|[A-Z][、.．)\s]+)")
_PAREN_EXTRACT_RE = re.compile(r"[（(]([^（）()]+)[）)]")

_ENTITY_NOISE_WORDS = frozenset(
    {
        "姓名", "分类", "项目", "阵营", "维度", "卡种", "卡片类型", "资产类别",
        "楼栋", "楼盘", "物业", "冲突点", "完整名单与当前状态", "待攻略",
        "其余", "重点", "核心", "主角", "宿主", "速查卡", "精要卡", "管理层",
        "代表角色", "总指挥", "妈妈桑", "配角", "管家团", "女高管", "女团五美",
        "五闺蜜", "八美速查", "三美", "四美", "双珠", "五美", "四人", "两强",
        "学院与精英", "四位女高管", "女团五美",
        "五闺蜜", "近期待触发卡片", "基础档案", "外貌气质", "性格内核",
        "当前关系", "互动要点", "当前状态", "基本信息", "外貌风格", "战略价值",
        "已解锁奖励", "特征", "定位", "校准说明", "备注", "总计", "合计", "储备池", "备选池", "待入池", "非攻略", "已接触", "候补线", "名门世家", "计划", "无职业", "无社保", "银行余额", "余额为零", "姐妹", "实权精英", "核心师资", "核心学生", "其余八美", "惩罚池", "网红线", "欧美线", "黑人线", "欧美/黑人线", "首批", "代表角色",
    }
)



def _split_top_level(text_in: str, sep_chars: str = "、,，;；") -> list[str]:
    """Split text on separator chars only when parenthesis depth == 0."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text_in:
        if ch in "（(":
            depth += 1
            buf.append(ch)
        elif ch in "）)":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and ch in sep_chars:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts

def _strip_md(value: str) -> str:
    s = _MARKDOWN_BOLD_RE.sub(r"\1", value or "")
    s = _MARKDOWN_ITALIC_RE.sub(r"\1", s)
    s = s.replace("`", "").strip()
    return re.sub(r"\s+", " ", s)


def _split_h2_sections(md_text: str) -> list[tuple[str, str]]:
    parts = re.split(r"(?m)^(?=##\s+)", md_text)
    sections: list[tuple[str, str]] = []
    for part in parts:
        part = part.strip()
        if not part.startswith("## "):
            continue
        lines = part.splitlines()
        heading = lines[0].lstrip("#").strip()
        body = "\n".join(lines[1:]).strip()
        sections.append((heading, body))
    return sections


def _split_h3_sections(md_text: str) -> list[tuple[str, str]]:
    parts = re.split(r"(?m)^(?=###\s+)", md_text)
    sections: list[tuple[str, str]] = []
    for part in parts:
        part = part.strip()
        if not part.startswith("### "):
            continue
        lines = part.splitlines()
        heading = lines[0].lstrip("#").strip()
        body = "\n".join(lines[1:]).strip()
        sections.append((heading, body))
    return sections


def _parse_markdown_tables(md_text: str) -> list[tuple[list[str], list[dict[str, str]]]]:
    lines = md_text.splitlines()
    tables: list[tuple[list[str], list[dict[str, str]]]] = []
    i = 0
    while i < len(lines) - 1:
        line = lines[i].strip()
        sep = lines[i + 1].strip()
        if (
            line.startswith("|")
            and line.endswith("|")
            and sep.startswith("|")
            and re.match(r"^\|[\s:|?-]+\|$", sep)
            and "-" in sep
        ):
            headers = [_strip_md(c) for c in line.strip("|").split("|")]
            rows: list[dict[str, str]] = []
            j = i + 2
            while j < len(lines):
                row_line = lines[j].strip()
                if not (row_line.startswith("|") and row_line.endswith("|")):
                    break
                cells = [_strip_md(c) for c in row_line.strip("|").split("|")]
                if len(cells) < len(headers):
                    cells.extend([""] * (len(headers) - len(cells)))
                rows.append({headers[k]: cells[k] for k in range(len(headers))})
                j += 1
            tables.append((headers, rows))
            i = j
        else:
            i += 1
    return tables


def _clean_person_name_and_aliases(raw: str) -> tuple[str, list[str]]:
    s = _strip_md(raw)
    s = _NUM_PREFIX_RE.sub("", s).strip()
    s = s.strip("：:·—- ")
    if not s:
        return "", []

    aliases: list[str] = []
    skip_markers = (
        "岁", "评分", "分", "罩杯", "cm", "kg", "主线", "定位", "状态",
        "已", "待", "当前", "在场", "总指挥", "管家", "正宫", "军师",
        "妈妈", "女神", "女儿", "女友", "之妻", "之女", "之母", "董事长",
        "总裁", "主人", "影后", "白月光", "大恶魔", "小恶魔", "小天使",
        "原点", "队长", "记者", "主播", "冠军", "司机", "顾问", "总监",
        "助理", "大丫鬟", "老板", "宿主", "主角", "君王", "太后", "尤物",
        "顶流", "超模", "贵妇", "才女", "管培生", "女高管", "人", "栋",
        "层", "会所", "破防", "突破", "共鸣", "独宠", "框架", "之夜",
        "合伙人", "引路人", "树洞", "双翼", "双姝", "五美", "三美",
        "四美", "家族", "姐妹", "闺蜜", "全员", "设定", "观察", "新世界",
        "国籍", "城市", "地区", "温柔", "清冷", "甜妹",
        "纯欲", "傲娇", "强势", "端庄", "高冷", "阔太", "体校", "泳池",
        "体操", "跨栏", "女排", "滑雪", "击剑", "主持", "模特", "设计师",
    )
    for match in _PAREN_EXTRACT_RE.findall(s):
        # Always pull explicitly quoted nicknames
        for q in re.findall(r"[“「\"]([^”」\"]{2,10})[”」\"]", match):
            if q not in aliases:
                aliases.append(q)
        # Only treat a simple parenthetical (no commas/digits/slashes) as a real-name alias
        m_clean = match.strip().strip("“”\"'「」")
        if not m_clean or any(ch in m_clean for ch in "，,；;：:·｜|/／0123456789"):
            continue
        if any(marker in m_clean for marker in skip_markers) or any(
            bad in m_clean for bad in ("池", "线", "牵头", "铺垫", "团", "队", "馆", "房", "院", "局", "赛", "会", "首入", "推进", "拍板", "捆绑", "传奇", "游泳", "跳水", "跨栏", "网球", "芭蕾", "辣妹", "复古", "温柔", "大满贯", "才女", "闺蜜", "网红")
        ):
            continue
        if re.match(r"^[A-Za-z][A-Za-z0-9 .'\-]{1,18}$", m_clean) or re.match(
            r"^[\u4e00-\u9fff]{2,3}$", m_clean
        ):
            if m_clean not in aliases:
                aliases.append(m_clean)

    base = _PAREN_EXTRACT_RE.sub("", s).strip()
    if "/" in base:
        parts = [p.strip() for p in re.split(r"\s*/\s*", base) if p.strip()]
        if len(parts) == 2 and all(len(p) <= 22 for p in parts):
            base = parts[0]
            if parts[1] not in aliases:
                aliases.append(parts[1])

    if " · " in base:
        base = base.split(" · ", 1)[0].strip()

    base = re.sub(r"^含(?=[\u4e00-\u9fff]{2,5})", "", base)
    base = base.strip("：:·—-「」“”\"' ")
    aliases = [a for a in dict.fromkeys(aliases) if a and a != base]
    return base, aliases


def _is_valid_entity_name(name: str, banned_lower: set[str]) -> bool:
    if not name or len(name) < 2 or len(name) > 26:
        return False
    low = name.casefold()
    if low in banned_lower:
        return False
    if any(tok in name for tok in _ENTITY_NOISE_WORDS):
        return False
    if re.search(r"[？?！!。；;，,：:\[\]【】（）()「」“”\"]", name):
        return False
    if re.match(r"^[0-9０-９.\-%¥￥+$]+(?:cm|kg|岁|分|亿|万|套|栋|人)?$", name, re.I):
        return False
    if "—" in name:
        return False
    if len(name) > 10 and not re.search(r"[A-Za-z]", name):
        return False
    return True


def _parse_int_score(raw: str, default: int = 70) -> int:
    s = (raw or "").strip()
    if "∞" in s or "无限" in s or "满级" in s or "彻底臣服" in s or "无条件" in s:
        return 100
    m = re.search(r"(\d{1,3})", s)
    if m:
        return max(0, min(100, int(m.group(1))))
    if any(k in s for k in ("正宫", "原配", "挚爱", "深度", "核心", "灵魂伴侣", "完全臣服", "已收服")):
        return 92
    if any(k in s for k in ("依恋", "突破", "同盟", "归属", "已推倒", "已臣服")):
        return 82
    if any(k in s for k in ("喜欢", "暧昧", "好感", "拉扯", "观察")):
        return 62
    if any(k in s for k in ("待攻略", "未攻略", "目标", "潜在", "悬念")):
        return 30
    return default


def parse_episodes_and_summary(
    story_md: str,
    total_turns: int,
    *,
    max_summary_chars: int = 3400,
) -> tuple[list[dict[str, Any]], str]:
    episodes: list[dict[str, Any]] = []
    h2_sections = _split_h2_sections(story_md)

    raw_chunks: list[tuple[str, str]] = []
    for h2_title, h2_body in h2_sections:
        h3_subs = _split_h3_sections(h2_body)
        if h3_subs:
            for h3_title, h3_body in h3_subs:
                raw_chunks.append((f"{h2_title} · {h3_title}", h3_body))
        else:
            raw_chunks.append((h2_title, h2_body))

    if not raw_chunks and story_md.strip():
        raw_chunks.append(("完整故事总纲", story_md.strip()))

    count = max(1, len(raw_chunks))
    effective_turns = max(1, total_turns)
    for idx, (title, body) in enumerate(raw_chunks, start=1):
        clean_body = re.sub(r"\n{3,}", "\n\n", body).strip()
        start_turn = max(1, int((idx - 1) * effective_turns / count) + 1)
        end_turn = max(start_turn, int(idx * effective_turns / count))
        if idx == count:
            end_turn = effective_turns
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[。！？])\s*", clean_body.replace("\n", " "))
            if len(s.strip()) >= 12
        ]
        state_changes = " ".join(sentences[-2:])[:420] if sentences else ""
        episodes.append(
            {
                "episode_number": idx,
                "start_turn": start_turn,
                "end_turn": end_turn,
                "title": _strip_md(title)[:160],
                "summary_sfw": clean_body[:1800],
                "state_changes": state_changes,
                "foreshadowing": "",
                "entities": [],
            }
        )

    summary_lines: list[str] = []
    per_chunk_budget = max(140, (max_summary_chars - 200) // max(1, len(raw_chunks)))
    for title, body in raw_chunks:
        flat = re.sub(r"\s+", " ", _strip_md(body)).strip()
        snippet = flat[:per_chunk_budget].rstrip("，,、 ")
        if len(flat) > per_chunk_budget:
            snippet += "…"
        summary_lines.append(f"- **{_strip_md(title)}**：{snippet}")

    overall = "\n".join(summary_lines)
    if len(overall) > max_summary_chars:
        overall = overall[: max_summary_chars - 1] + "…"
    return episodes, overall


def _merge_entity_record(
    entities_map: dict[str, dict[str, Any]],
    alias_index: dict[str, str],
    *,
    name: str,
    aliases: Sequence[str] = (),
    tier: str = "supporting",
    entity_type: str = "character",
    identity: str = "",
    appearance: str = "",
    personality: str = "",
    voice: str = "",
    core_drive: str = "",
    location: str = "",
    mood: str = "",
    current_goal: str = "",
    offscreen_move: str = "",
    affection: int | None = None,
    trust: int | None = None,
    tension: int | None = None,
    relation_type: str = "",
    stance_summary: str = "",
    banned_lower: set[str],
) -> str | None:
    clean_name = re.sub(r"[（(][^）)]*[）)]", "", (name or "")).strip()
    clean_name = re.sub(r"\s+", " ", clean_name)
    if not _is_valid_entity_name(clean_name, banned_lower):
        return None

    key = clean_name.casefold()
    existing_key = alias_index.get(key)
    # Only merge via alias if an incoming alias directly equals an existing canonical name
    if existing_key is None:
        for al in aliases:
            al_key = al.strip().casefold()
            if al_key in entities_map:
                existing_key = al_key
                break

    tier_rank = {"protagonist": 4, "major": 3, "supporting": 2, "minor_npc": 1}

    if existing_key and existing_key in entities_map:
        rec = entities_map[existing_key]
        if tier_rank.get(tier, 1) > tier_rank.get(rec["tier"], 1):
            rec["tier"] = tier
        merged_aliases = list(rec["aliases"])
        if clean_name != rec["canonical_name"] and clean_name not in merged_aliases:
            merged_aliases.append(clean_name)
        for al in aliases:
            al_c = normalize_entity_name(al)
            if (
                al_c
                and len(al_c) >= 2
                and al_c != rec["canonical_name"]
                and al_c.casefold() not in banned_lower
                and al_c not in merged_aliases
            ):
                merged_aliases.append(al_c)
        rec["aliases"] = merged_aliases
        sc = rec["static_card"]
        ds = rec["dynamic_state"]
        for field_name, val in (
            ("identity", identity),
            ("appearance", appearance),
            ("personality", personality),
            ("voice", voice),
            ("core_drive", core_drive),
        ):
            if val and len(val) > len(str(sc.get(field_name) or "")):
                sc[field_name] = val[:420]
        for field_name, val in (
            ("location", location),
            ("mood", mood),
            ("current_goal", current_goal),
            ("offscreen_move", offscreen_move),
        ):
            if val and len(val) > len(str(ds.get(field_name) or "")):
                ds[field_name] = val[:260]
        if affection is not None:
            rec["rel_affection"] = max(rec.get("rel_affection", 0), affection)
        if trust is not None:
            rec["rel_trust"] = max(rec.get("rel_trust", 0), trust)
        if tension is not None:
            rec["rel_tension"] = max(rec.get("rel_tension", 0), tension)
        if relation_type and not rec.get("rel_type"):
            rec["rel_type"] = relation_type[:64]
        if stance_summary and len(stance_summary) > len(str(rec.get("rel_stance") or "")):
            rec["rel_stance"] = stance_summary[:360]
        for al in rec["aliases"]:
            alias_index.setdefault(al.casefold(), existing_key)
        return existing_key

    clean_aliases = [
        normalize_entity_name(a)
        for a in aliases
        if normalize_entity_name(a)
        and len(normalize_entity_name(a)) >= 2
        and normalize_entity_name(a) != clean_name
        and normalize_entity_name(a).casefold() not in banned_lower
    ]
    rec = {
        "canonical_name": clean_name,
        "entity_type": entity_type,
        "aliases": list(dict.fromkeys(clean_aliases)),
        "tier": tier,
        "static_card": {
            "identity": identity[:420],
            "appearance": appearance[:420],
            "personality": personality[:420],
            "voice": voice[:240],
            "core_drive": core_drive[:240],
        },
        "dynamic_state": {
            "location": location[:200],
            "outfit": "",
            "mood": mood[:160],
            "physical_state": "",
            "current_goal": current_goal[:240],
            "offscreen_move": offscreen_move[:240],
        },
        "rel_affection": affection if affection is not None else 70,
        "rel_trust": trust if trust is not None else 65,
        "rel_tension": tension if tension is not None else 45,
        "rel_type": relation_type[:64] or "红颜/关联人物",
        "rel_stance": stance_summary[:360],
    }
    entities_map[key] = rec
    alias_index[key] = key
    for al in rec["aliases"]:
        alias_index.setdefault(al.casefold(), key)
    return key


def _extract_card_fields(body: str) -> dict[str, str]:
    fields: dict[str, list[str]] = {
        "identity": [],
        "appearance": [],
        "personality": [],
        "stance": [],
        "goal": [],
        "aliases": [],
    }
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line.startswith("-"):
            continue
        clean = _strip_md(line.lstrip("- ").strip())
        if "：" in clean:
            label, val = clean.split("：", 1)
        elif ":" in clean:
            label, val = clean.split(":", 1)
        else:
            fields["identity"].append(clean)
            continue
        label = label.strip()
        val = val.strip()
        if not val:
            continue
        m_call = re.search(r"称呼[：:]\s*([^｜|\n]+)", val)
        if m_call:
            for al in re.split(r"[/／、,，\s]+", m_call.group(1)):
                al_c = al.strip("“”\"'「」 ")
                if 2 <= len(al_c) <= 10:
                    fields["aliases"].append(al_c)
        if any(k in label for k in ("基础", "基本", "身份", "特征", "校准")):
            fields["identity"].append(val)
        elif any(k in label for k in ("外貌", "气质", "风格")):
            fields["appearance"].append(val)
        elif any(k in label for k in ("性格", "演变", "内核")):
            fields["personality"].append(val)
        elif any(k in label for k in ("关系", "现状", "当前", "定位", "名场面", "战略")):
            fields["stance"].append(val)
        elif any(k in label for k in ("互动", "切入", "钩子", "计划", "后续", "要点")):
            fields["goal"].append(val)
        else:
            fields["stance"].append(f"{label}：{val}")
    return {
        "identity": "；".join(fields["identity"]),
        "appearance": "；".join(fields["appearance"]),
        "personality": "；".join(fields["personality"]),
        "stance": "；".join(fields["stance"]),
        "goal": "；".join(fields["goal"]),
        "aliases": "|".join(dict.fromkeys(fields["aliases"])),
    }


def _split_multi_person_heading(heading: str) -> list[tuple[str, list[str]]]:
    h = _strip_md(heading)
    h = _NUM_PREFIX_RE.sub("", h).strip()
    results: list[tuple[str, list[str]]] = []

    if "：" in h:
        left, right = h.split("：", 1)
        left_clean = re.sub(r"与三?女儿.*$", "", left).strip()
        if left_clean and not any(w in left_clean for w in ("三美", "四美", "五美", "双珠", "女团")):
            n, al = _clean_person_name_and_aliases(left_clean)
            if n:
                results.append((n, al))
        right_no_tail = re.sub(r"[（(][^）)]*(?:框架|共侍|欢乐一家人|之夜|栋)[^）)]*[）)]", "", right)
        for item in re.split(r"[、,，&＆]", right_no_tail):
            n, al = _clean_person_name_and_aliases(item)
            if n:
                results.append((n, al))
        if results:
            return results

    if "&" in h or "＆" in h:
        h_no_tail = re.sub(r"[（(][^）)]*[）)]\s*$", "", h)
        for item in re.split(r"[&＆]", h_no_tail):
            n, al = _clean_person_name_and_aliases(item)
            if n:
                results.append((n, al))
        if results:
            return results

    n, al = _clean_person_name_and_aliases(h)
    if n:
        results.append((n, al))
    return results


def parse_entities_and_relationships(
    cards_md: str,
    memory_md: str,
    *,
    protagonist_name: str,
    banned_names: Sequence[str] = (),
) -> list[dict[str, Any]]:
    banned_lower = {b.casefold() for b in banned_names}
    entities_map: dict[str, dict[str, Any]] = {}
    alias_index: dict[str, str] = {}

    _merge_entity_record(
        entities_map,
        alias_index,
        name=protagonist_name,
        tier="protagonist",
        identity="故事主角 / 核心视角",
        banned_lower=banned_lower,
    )

    for h2_idx, (h2_title, h2_body) in enumerate(_split_h2_sections(cards_md)):
        is_protagonist_sec = "主角" in h2_title or h2_title.startswith("零")
        is_major_sec = (
            h2_idx <= 4
            or any(
                k in h2_title
                for k in ("核心", "正宫", "挚爱", "大本营", "海外已收服", "四美", "三大", "冠军", "央视", "政界", "豪门", "红颜", "双女主")
            )
        )
        default_tier = "protagonist" if is_protagonist_sec else ("major" if is_major_sec else "supporting")

        h3_blocks = _split_h3_sections(h2_body)
        for h3_title, h3_body in h3_blocks:
            fields = _extract_card_fields(h3_body)
            extra_aliases = [a for a in fields["aliases"].split("|") if a]
            is_composite = any(
                k in h3_title
                for k in ("速查", "精要卡", "代表角色", "女高管", "女团五美", "五闺蜜", "即将解锁", "归国压轴", "终极", "配角", "管家团")
            )
            if is_composite:
                for line in h3_body.splitlines():
                    line_s = line.strip()
                    if not line_s.startswith("-"):
                        continue
                    body_line = line_s.lstrip("- ").strip()
                    if "：" in body_line:
                        cat_prefix, rest = body_line.split("：", 1)
                        cat_clean = _strip_md(cat_prefix)
                        # Only strip category prefix when prefix is not an individual character label
                        prefix_base = _PAREN_EXTRACT_RE.sub("", cat_clean).strip()
                        if any(
                            k in prefix_base
                            for k in ("师资", "学生", "姐妹", "精英", "八美", "储备", "线", "池", "团", "女优", "高管", "代表", "首批", "惩罚")
                        ):
                            body_line = rest.strip()
                    for seg in _split_top_level(body_line, "、;；"):
                        seg_clean = seg.strip()
                        if not seg_clean:
                            continue
                        m_b = re.search(r"\*\*([^*]{2,32})\*\*", seg_clean)
                        raw_nm = m_b.group(1) if m_b else seg_clean
                        desc = _strip_md(seg_clean)
                        for nm, al in _split_multi_person_heading(raw_nm):
                            aff = _parse_int_score(desc, 78 if ("已" in desc or "∞" in desc or "臣服" in desc or "收服" in desc) else 48)
                            _merge_entity_record(
                                entities_map,
                                alias_index,
                                name=nm,
                                aliases=al,
                                tier="supporting",
                                identity=desc[:260],
                                stance_summary=desc[:260],
                                affection=aff,
                                trust=max(35, aff - 5),
                                banned_lower=banned_lower,
                            )
                continue

            people = _split_multi_person_heading(h3_title)
            for idx_p, (nm, al) in enumerate(people):
                tier = "protagonist" if is_protagonist_sec and idx_p == 0 else default_tier
                if tier == "protagonist" and nm != protagonist_name:
                    al = [*al, nm]
                    nm = protagonist_name
                aff = _parse_int_score(fields["identity"] + " " + fields["stance"], 85 if tier == "major" else 70)
                _merge_entity_record(
                    entities_map,
                    alias_index,
                    name=nm,
                    aliases=[*al, *(extra_aliases if len(people) == 1 else [])],
                    tier=tier,
                    identity=fields["identity"] or _strip_md(h3_title),
                    appearance=fields["appearance"],
                    personality=fields["personality"],
                    current_goal=fields["goal"],
                    stance_summary=fields["stance"],
                    affection=aff,
                    trust=max(40, aff - 5),
                    tension=min(90, max(35, aff - 10)),
                    banned_lower=banned_lower,
                )

        if not h3_blocks:
            for line in h2_body.splitlines():
                line_s = line.strip()
                if not line_s.startswith("-"):
                    continue
                body_line = line_s.lstrip("- ").strip()
                if "：" in body_line:
                    pref, rest = body_line.split("：", 1)
                    if any(k in _strip_md(pref) for k in ("其余八美", "速查", "名单", "池", "储备")):
                        body_line = rest.strip()
                for seg in _split_top_level(body_line, "、;；"):
                    m_b = re.search(r"\*\*([^*]{2,36})\*\*", seg)
                    raw_nm = m_b.group(1) if m_b else seg
                    desc = _strip_md(seg)
                    for nm, al in _split_multi_person_heading(raw_nm):
                        aff = _parse_int_score(desc, 80 if "待攻略" not in h2_title else 35)
                        _merge_entity_record(
                            entities_map,
                            alias_index,
                            name=nm,
                            aliases=al,
                            tier="major" if any(k in h2_title for k in ("核心", "贵妇", "十二钗")) else "supporting",
                            identity=desc[:260],
                            stance_summary=desc[:260],
                            affection=aff,
                            trust=max(35, aff - 5),
                            banned_lower=banned_lower,
                        )

    for headers, rows in _parse_markdown_tables(memory_md):
        name_col = next((h for h in headers if "姓名" in h), None)
        if not name_col:
            continue
        for row in rows:
            raw_name = row.get(name_col, "")
            if not raw_name:
                continue
            age_val = next((row[h] for h in headers if "年龄" in h and row.get(h)), "")
            id_val = next((row[h] for h in headers if any(k in h for k in ("身份", "项目", "特质", "特点", "职责")) and row.get(h)), "")
            body_val = next((row[h] for h in headers if any(k in h for k in ("身材", "评分")) and row.get(h)), "")
            aff_val = next((row[h] for h in headers if "亲密" in h and row.get(h)), "")
            call_val = next((row[h] for h in headers if "称呼" in h and row.get(h)), "")
            status_val = next((row[h] for h in headers if any(k in h for k in ("状态", "定位", "关系", "阶段", "住处", "去向", "分工", "悬念", "防线")) and row.get(h)), "")
            hook_val = next((row[h] for h in headers if any(k in h for k in ("钩子", "安排", "性格", "记忆点", "互动")) and row.get(h)), "")

            row_aliases: list[str] = []
            if call_val:
                for al in re.split(r"[/／、,，\s]+", call_val):
                    al_c = al.strip("“”\"'「」 ")
                    if 2 <= len(al_c) <= 10:
                        row_aliases.append(al_c)

            for nm, al in _split_multi_person_heading(raw_name):
                aff = _parse_int_score(aff_val or status_val, 70)
                tier = "major" if aff >= 90 else ("supporting" if aff >= 50 else "minor_npc")
                identity_parts = [p for p in (age_val, id_val, body_val) if p]
                _merge_entity_record(
                    entities_map,
                    alias_index,
                    name=nm,
                    aliases=[*al, *row_aliases],
                    tier=tier,
                    identity="｜".join(identity_parts),
                    stance_summary=status_val,
                    current_goal=hook_val,
                    affection=aff,
                    trust=max(30, aff - 5),
                    tension=min(90, max(30, aff - 10)),
                    banned_lower=banned_lower,
                )

    for headers, rows in _parse_markdown_tables(cards_md):
        list_col = next((h for h in headers if "名单" in h), None)
        cat_col = next((h for h in headers if "分类" in h), None)
        if not list_col:
            continue
        for row in rows:
            cat = row.get(cat_col or "", "")
            body = row.get(list_col, "")
            expanded_body = re.sub(r"第[一二三四五六七八九十\d]+批\d+人\(含([^)]+)\)(?:与[^、,，;；]+)?", r"\1", body)
            for chunk in _split_top_level(expanded_body, ";；"):
                sub = chunk.strip()
                if "：" in sub:
                    sub = sub.split("：", 1)[1].strip()
                for token in _split_top_level(sub, "、,，"):
                    nm, al = _clean_person_name_and_aliases(token)
                    if not nm:
                        continue
                    _merge_entity_record(
                        entities_map,
                        alias_index,
                        name=nm,
                        aliases=al,
                        tier="minor_npc" if ("入池" in cat or "非攻略" in cat) else "supporting",
                        identity=f"{cat}：{token.strip()}"[:240],
                        stance_summary=cat[:160],
                        affection=40 if ("待" in cat or "观察" in cat) else 60,
                        trust=40,
                        tension=30,
                        banned_lower=banned_lower,
                    )

    return list(entities_map.values())


def parse_plot_arcs_from_memory(memory_md: str) -> list[dict[str, Any]]:
    arcs: list[dict[str, Any]] = []
    for h2_title, h2_body in _split_h2_sections(memory_md):
        if not any(k in h2_title for k in ("行动", "计划", "路线图", "Next Plans")):
            continue
        current_stage = "进行中"
        for raw_line in h2_body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("###"):
                current_stage = _strip_md(line.lstrip("#").strip())
                continue
            m_num = re.match(r"^(?:[0-9]+\.|[-*])\s+\*\*([^*]{2,60})\*\*[：:\s]*(.*)$", line)
            if m_num:
                title = _strip_md(m_num.group(1))
                detail = _strip_md(m_num.group(2))
                arc_type = (
                    "main_arc"
                    if any(k in title + current_stage for k in ("即时", "短期", "主线", "核心", "五一", "开业", "破局", "终局"))
                    else "sub_quest"
                )
                arcs.append(
                    {
                        "arc_type": arc_type,
                        "title": title[:120],
                        "objective": (detail or title)[:420],
                        "current_stage": current_stage[:80],
                        "status": "active",
                        "stakes": "",
                        "due_trigger": "",
                    }
                )
            elif re.match(r"^(?:[0-9]+\.|[-*])\s+", line) and len(line) > 12:
                body = _strip_md(re.sub(r"^(?:[0-9]+\.|[-*])\s+", "", line))
                if arcs and raw_line.startswith("  "):
                    if len(arcs[-1]["objective"]) < 360:
                        arcs[-1]["objective"] = (arcs[-1]["objective"] + "；" + body)[:440]
                else:
                    arcs.append(
                        {
                            "arc_type": "sub_quest",
                            "title": body[:64],
                            "objective": body[:420],
                            "current_stage": current_stage[:80],
                            "status": "active",
                            "stakes": "",
                            "due_trigger": "",
                        }
                    )
    return arcs[:30]


def parse_knowledge_from_memory(memory_md: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    idx = 0
    for h2_title, h2_body in _split_h2_sections(memory_md):
        if any(k in h2_title for k in ("世界观", "系统硬规则", "核心设定", "核心机制")):
            for raw_line in h2_body.splitlines():
                line = raw_line.strip()
                if not (line.startswith("-") or re.match(r"^[0-9]+\.\s+", line)):
                    continue
                clean = _strip_md(re.sub(r"^(?:[-*]|[0-9]+\.)\s+", "", line))
                if len(clean) < 10:
                    continue
                idx += 1
                items.append(
                    {
                        "fact_key": f"world_rule_{idx:03d}",
                        "fact_text": clean[:420],
                        "secret_level": "public",
                    }
                )
        elif any(k in h2_title for k in ("资产卡", "资源卡")):
            for h3_title, h3_body in _split_h3_sections(h2_body):
                if any(k in h3_title for k in ("会所", "不动产", "据点", "设施")):
                    flat = re.sub(r"\s+", " ", _strip_md(h3_body))[:460]
                    if flat:
                        idx += 1
                        items.append(
                            {
                                "fact_key": f"asset_canon_{idx:03d}",
                                "fact_text": f"{_strip_md(h3_title)}：{flat}"[:500],
                                "secret_level": "public",
                            }
                        )
    return items[:40]


def _extract_assets_markdown(memory_md: str, inventory_seeds: Sequence[CanonicalInventorySeed]) -> tuple[str, str]:
    asset_section = ""
    for h2_title, h2_body in _split_h2_sections(memory_md):
        if any(k in h2_title for k in ("资产卡", "资源/随行卡", "资源卡")):
            asset_section = f"# {h2_title}\n\n{h2_body.strip()}\n"
            break
    if not asset_section and inventory_seeds:
        lines = ["# 资产与关键资源台账\n"]
        for item in inventory_seeds:
            lines.append(f"- **{item.name}**：{item.quantity:g}{item.unit}（{item.description}）")
        asset_section = "\n".join(lines) + "\n"

    summary_parts = [f"{item.name}:{item.quantity:g}{item.unit}" for item in inventory_seeds[:5]]
    summary_txt = " | ".join(summary_parts) if summary_parts else "详见 assets.md"
    return asset_section, summary_txt


@dataclass
class SessionRebuildResult:
    session_id: int
    title: str
    status: str
    turns_before: int = 0
    turns_after: int = 0
    turns_truncated: int = 0
    turns_marked_ooc: int = 0
    recent_turns_cleaned: int = 0
    entities_count: int = 0
    entities_major: int = 0
    relationships_count: int = 0
    inventory_count: int = 0
    arcs_count: int = 0
    knowledge_count: int = 0
    episodes_count: int = 0
    director_notes_count: int = 0
    fts_rows: int = 0
    anchor_time: str = ""
    anchor_location: str = ""
    present_count: int = 0
    audit_violations: list[str] = field(default_factory=list)
    error: str = ""


@dataclass
class CanonicalRebuildReport:
    started_at: str
    dry_run: bool
    db_path: str
    docs_dir: str
    backup_path: str = ""
    sessions: list[SessionRebuildResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "dry_run": self.dry_run,
            "db_path": self.db_path,
            "docs_dir": self.docs_dir,
            "backup_path": self.backup_path,
            "sessions": [asdict(s) for s in self.sessions],
        }


class CanonicalStoryRebuilder:
    """Rebuilds V3 Canon DB sessions cleanly from curated 3-document story suites."""

    def __init__(
        self,
        *,
        docs_dir: Path | str = Path("data/canonical_docs"),
        memory_base: Path | str = Path("data/memory"),
        specs: dict[int, SessionCanonicalSpec] | None = None,
        specs_path: Path | str | None = None,
        branch: str = DEFAULT_BRANCH,
    ) -> None:
        self.docs_dir = Path(docs_dir)
        self.memory_base = Path(memory_base)
        self.branch = branch
        self.canon_store = CanonStore()
        self.md_store = MarkdownMemoryStore(base=self.memory_base)
        if specs is not None:
            self.specs = dict(specs)
        else:
            default_path = Path(specs_path) if specs_path is not None else (self.docs_dir / "specs.json")
            self.specs = load_session_specs(default_path)

    async def rebuild_session(
        self,
        engine: AsyncEngine,
        session_id: int,
        *,
        dry_run: bool = False,
        sync_md: bool = True,
    ) -> SessionRebuildResult:
        doc_folder = self.docs_dir / str(session_id)
        story_path = doc_folder / "01_完整故事.md"
        memory_path = doc_folder / "02_RolePlay_Memory.md"
        cards_path = doc_folder / "03_重点人物角色卡.md"
        spec = self.specs.get(session_id)
        for p in (story_path, memory_path, cards_path):
            if not p.is_file():
                return SessionRebuildResult(
                    session_id=session_id,
                    title=spec.title if spec else f"Session {session_id}",
                    status="failed",
                    error=f"Missing canonical document: {p}",
                )

        story_md = story_path.read_text(encoding="utf-8")
        memory_md = memory_path.read_text(encoding="utf-8")
        cards_md = cards_path.read_text(encoding="utf-8")
        if spec is None:
            spec = _auto_spec_from_docs(session_id, memory_md)

        result = SessionRebuildResult(
            session_id=session_id,
            title=spec.title,
            status="dry_run" if dry_run else "ok",
            anchor_time=spec.canonical_time,
            anchor_location=spec.canonical_location,
        )

        session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

        async with session_factory() as db:
            sess_row = await db.get(Session, session_id)
            if sess_row is None:
                result.status = "failed"
                result.error = f"Session {session_id} not found in SQLite sessions table"
                return result

            existing_turns = list(
                (
                    await db.execute(
                        select(StoryTurn)
                        .where(
                            StoryTurn.session_id == session_id,
                            StoryTurn.branch == self.branch,
                        )
                        .order_by(StoryTurn.turn_number.asc())
                    )
                ).scalars().all()
            )
            result.turns_before = len(existing_turns)

            surviving_turns: list[StoryTurn] = []
            truncated_turns: list[StoryTurn] = []
            for t in existing_turns:
                if spec.truncate_from_turn is not None and t.turn_number >= spec.truncate_from_turn:
                    truncated_turns.append(t)
                else:
                    surviving_turns.append(t)
            result.turns_truncated = len(truncated_turns)
            result.turns_after = len(surviving_turns)

            latest_turn_num = surviving_turns[-1].turn_number if surviving_turns else 0

            episodes_data, overall_summary = parse_episodes_and_summary(
                story_md,
                total_turns=max(1, latest_turn_num),
            )
            entities_data = parse_entities_and_relationships(
                cards_md,
                memory_md,
                protagonist_name=spec.user_name,
                banned_names=spec.banned_entity_names,
            )
            arcs_data = parse_plot_arcs_from_memory(memory_md)
            knowledge_data = parse_knowledge_from_memory(memory_md)

            existing_names_lower = {e["canonical_name"].casefold() for e in entities_data}
            for pname in spec.present_names:
                if pname.casefold() not in existing_names_lower:
                    entities_data.append(
                        {
                            "canonical_name": pname,
                            "entity_type": "character",
                            "aliases": [],
                            "tier": "protagonist" if pname == spec.user_name else "major",
                            "static_card": {"identity": "当前在场核心角色", "appearance": "", "personality": "", "voice": "", "core_drive": ""},
                            "dynamic_state": {"location": spec.canonical_location, "outfit": "", "mood": "", "physical_state": "", "current_goal": "", "offscreen_move": ""},
                            "rel_affection": 85,
                            "rel_trust": 80,
                            "rel_tension": 55,
                            "rel_type": "核心红颜",
                            "rel_stance": "当前在场",
                        }
                    )
                    existing_names_lower.add(pname.casefold())

            violations: list[str] = []
            for term in spec.audit_forbidden_terms:
                for ent in entities_data:
                    if term in ent["canonical_name"]:
                        violations.append(f"entity:{ent['canonical_name']} contains {term}")
                for inv in spec.inventory_seeds:
                    if term in inv.name:
                        violations.append(f"inventory:{inv.name} contains {term}")
                if term in spec.canonical_time or term in spec.canonical_location:
                    violations.append(f"anchor contains {term}")
            result.audit_violations = violations

            result.entities_count = len(entities_data)
            result.entities_major = sum(1 for e in entities_data if e["tier"] in ("protagonist", "major"))
            result.relationships_count = sum(1 for e in entities_data if e["canonical_name"] != spec.user_name)
            result.inventory_count = len(spec.inventory_seeds)
            result.arcs_count = len(arcs_data)
            result.knowledge_count = len(knowledge_data)
            result.episodes_count = len(episodes_data)
            result.director_notes_count = len(spec.standing_director_notes)
            result.present_count = len(spec.present_names)

            ic_surviving = [
                t for t in surviving_turns if t.msg_type == "ic" and t.turn_number not in spec.mark_ooc_turns
            ]
            recent_ic = ic_surviving[-25:]
            result.turns_marked_ooc = sum(1 for t in surviving_turns if t.turn_number in spec.mark_ooc_turns)
            result.recent_turns_cleaned = sum(
                1
                for t in recent_ic
                if clean_recent_assistant_text(t.assistant_raw) != (t.assistant_raw or "").strip()
            )

            if dry_run:
                result.fts_rows = (
                    len(ic_surviving)
                    + len(entities_data)
                    + len(episodes_data)
                    + len(knowledge_data)
                    + len(arcs_data)
                )
                return result

            if spec.truncate_from_turn is not None:
                await db.execute(
                    delete(StoryTurn).where(
                        StoryTurn.session_id == session_id,
                        StoryTurn.branch == self.branch,
                        StoryTurn.turn_number >= spec.truncate_from_turn,
                    )
                )

            for t in surviving_turns:
                if t.turn_number in spec.mark_ooc_turns:
                    t.msg_type = "ooc"
                if not t.delta_json or t.delta_json.strip() in ("", "{}"):
                    t.delta_json = json.dumps({"canonical_rebuilt": True}, ensure_ascii=False)
            for t in recent_ic:
                cleaned = clean_recent_assistant_text(t.assistant_raw)
                if cleaned != t.assistant_raw:
                    t.assistant_raw = cleaned

            sess_row.user_name = spec.user_name
            sess_row.summary = overall_summary
            sess_row.current_branch = self.branch

            for model_cls in (
                StoryRelationship,
                KnowledgeItem,
                PlotArc,
                InventoryItem,
                StoryEpisode,
                WorldStateSnapshot,
                DirectorNote,
                StoryEntity,
            ):
                await db.execute(delete(model_cls).where(model_cls.session_id == session_id))
            await db.flush()

            try:
                await db.execute(
                    text("DELETE FROM story_search_fts WHERE session_id = :sid"),
                    {"sid": session_id},
                )
            except Exception:
                pass

            name_to_entity: dict[str, StoryEntity] = {}
            alias_to_entity: dict[str, StoryEntity] = {}
            protagonist_entity: StoryEntity | None = None

            for ent in entities_data:
                is_present = ent["canonical_name"] in spec.present_names
                dyn = dict(ent["dynamic_state"])
                if is_present and not dyn.get("location"):
                    dyn["location"] = spec.canonical_location
                row = StoryEntity(
                    session_id=session_id,
                    canonical_name=ent["canonical_name"],
                    entity_type=ent["entity_type"],
                    aliases_json=json.dumps(ent["aliases"], ensure_ascii=False),
                    tier=ent["tier"],
                    static_card_json=json.dumps(ent["static_card"], ensure_ascii=False),
                    dynamic_state_json=json.dumps(dyn, ensure_ascii=False),
                    intimate_profile="",
                    first_seen_turn=1,
                    last_seen_turn=latest_turn_num if is_present else max(1, latest_turn_num - 1),
                    is_active=True,
                )
                db.add(row)
                await db.flush()
                name_to_entity[ent["canonical_name"].casefold()] = row
                alias_to_entity[ent["canonical_name"].casefold()] = row
                for al in ent["aliases"]:
                    alias_to_entity.setdefault(al.casefold(), row)
                if ent["canonical_name"] == spec.user_name:
                    protagonist_entity = row

            rel_count = 0
            if protagonist_entity is not None:
                for ent in entities_data:
                    if ent["canonical_name"] == spec.user_name:
                        continue
                    target = name_to_entity.get(ent["canonical_name"].casefold())
                    if target is None or target.id == protagonist_entity.id:
                        continue
                    db.add(
                        StoryRelationship(
                            session_id=session_id,
                            source_entity_id=protagonist_entity.id,
                            target_entity_id=target.id,
                            relation_type=ent.get("rel_type") or "红颜/关联人物",
                            affection=int(ent.get("rel_affection", 70)),
                            trust=int(ent.get("rel_trust", 65)),
                            tension=int(ent.get("rel_tension", 45)),
                            power_dynamic="protagonist_led",
                            stance_summary=str(ent.get("rel_stance") or "")[:360],
                            last_updated_turn=latest_turn_num,
                        )
                    )
                    rel_count += 1
            result.relationships_count = rel_count

            for seed in spec.inventory_seeds:
                db.add(
                    InventoryItem(
                        session_id=session_id,
                        owner_entity_id=protagonist_entity.id if protagonist_entity else None,
                        item_key=seed.item_key,
                        name=seed.name,
                        category=seed.category,
                        quantity=seed.quantity,
                        unit=seed.unit,
                        description=seed.description,
                        last_updated_turn=latest_turn_num,
                    )
                )

            known_ids = [protagonist_entity.id] if protagonist_entity else []
            knowledge_rows: list[KnowledgeItem] = []
            for kitem in knowledge_data:
                kr = KnowledgeItem(
                    session_id=session_id,
                    fact_key=kitem["fact_key"],
                    fact_text=kitem["fact_text"],
                    secret_level=kitem["secret_level"],
                    known_by_json=json.dumps(known_ids, ensure_ascii=False),
                    unknown_by_json="[]",
                    source_turn=latest_turn_num,
                    is_active=True,
                )
                db.add(kr)
                knowledge_rows.append(kr)

            arc_rows: list[PlotArc] = []
            for arc in arcs_data:
                involved_ids = [
                    e.id
                    for e in name_to_entity.values()
                    if e.canonical_name != spec.user_name
                    and (e.canonical_name in arc["title"] or e.canonical_name in arc["objective"])
                ][:8]
                ar = PlotArc(
                    session_id=session_id,
                    arc_type=arc["arc_type"],
                    title=arc["title"],
                    objective=arc["objective"],
                    current_stage=arc["current_stage"],
                    status=arc["status"],
                    stakes=arc["stakes"],
                    involved_entities_json=json.dumps(involved_ids, ensure_ascii=False),
                    due_trigger=arc["due_trigger"],
                    created_turn=latest_turn_num,
                    last_touched_turn=latest_turn_num,
                    evidence_quote="canonical-rebuild-v3",
                )
                db.add(ar)
                arc_rows.append(ar)

            episode_rows: list[StoryEpisode] = []
            for ep in episodes_data:
                ep_entities = [
                    e.canonical_name
                    for e in name_to_entity.values()
                    if e.canonical_name != spec.user_name
                    and (e.canonical_name in ep["title"] or e.canonical_name in ep["summary_sfw"][:400])
                ][:12]
                er = StoryEpisode(
                    session_id=session_id,
                    branch=self.branch,
                    episode_number=ep["episode_number"],
                    start_turn=ep["start_turn"],
                    end_turn=ep["end_turn"],
                    title=ep["title"],
                    summary_sfw=ep["summary_sfw"],
                    state_changes=ep["state_changes"],
                    foreshadowing=ep["foreshadowing"],
                    entities_json=json.dumps(ep_entities, ensure_ascii=False),
                )
                db.add(er)
                episode_rows.append(er)

            for note_text in spec.standing_director_notes:
                db.add(
                    DirectorNote(
                        session_id=session_id,
                        content=note_text,
                        remaining_turns=999,
                        created_turn=latest_turn_num,
                        active=True,
                    )
                )

            await db.flush()

            present_ids: list[int] = []
            for pname in spec.present_names:
                ent_obj = alias_to_entity.get(pname.casefold())
                if ent_obj is not None and ent_obj.id not in present_ids:
                    present_ids.append(ent_obj.id)
            result.present_count = len(present_ids)

            state_blob = await self.canon_store._capture_state_blob(db, session_id)
            db.add(
                WorldStateSnapshot(
                    session_id=session_id,
                    branch=self.branch,
                    turn_number=latest_turn_num,
                    label=CHECKPOINT_LABEL,
                    in_game_time=spec.canonical_time,
                    location=spec.canonical_location,
                    present_entity_ids_json=json.dumps(present_ids, ensure_ascii=False),
                    pacing_phase=spec.pacing_phase,
                    stagnation_count=0,
                    tension_level=spec.tension_level,
                    overall_summary_sfw=overall_summary,
                    state_blob_json=json.dumps(state_blob, ensure_ascii=False),
                )
            )
            await db.flush()

            fts_count = 0
            try:
                for ent_obj in name_to_entity.values():
                    await self.canon_store._index_entity(db, ent_obj)
                    fts_count += 1
                for kr in knowledge_rows:
                    await self.canon_store._index_knowledge(db, kr)
                    fts_count += 1
                for ar in arc_rows:
                    await self.canon_store._index_arc(db, ar)
                    fts_count += 1
                for er in episode_rows:
                    await self.canon_store._index_episode(db, er)
                    fts_count += 1
                for turn_obj in surviving_turns:
                    if turn_obj.msg_type != "ic":
                        continue
                    summary_text = (turn_obj.canon_event_summary or "").strip()
                    if not summary_text:
                        summary_text = clean_recent_assistant_text(turn_obj.assistant_raw)[:300]
                    await db.execute(
                        text(
                            "INSERT INTO story_search_fts (session_id, doc_type, ref_id, title, body) "
                            "VALUES (:sid, 'turn', :ref_id, :title, :body)"
                        ),
                        {
                            "sid": session_id,
                            "ref_id": turn_obj.id,
                            "title": expand_cjk_bigrams(f"第 {turn_obj.turn_number} 回合"),
                            "body": expand_cjk_bigrams(summary_text[:600]),
                        },
                    )
                    fts_count += 1
            except Exception as exc:
                logger.warning("FTS5 reindex skipped for session %s: %s", session_id, exc)
            result.fts_rows = fts_count

            await db.commit()

            if sync_md:
                await self._sync_clean_markdown_views(
                    db=db,
                    session_id=session_id,
                    spec=spec,
                    memory_md=memory_md,
                    overall_summary=overall_summary,
                    entities=list(name_to_entity.values()),
                    surviving_turns=surviving_turns,
                    truncated=bool(truncated_turns),
                )

        return result

    async def _sync_clean_markdown_views(
        self,
        *,
        db: AsyncSession,
        session_id: int,
        spec: SessionCanonicalSpec,
        memory_md: str,
        overall_summary: str,
        entities: Sequence[StoryEntity],
        surviving_turns: Sequence[StoryTurn],
        truncated: bool,
    ) -> None:
        sdir = self.memory_base / str(session_id)
        sdir.mkdir(parents=True, exist_ok=True)

        await self.canon_store.export_markdown_views(
            db, session_id, self.md_store, branch=self.branch
        )
        await self.md_store.write_text(session_id, "summary.md", overall_summary + "\n")
        await self.md_store.write_text(session_id, "memory.md", memory_md)
        assets_md, assets_summary = _extract_assets_markdown(memory_md, spec.inventory_seeds)
        await self.md_store.write_text(session_id, "assets.md", assets_md)
        await self.md_store.write_text(session_id, "assets_summary.txt", assets_summary + "\n")

        chars_dir = sdir / "characters"
        chars_dir.mkdir(parents=True, exist_ok=True)
        for old_file in list(chars_dir.iterdir()):
            if old_file.is_file():
                old_file.unlink(missing_ok=True)

        for ent in entities:
            if ent.canonical_name == spec.user_name:
                continue
            safe_stem = re.sub(r'[\\/:*?"<>|]+', "_", ent.canonical_name).strip()
            if not safe_stem:
                continue
            sc = json.loads(ent.static_card_json or "{}")
            ds = json.loads(ent.dynamic_state_json or "{}")
            aliases = json.loads(ent.aliases_json or "[]")
            lines = [f"# {ent.canonical_name}", "", "## 基本信息"]
            if aliases:
                lines.append(f"- 别名/称呼：{'、'.join(aliases)}")
            if sc.get("identity"):
                lines.append(f"- 身份与定位：{sc['identity']}")
            if sc.get("appearance"):
                lines.append(f"- 外貌气质：{sc['appearance']}")
            if sc.get("personality"):
                lines.append(f"- 性格特点：{sc['personality']}")
            lines.extend(["", "## 近期动态"])
            if ds.get("location"):
                lines.append(f"- 所在位置：{ds['location']}")
            if ds.get("current_goal"):
                lines.append(f"- 关键动向：{ds['current_goal']}")
            if not ds.get("location") and not ds.get("current_goal"):
                lines.append("- 已纳入权威V3人物库")
            (chars_dir / f"{safe_stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

        if truncated and surviving_turns:
            records: list[ChatRecord] = []
            num = 0
            ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
            for t in surviving_turns:
                user_msg_type = "ooc" if t.msg_type == "ooc" else "ic"
                if t.user_raw:
                    num += 1
                    records.append(
                        ChatRecord(
                            number=num,
                            role="user",
                            content=t.user_raw,
                            timestamp=ts,
                            name=spec.user_name,
                            msg_type=user_msg_type,
                        )
                    )
                if t.assistant_raw:
                    num += 1
                    records.append(
                        ChatRecord(
                            number=num,
                            role="assistant",
                            content=t.assistant_raw,
                            timestamp=ts,
                            name=spec.title,
                            msg_type="ic",
                        )
                    )
            await self.md_store.write_text(session_id, "chat.md", render_chat_records(records))
            total_msgs = num
        else:
            existing_records = await self.md_store.load_chat(session_id)
            total_msgs = existing_records[-1].number if existing_records else len(surviving_turns) * 2

        await self.md_store.save_state(
            session_id,
            MemoryState(
                schema_version=2,
                last_memory_message=total_msgs,
                last_story_state_message=total_msgs,
                last_summary_message=total_msgs,
                last_episode_message=total_msgs,
                last_rag_message=total_msgs,
                last_character_message=total_msgs,
                last_assets_message=total_msgs,
                last_error="",
            ),
        )

    async def rebuild_many(
        self,
        engine: AsyncEngine,
        session_ids: Sequence[int] | None = None,
        *,
        dry_run: bool = False,
        sync_md: bool = True,
        db_path: str = "",
        backup_path: str = "",
    ) -> CanonicalRebuildReport:
        if session_ids:
            target_ids = sorted(set(session_ids))
        elif self.specs:
            target_ids = sorted(self.specs.keys())
        else:
            target_ids = sorted(
                int(child.name)
                for child in self.docs_dir.iterdir()
                if child.is_dir() and child.name.isdigit()
            ) if self.docs_dir.is_dir() else []
        report = CanonicalRebuildReport(
            started_at=dt.datetime.now(dt.timezone.utc).isoformat(),
            dry_run=dry_run,
            db_path=db_path,
            docs_dir=str(self.docs_dir),
            backup_path=backup_path,
        )
        for sid in target_ids:
            report.sessions.append(
                await self.rebuild_session(engine, sid, dry_run=dry_run, sync_md=sync_md)
            )
        return report


async def run_canonical_rebuild(
    *,
    db_path: Path,
    docs_dir: Path = Path("data/canonical_docs"),
    memory_base: Path = Path("data/memory"),
    specs_path: Path | None = None,
    session_ids: Sequence[int] | None = None,
    dry_run: bool = False,
    backup: bool = True,
    sync_md: bool = True,
) -> CanonicalRebuildReport:
    backup_str = ""
    if backup and not dry_run:
        backup_str = str(create_sqlite_backup(db_path))

    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path.resolve().as_posix()}", echo=False
    )
    try:
        if not dry_run:
            await migrate_database(engine)
        rebuilder = CanonicalStoryRebuilder(docs_dir=docs_dir, memory_base=memory_base, specs_path=specs_path)
        return await rebuilder.rebuild_many(
            engine,
            session_ids=session_ids,
            dry_run=dry_run,
            sync_md=sync_md,
            db_path=str(db_path),
            backup_path=backup_str,
        )
    finally:
        await engine.dispose()
