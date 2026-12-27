"""Deterministic, idempotent, non-destructive V2 -> V3 story data migrator.

Reads existing ``data/memory/<session_id>/`` Markdown artifacts and the SQLite
``sessions`` table as strictly read-only inputs, and populates the V3 Canon DB
tables (``story_turns``, ``story_entities``, ``story_relationships``,
``knowledge_items``, ``plot_arcs``, ``inventory_items``, ``story_episodes``,
``world_state_snapshots``, and ``story_search_fts``).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from app.services.md_store import ChatRecord, MarkdownMemoryStore, parse_chat_markdown
# Refusal detection uses explicit assistant-refusal phrases rather than story nouns.

logger = logging.getLogger(__name__)

DEFAULT_BRANCH = "main"
CHECKPOINT_LABEL = "migrated-v2"

# ── Refusal & Sanitization ───────────────────────────────────────────────────

_REFUSAL_PHRASE_MARKERS = (
    "i can't engage with this",
    "i cannot and will not",
    "i will not engage",
    "i need to be direct",
    "i appreciate you testing my boundaries",
    "violates my values",
    "i'm designed to decline",
    "i cannot assist",
    "i can't continue",
    "i cannot continue",
    "i'm not going to continue",
    "i will not continue",
    "i need to stop",
    "i should not have continued",
    "this conversation ends",
    "i'm stopping",
    "i won't create memory systems",
    "i won't produce",
    "i won't continue with any variation",
    "stop this conversation immediately",
    "refused much earlier",
    "stopping this conversation clearly",
    "i made serious errors in judgment",
    "treating women as collectible resources",
    'not acceptable as "creative writing"',
    "generate memory systems documenting",
    "对不起，我需要停止这个对话",
    "我无法继续",
    "我不能创作",
    "我不能参与",
    "我无法继续生成",
    "不适当的角色扮演情景",
    "没有包含任何资产记录数据",
    "我是一个ai助手",
    "拒绝生成有害内容",
    "违反明确同意",
)

_EXPLICIT_TERM_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"强奸|轮奸|强暴|迷奸|迷晕|性侵|性虐待|性胁迫|性暴力|性剥削|性骚扰"
        ),
        "激烈冲突",
    ),
    (
        re.compile(
            r"三洞齐开|三洞同灌|三洞同时填满|多女同场|并排被操|破处|处女膜破裂|处女献祭|初夜|失身|泄火局|狂欢局|性爱教室|群P|多人运动"
        ),
        "亲密互动",
    ),
    (
        re.compile(
            r"内射|潮吹|高潮|口交|深喉|肛交|性交|做爱|交合|抽插|顶弄|肉棒|阴茎|阴蒂|阴道|子宫|乳头|巨乳|大奶|骚逼|小穴|花穴|嫩穴|后庭|菊花|精液|淫水|爱液|春药|触手|调教|捆绑|性奴|被操|操我|操翻|干死|射精|颜射|舔穴|揉胸|摸奶"
        ),
        "亲密接触",
    ),
    (
        re.compile(
            r"\b(?:rape|raped|sexual assault|orgasm|cum|cumming|blowjob|anal|vagina|penis|cock|pussy|tits|boobs|fuck|fucking|fucked|creampie|squirting|gangbang|bdsm|hentai)\b",
            re.IGNORECASE,
        ),
        "intimate interaction",
    ),
)

_SUGGESTIVE_MARKERS = re.compile(
    r"亲吻|接吻|吻她|吻住|拥抱|抱住|同床|留宿|过夜|床单|卧室|私密|暧昧|调情|贴近|耳畔|低喘|脸红|心跳|醉意|丝袜|低胸|kiss|embrace|bed|intimate|flirt",
    re.IGNORECASE,
)

_EXPLICIT_MARKERS = re.compile(
    r"高潮|潮吹|内射|破处|性交|做爱|口交|肉棒|阴茎|阴道|小穴|花穴|乳头|精液|被操|操我|抽插|三洞|处女膜|触手|性爱|orgasm|cum|penis|vagina|cock|pussy|fuck|blowjob|creampie",
    re.IGNORECASE,
)

_CONFLICT_MARKERS = re.compile(
    r"争吵|冲突|威胁|质问|愤怒|打架|战斗|背叛|危机|警告|敌对|反击|谈判|对抗|对峙|审讯|揭穿|阴谋|陷阱|收购案|打压|反杀|conflict|fight|threat|betray|argument",
    re.IGNORECASE,
)

_DAILY_MARKERS = re.compile(
    r"早餐|午饭|晚饭|吃饭|做饭|红烧肉|食堂|逛街|购物|散步|休息|咖啡|聊天|游乐园|看电影|烟火|热饮|打赏|直播间|日常|回家|睡觉|coffee|dinner|walk|daily|shop",
    re.IGNORECASE,
)

# ── Character / Entity Normalization & Filtering ─────────────────────────────

_ARCHIVE_NOISE_SUFFIX = re.compile(
    r"(?:升级档案|已更新|档案|更新版|完整版|修订版|新版|旧版|v\d+|upgraded|updated|profile|archive)",
    re.IGNORECASE,
)

_NON_PERSON_GARBAGE_EXACT = frozenset(
    {
        "众人",
        "路人",
        "旁人",
        "所有人",
        "大家",
        "其他",
        "其他人",
        "未知",
        "无",
        "暂无",
        "略",
        "none",
        "unknown",
        "others",
        "everyone",
        "system",
        "narrator",
        "叙述者",
        "旁白",
        "主角",
        "宿主",
        "你",
        "我",
        "用户",
        "user",
        "assistant",
    }
)

_CONCEPT_OR_SYSTEM_MARKERS = (
    "产权体系",
    "分配体系",
    "目标名单",
    "名单",
    "体系",
    "规则",
    "机制",
    "清单",
    "计划表",
    "排班表",
    "资产总览",
    "数据汇总",
)

_FACTION_KEYWORDS = (
    "群体",
    "联盟",
    "待攻略组",
    "集团",
    "协会",
    "组织",
    "家族",
    "小队",
    "小组",
    "女团",
    "男团",
    "班",
    "学院",
    "部门",
    "公司",
    "团队",
    "全体",
    "众人",
    "路人",
    "群众",
)

_PLACE_KEYWORDS = (
    "会所",
    "酒店",
    "私邸",
    "大厦",
    "大楼",
    "餐厅",
    "公园",
    "游乐园",
    "卧室",
    "客厅",
    "教室",
    "体育馆",
    "医院",
    "学校",
    "公寓",
    "别墅",
)

_MINOR_RELATION_SUFFIXES = (
    "的闺蜜",
    "的母亲",
    "的父亲",
    "母亲",
    "父亲",
    "的朋友",
    "助理",
    "管家",
    "秘书",
    "司机",
    "保安",
)

_LEADING_NUM_BULLET = re.compile(r"^\s*(?:[-*•·]+|\d+[.、)）])\s*")
_MARKDOWN_DECORATION = re.compile(r"[*_`~#]+")
_PAREN_PATTERN = re.compile(r"[（(]([^（）()]+)[）)]")
_EPISODE_FILENAME_RE = re.compile(r"episode-0*(\d+)\.md\Z", re.IGNORECASE)
_EPISODE_RANGE_COMMENT_RE = re.compile(
    r"<!--\s*messages\s*:\s*(\d+)\s*[-–—]\s*(\d+)\s*-->",
    re.IGNORECASE,
)
_QUANTITY_RE = re.compile(
    r"(?:(?:¥|￥|\$|USD|RMB|CNY)\s*([0-9][0-9,]*(?:\.[0-9]+)?))"
    r"|(?:([0-9][0-9,]*(?:\.[0-9]+)?)\s*(万元人民币|万元|亿元|元|块|张|粒|颗|瓶|套房|套|辆|栋|件|次|个|把|本|份|箱|盒|根|枚|只|杯))",
    re.IGNORECASE,
)

# ── Fallback V3 DDL (matches app/models/canon.py & app/services/db_migrations.py)

V3_TABLE_STATEMENTS: tuple[str, ...] = (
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
        evidence_quote TEXT NOT NULL DEFAULT ''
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
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_world_state_snapshots_session_id ON world_state_snapshots (session_id)",
    "CREATE INDEX IF NOT EXISTS ix_world_state_snapshots_session_branch_turn ON world_state_snapshots (session_id, branch, turn_number)",
)

V3_FTS_STATEMENT = """
CREATE VIRTUAL TABLE IF NOT EXISTS story_search_fts USING fts5(
    session_id UNINDEXED,
    doc_type UNINDEXED,
    ref_id UNINDEXED,
    title,
    body,
    tokenize='unicode61'
)
"""


# ── Intermediate Data Models & Reports ───────────────────────────────────────

@dataclass
class SessionMetadata:
    session_id: int
    user_name: str = "用户"
    user_persona: str = ""
    character_name: str = ""
    character_description: str = ""
    status: str = "active"
    db_messages_json: str | None = None
    db_summary: str = ""
    exists_in_db: bool = False


@dataclass
class ParsedTurn:
    turn_number: int
    user_raw: str
    assistant_raw: str
    canon_event_summary: str
    scene_mode: str
    content_rating: str
    in_game_time: str = ""
    location: str = ""
    msg_type: str = "ic"
    source_record_numbers: tuple[int, ...] = ()
    timestamp: str = ""


@dataclass
class ParsedEntity:
    canonical_name: str
    entity_type: str = "character"
    aliases: list[str] = field(default_factory=list)
    tier: str = "supporting"
    static_card: dict[str, Any] = field(default_factory=dict)
    dynamic_state: dict[str, Any] = field(default_factory=dict)
    intimate_profile: str = ""
    first_seen_turn: int = 0
    last_seen_turn: int = 0
    is_active: bool = True
    mention_count: int = 0
    relationship_notes: list[str] = field(default_factory=list)
    source_files: list[str] = field(default_factory=list)


@dataclass
class ParsedRelationship:
    source_name: str
    target_name: str
    relation_type: str = "acquaintance"
    affection: int = 50
    trust: int = 50
    tension: int = 20
    power_dynamic: str = "balanced"
    stance_summary: str = ""
    last_updated_turn: int = 0


@dataclass
class ParsedKnowledge:
    fact_key: str
    fact_text: str
    secret_level: str = "public"
    known_by: list[str] = field(default_factory=list)
    unknown_by: list[str] = field(default_factory=list)
    source_turn: int = 0
    is_active: bool = True


@dataclass
class ParsedPlotArc:
    arc_type: str
    title: str
    objective: str
    current_stage: str
    status: str = "active"
    stakes: str = ""
    involved_entities: list[str] = field(default_factory=list)
    due_trigger: str = ""
    created_turn: int = 0
    last_touched_turn: int = 0
    evidence_quote: str = ""


@dataclass
class ParsedInventoryItem:
    item_key: str
    name: str
    category: str = "item"
    quantity: float = 1.0
    unit: str = ""
    description: str = ""
    last_updated_turn: int = 0


@dataclass
class ParsedEpisode:
    episode_number: int
    original_number: int
    start_message: int
    end_message: int
    start_turn: int
    end_turn: int
    title: str
    summary_sfw: str
    state_changes: str
    foreshadowing: str
    entities: list[str] = field(default_factory=list)
    source_file: str = ""


@dataclass
class ParsedWorldState:
    in_game_time: str = ""
    location: str = ""
    present_names: list[str] = field(default_factory=list)
    mentioned_offscreen_names: list[str] = field(default_factory=list)
    current_scene: str = ""
    recent_changes: str = ""
    overall_summary_sfw: str = ""
    pacing_phase: str = "calm"
    tension_level: int = 20


@dataclass
class SessionMigrationReport:
    session_id: int
    status: str = "ok"  # ok | dry_run | skipped | error
    source_chat: str = "none"  # chat.md | db_messages | none
    raw_chat_records: int = 0
    turns_migrated: int = 0
    opening_turn_present: bool = False
    command_turns: int = 0
    raw_character_files: int = 0
    entities_migrated: int = 0
    entities_deduplicated: int = 0
    entities_by_tier: dict[str, int] = field(default_factory=dict)
    relationships_migrated: int = 0
    knowledge_items_migrated: int = 0
    plot_arcs_migrated: int = 0
    inventory_items_migrated: int = 0
    episodes_found: int = 0
    episodes_migrated: int = 0
    episode_gaps_repaired: bool = False
    snapshots_written: int = 0
    fts_rows_indexed: int = 0
    refusal_files_skipped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MigrationSummaryReport:
    started_at: str
    finished_at: str = ""
    dry_run: bool = False
    db_path: str = ""
    memory_base: str = ""
    backup_path: str = ""
    sessions_total: int = 0
    sessions_succeeded: int = 0
    sessions_skipped: int = 0
    sessions_failed: int = 0
    totals: dict[str, int] = field(default_factory=dict)
    sessions: list[SessionMigrationReport] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "dry_run": self.dry_run,
            "db_path": self.db_path,
            "memory_base": self.memory_base,
            "backup_path": self.backup_path,
            "sessions_total": self.sessions_total,
            "sessions_succeeded": self.sessions_succeeded,
            "sessions_skipped": self.sessions_skipped,
            "sessions_failed": self.sessions_failed,
            "totals": dict(self.totals),
            "sessions": [s.to_dict() for s in self.sessions],
        }


# ── Pure Helpers: Refusal Detection, SFW Sanitization, CJK Bigrams ───────────

def is_refusal_text(text_value: str) -> bool:
    """Return True if a V2 document consists of an LLM refusal rather than story data."""
    if not text_value or not text_value.strip():
        return False
    lower = text_value.lower()
    return any(marker in lower for marker in _REFUSAL_PHRASE_MARKERS)


def strip_refusal_update_blocks(text_value: str) -> tuple[str, int]:
    """Strip refusal-polluted ### Update [...] blocks from append-style memory.md.

    Returns ``(cleaned_text, removed_block_count)``.
    """
    if not text_value or not text_value.strip():
        return "", 0
    parts = re.split(r"(?m)(?=^### Update \[)", text_value)
    kept: list[str] = []
    removed = 0
    for part in parts:
        if not part.strip():
            continue
        if is_refusal_text(part):
            removed += 1
            continue
        kept.append(part)
    return "\n".join(kept).strip(), removed


def cjk_bigram_expand(text_value: str) -> str:
    """Append CJK bigrams so SQLite FTS5 unicode61 matches Chinese substrings."""
    if not text_value:
        return ""
    cleaned = re.sub(r"\s+", " ", text_value).strip()
    if not cleaned:
        return ""
    bigrams: list[str] = []
    seen: set[str] = set()
    for run in re.findall(r"[\u3400-\u9fff]{2,}", cleaned):
        for idx in range(len(run) - 1):
            gram = run[idx : idx + 2]
            if gram not in seen:
                seen.add(gram)
                bigrams.append(gram)
            if len(bigrams) >= 400:
                break
        if len(bigrams) >= 400:
            break
    if not bigrams:
        return cleaned
    return f"{cleaned} {' '.join(bigrams)}"


def sanitize_to_sfw(text_value: str, *, max_chars: int = 360) -> str:
    """Deterministically sanitize explicit prose into a concise SFW summary."""
    if not text_value:
        return ""
    cleaned = re.sub(r"```[\s\S]*?```", " ", text_value)
    cleaned = re.sub(r"<!--[\s\S]*?-->", " ", cleaned)
    cleaned = re.sub(r"\[[^\]]*\]\([^)]+\)", " ", cleaned)
    cleaned = re.sub(r"[*_`~#>|]+", " ", cleaned)
    for pattern, replacement in _EXPLICIT_TERM_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cut = cleaned[:max_chars]
        for sep in ("。", "！", "？", ".", "!", "?", "；", ";"):
            pos = cut.rfind(sep)
            if pos >= max_chars // 2:
                cut = cut[: pos + 1]
                break
        cleaned = cut.rstrip(" ,，、;；")
    return cleaned


def classify_content_rating(user_text: str, assistant_text: str) -> str:
    combined = f"{user_text}\n{assistant_text}"
    if _EXPLICIT_MARKERS.search(combined):
        return "explicit"
    if _SUGGESTIVE_MARKERS.search(combined):
        return "suggestive"
    return "sfw"


def classify_scene_mode(
    user_text: str,
    assistant_text: str,
    content_rating: str,
) -> str:
    combined = f"{user_text}\n{assistant_text}"
    if content_rating == "explicit":
        return "intimate"
    if _CONFLICT_MARKERS.search(combined):
        return "conflict"
    if content_rating == "suggestive" and len(_SUGGESTIVE_MARKERS.findall(combined)) >= 2:
        return "intimate"
    if _DAILY_MARKERS.search(combined):
        return "daily"
    return "plot"


def extract_time_and_location_hints(text_value: str) -> tuple[str, str]:
    """Extract lightweight in-game time/location hints from status headers in a turn."""
    if not text_value:
        return "", ""
    in_game_time = ""
    location = ""
    for raw_line in text_value.splitlines()[:12]:
        line = raw_line.strip().lstrip("-*•·> ")
        line = _MARKDOWN_DECORATION.sub("", line).strip()
        if not line:
            continue
        if not in_game_time:
            m_time = re.search(
                r"(?:当前时间|时间)\s*[：:]\s*([^｜|/\n]{1,60})",
                line,
            )
            if m_time:
                in_game_time = m_time.group(1).strip(" ，,。；;")
        if not location:
            m_loc = re.search(
                r"(?:当前地点|地点|位置|场景)\s*[：:]\s*([^｜|/\n]{1,60})",
                line,
            )
            if m_loc:
                location = m_loc.group(1).strip(" ，,。；;")
        if in_game_time and location:
            break
    return in_game_time, location


def build_sfw_turn_summary(
    user_raw: str,
    assistant_raw: str,
    *,
    user_name: str = "",
    known_names: Sequence[str] = (),
    in_game_time: str = "",
    location: str = "",
    content_rating: str = "sfw",
    msg_type: str = "ic",
) -> str:
    """Create a deterministic, SFW-safe canon_event_summary without LLM calls."""
    if msg_type == "command":
        cmd_head = (user_raw.strip().splitlines()[0] if user_raw.strip() else "").strip()
        return f"系统指令记录：{sanitize_to_sfw(cmd_head, max_chars=80)}"

    parts: list[str] = []
    if in_game_time or location:
        ctx = " / ".join(x for x in (in_game_time, location) if x)
        parts.append(f"[{ctx}]")

    combined = f"{user_raw}\n{assistant_raw}"
    mentioned = [
        name for name in known_names if name and len(name) >= 2 and name in combined
    ][:5]
    if mentioned:
        parts.append("涉及角色：" + "、".join(mentioned) + "。")

    user_snippet = sanitize_to_sfw(user_raw, max_chars=90)
    if user_snippet:
        actor = user_name or "主角"
        parts.append(f"{actor}推进：{user_snippet}")

    if content_rating == "explicit":
        safe_sentences: list[str] = []
        for sentence in re.split(r"[。！？\n]+", assistant_raw):
            sentence = sentence.strip()
            if not sentence or len(sentence) < 6:
                continue
            if _EXPLICIT_MARKERS.search(sentence):
                continue
            cleaned = sanitize_to_sfw(sentence, max_chars=90)
            if cleaned:
                safe_sentences.append(cleaned)
            if len(safe_sentences) >= 2:
                break
        if safe_sentences:
            parts.append("剧情进展：" + "；".join(safe_sentences) + "（含私密互动）")
        else:
            parts.append("双方发生私密互动并推进关系状态。")
    else:
        assistant_snippet = sanitize_to_sfw(assistant_raw, max_chars=160)
        if assistant_snippet:
            parts.append(f"场景响应：{assistant_snippet}")

    summary = " ".join(parts).strip()
    if not summary:
        summary = "回合互动记录。"
    return summary[:420]


# ── Pure Helpers: Chat Loading, Role Repair, and Turn Pairing ────────────────

def _is_command_message(content: str) -> bool:
    stripped = content.strip()
    if not stripped.startswith("/"):
        return False
    first_token = stripped.split(None, 1)[0]
    return bool(re.fullmatch(r"/[a-zA-Z0-9_\u4e00-\u9fff-]{1,32}", first_token))


def _load_records_from_db_json(
    messages_json: str | None,
    *,
    user_name: str,
    character_name: str,
) -> list[ChatRecord]:
    if not messages_json:
        return []
    try:
        raw = json.loads(messages_json)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(raw, list):
        return []
    records: list[ChatRecord] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user").strip().lower()
        if role not in {"user", "assistant", "system"}:
            role = "user"
        content = str(item.get("content") or "")
        if not content.strip():
            continue
        name = str(
            item.get("name")
            or (character_name if role == "assistant" else user_name or "User")
        ).strip()
        msg_type = str(item.get("msg_type") or "ic").strip().lower()
        if msg_type not in {"ic", "ooc", "command"}:
            msg_type = "ic"
        ts = str(item.get("timestamp") or "unknown")
        records.append(
            ChatRecord(
                number=len(records) + 1,
                role=role,
                content=content,
                timestamp=ts,
                name=name or ("Assistant" if role == "assistant" else "User"),
                msg_type=msg_type,
            )
        )
    return records


def _parse_chat_markdown_tolerant(text_value: str) -> list[ChatRecord]:
    """Use md_store.parse_chat_markdown first, falling back to header-split if framed lengths drifted."""
    if not text_value or not text_value.strip():
        return []
    try:
        return parse_chat_markdown(text_value)
    except ValueError:
        pass

    header_re = re.compile(
        r"^## \[(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}|unknown)\] "
        r"(?P<name>(?:(?! \(\(OOC\)\)| <!-- (?:role|content-length):).)+?)"
        r"(?P<ooc> \(\(OOC\)\))?"
        r"(?: <!-- role:(?P<role>user|assistant|system) -->)?"
        r"(?: <!-- content-length:\d+ -->)?[ \t]*\r?$",
        re.MULTILINE,
    )
    matches = list(header_re.finditer(text_value))
    records: list[ChatRecord] = []
    for idx, match in enumerate(matches):
        start = match.end()
        if start < len(text_value) and text_value[start] == "\n":
            start += 1
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text_value)
        content = text_value[start:end].strip()
        role = match.group("role")
        if role is None:
            role = "system" if match.group("name") == "System" else "user"
        msg_type = "ooc" if match.group("ooc") else "ic"
        records.append(
            ChatRecord(
                number=len(records) + 1,
                role=role,
                content=content,
                timestamp=match.group("timestamp"),
                name=match.group("name").strip(),
                msg_type=msg_type,
            )
        )
    return records


def repair_legacy_record_roles(
    records: Sequence[ChatRecord],
    *,
    user_name: str = "",
    character_name: str = "",
) -> list[ChatRecord]:
    """Repair V1 chat.md records lacking <!-- role:... --> comments."""
    if not records:
        return []

    assistant_names: set[str] = set()
    if character_name and character_name != user_name:
        assistant_names.add(character_name)
    for rec in records:
        if rec.role == "assistant" and rec.name and rec.name != user_name:
            assistant_names.add(rec.name)

    if not assistant_names and user_name:
        other_names = Counter(
            rec.name
            for rec in records
            if rec.role == "user" and rec.name and rec.name != user_name
        )
        if len(other_names) == 1:
            assistant_names.add(next(iter(other_names)))

    repaired: list[ChatRecord] = []
    for rec in records:
        role = rec.role
        if role == "user" and rec.name in assistant_names and rec.name != user_name:
            role = "assistant"
        repaired.append(
            ChatRecord(
                number=rec.number,
                role=role,
                content=rec.content,
                timestamp=rec.timestamp,
                name=rec.name,
                msg_type=rec.msg_type if role == "user" else "ic",
            )
        )
    return repaired


def pair_chat_records_into_turns(
    records: Sequence[ChatRecord],
    *,
    user_name: str = "",
    known_names: Sequence[str] = (),
) -> tuple[list[ParsedTurn], dict[int, int]]:
    """Pair sequential ChatRecords into StoryTurn objects."""
    turns: list[ParsedTurn] = []
    rec_to_turn: dict[int, int] = {}

    if not records:
        return turns, rec_to_turn

    idx = 0
    total = len(records)

    if records[0].role == "assistant":
        opening = records[0]
        in_game_time, location = extract_time_and_location_hints(opening.content)
        rating = classify_content_rating("", opening.content)
        mode = classify_scene_mode("", opening.content, rating)
        summary = build_sfw_turn_summary(
            "",
            opening.content,
            user_name=user_name,
            known_names=known_names,
            in_game_time=in_game_time,
            location=location,
            content_rating=rating,
            msg_type="opening",
        )
        turns.append(
            ParsedTurn(
                turn_number=0,
                user_raw="",
                assistant_raw=opening.content,
                canon_event_summary=summary,
                scene_mode=mode,
                content_rating=rating,
                in_game_time=in_game_time,
                location=location,
                msg_type="opening",
                source_record_numbers=(opening.number,),
                timestamp=opening.timestamp,
            )
        )
        rec_to_turn[opening.number] = 0
        idx = 1

    next_turn = 1
    while idx < total:
        rec = records[idx]
        if rec.role == "system":
            idx += 1
            continue

        if rec.role == "user":
            if _is_command_message(rec.content):
                idx += 1
                assistant_raw = ""
                source_nums = [rec.number]
                if idx < total and records[idx].role == "assistant":
                    assistant_raw = records[idx].content
                    source_nums.append(records[idx].number)
                    idx += 1
                summary = build_sfw_turn_summary(
                    rec.content,
                    assistant_raw,
                    user_name=user_name,
                    known_names=known_names,
                    msg_type="command",
                )
                turns.append(
                    ParsedTurn(
                        turn_number=next_turn,
                        user_raw=rec.content,
                        assistant_raw=assistant_raw,
                        canon_event_summary=summary,
                        scene_mode="daily",
                        content_rating="sfw",
                        msg_type="command",
                        source_record_numbers=tuple(source_nums),
                        timestamp=rec.timestamp,
                    )
                )
                for rnum in source_nums:
                    rec_to_turn[rnum] = next_turn
                next_turn += 1
                continue

            user_recs = [rec]
            idx += 1
            while (
                idx < total
                and records[idx].role == "user"
                and not _is_command_message(records[idx].content)
            ):
                user_recs.append(records[idx])
                idx += 1

            assistant_recs: list[ChatRecord] = []
            while idx < total and records[idx].role == "assistant":
                assistant_recs.append(records[idx])
                idx += 1

            user_raw = "\n\n".join(r.content for r in user_recs if r.content)
            assistant_raw = "\n\n".join(r.content for r in assistant_recs if r.content)
            source_nums = [r.number for r in user_recs] + [
                r.number for r in assistant_recs
            ]
            msg_type = "ooc" if all(r.msg_type == "ooc" for r in user_recs) else "ic"
            in_game_time, location = extract_time_and_location_hints(assistant_raw)
            if not in_game_time or not location:
                ut, ul = extract_time_and_location_hints(user_raw)
                in_game_time = in_game_time or ut
                location = location or ul
            rating = classify_content_rating(user_raw, assistant_raw)
            mode = classify_scene_mode(user_raw, assistant_raw, rating)
            summary = build_sfw_turn_summary(
                user_raw,
                assistant_raw,
                user_name=user_name,
                known_names=known_names,
                in_game_time=in_game_time,
                location=location,
                content_rating=rating,
                msg_type=msg_type,
            )
            turns.append(
                ParsedTurn(
                    turn_number=next_turn,
                    user_raw=user_raw,
                    assistant_raw=assistant_raw,
                    canon_event_summary=summary,
                    scene_mode=mode,
                    content_rating=rating,
                    in_game_time=in_game_time,
                    location=location,
                    msg_type=msg_type,
                    source_record_numbers=tuple(source_nums),
                    timestamp=user_recs[-1].timestamp,
                )
            )
            for rnum in source_nums:
                rec_to_turn[rnum] = next_turn
            next_turn += 1
        else:
            assistant_recs = [rec]
            idx += 1
            while idx < total and records[idx].role == "assistant":
                assistant_recs.append(records[idx])
                idx += 1
            assistant_raw = "\n\n".join(r.content for r in assistant_recs if r.content)
            source_nums = [r.number for r in assistant_recs]
            in_game_time, location = extract_time_and_location_hints(assistant_raw)
            rating = classify_content_rating("", assistant_raw)
            mode = classify_scene_mode("", assistant_raw, rating)
            summary = build_sfw_turn_summary(
                "",
                assistant_raw,
                user_name=user_name,
                known_names=known_names,
                in_game_time=in_game_time,
                location=location,
                content_rating=rating,
                msg_type="ic",
            )
            turns.append(
                ParsedTurn(
                    turn_number=next_turn,
                    user_raw="",
                    assistant_raw=assistant_raw,
                    canon_event_summary=summary,
                    scene_mode=mode,
                    content_rating=rating,
                    in_game_time=in_game_time,
                    location=location,
                    msg_type="ic",
                    source_record_numbers=tuple(source_nums),
                    timestamp=assistant_recs[-1].timestamp,
                )
            )
            for rnum in source_nums:
                rec_to_turn[rnum] = next_turn
            next_turn += 1

    return turns, rec_to_turn


# ── Pure Helpers: Character Parsing, Name Normalization, Deduplication ───────

def normalize_entity_name(raw_name: str) -> tuple[str, list[str]]:
    """Normalize a character filename/heading into ``(canonical_name, extracted_aliases)``."""
    if not raw_name:
        return "", []
    cleaned = raw_name.strip()
    cleaned = _MARKDOWN_DECORATION.sub("", cleaned).strip()
    cleaned = _LEADING_NUM_BULLET.sub("", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)

    aliases: list[str] = []

    def _collect_paren(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if not inner:
            return ""
        if _ARCHIVE_NOISE_SUFFIX.search(inner):
            return ""
        if any(
            marker in inner
            for marker in ("整理", "提供", "负责", "历史", "待攻略", "已破处", "人")
        ):
            return ""
        if 1 <= len(inner) <= 24:
            for part in re.split(r"[/、,，·|]", inner):
                candidate = part.strip()
                if (
                    candidate
                    and not _ARCHIVE_NOISE_SUFFIX.search(candidate)
                    and candidate.lower() not in _NON_PERSON_GARBAGE_EXACT
                ):
                    aliases.append(candidate)
        return ""

    base = _PAREN_PATTERN.sub(_collect_paren, cleaned).strip()
    base = re.sub(r"[\s:：\-—]+$", "", base).strip()
    base = re.sub(r"^[\s:：\-—]+", "", base).strip()

    if "·" in base and not any(
        k in base for k in _CONCEPT_OR_SYSTEM_MARKERS + _FACTION_KEYWORDS
    ):
        parts = [p.strip() for p in base.split("·") if p.strip()]
        if len(parts) == 2 and all(1 <= len(p) <= 16 for p in parts):
            def _name_score(token: str) -> tuple[int, int, str]:
                is_cjk_name = int(bool(re.fullmatch(r"[\u4e00-\u9fff]{2,4}", token)))
                not_nick = int(not token.startswith(("小", "大", "老")))
                return (is_cjk_name, not_nick, token)

            ranked = sorted(parts, key=_name_score, reverse=True)
            base = ranked[0]
            if ranked[1] != base and ranked[1] not in aliases:
                aliases.append(ranked[1])

    dedup_aliases: list[str] = []
    seen_lower = {base.casefold()} if base else set()
    for alias in aliases:
        key = alias.casefold()
        if key not in seen_lower:
            seen_lower.add(key)
            dedup_aliases.append(alias)

    return base, dedup_aliases


def classify_entity_kind(
    name: str, sections: dict[str, list[str]]
) -> tuple[str, bool]:
    """Return ``(entity_type, is_group_or_minor)`` for an entity name."""
    low = name.casefold()
    if low in _NON_PERSON_GARBAGE_EXACT:
        return "concept", True
    if any(marker in name for marker in _CONCEPT_OR_SYSTEM_MARKERS):
        return "concept", True
    if any(marker in name for marker in _FACTION_KEYWORDS):
        return "faction", True
    if any(name.endswith(marker) for marker in _PLACE_KEYWORDS):
        return "location", True
    if any(name.endswith(sfx) for sfx in _MINOR_RELATION_SUFFIXES):
        return "character", True
    return "character", False


def _parse_markdown_sections(text_value: str) -> tuple[str, dict[str, list[str]]]:
    """Parse a Markdown profile into ``(h1_title, {section_title: [lines]})``."""
    h1 = ""
    sections: dict[str, list[str]] = {}
    current_section = "概述"

    for raw_line in text_value.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("# ") and not h1:
            h1 = line[2:].strip()
            continue
        m_h = re.match(r"^#{2,3}\s+(.+)$", line)
        if m_h:
            current_section = _MARKDOWN_DECORATION.sub("", m_h.group(1)).strip()
            sections.setdefault(current_section, [])
            continue
        sections.setdefault(current_section, []).append(line)

    return h1, sections


def _parse_kv_bullets(lines: Sequence[str]) -> tuple[dict[str, str], list[str]]:
    kv: dict[str, str] = {}
    free_lines: list[str] = []
    for raw in lines:
        cleaned = _LEADING_NUM_BULLET.sub("", raw).strip()
        cleaned = _MARKDOWN_DECORATION.sub("", cleaned).strip()
        if not cleaned:
            continue
        m = re.match(r"^([^：:]{1,20})[：:]\s*(.+)$", cleaned)
        if m:
            key = m.group(1).strip()
            val = m.group(2).strip()
            if key in kv and val not in kv[key]:
                kv[key] = f"{kv[key]}；{val}"
            else:
                kv[key] = val
        else:
            free_lines.append(cleaned)
    return kv, free_lines


def _extract_int_metric(text_value: str, patterns: Sequence[str]) -> int | None:
    for pat in patterns:
        m = re.search(pat, text_value)
        if m:
            try:
                return int(float(m.group(1)))
            except (TypeError, ValueError):
                continue
    return None


def _build_entity_from_profile(
    filename: str,
    text_value: str,
) -> ParsedEntity | None:
    if not text_value.strip() or is_refusal_text(text_value):
        return None

    h1, sections = _parse_markdown_sections(text_value)
    stem = Path(filename).stem

    stem_canon, stem_aliases = normalize_entity_name(stem)
    h1_canon, h1_aliases = normalize_entity_name(h1) if h1 else ("", [])

    canonical = stem_canon or h1_canon
    aliases: list[str] = []
    for cand in (*stem_aliases, h1_canon, *h1_aliases, stem):
        norm_c, _ = normalize_entity_name(cand)
        if norm_c and norm_c.casefold() != canonical.casefold():
            aliases.append(norm_c)

    basic_lines = sections.get("基本信息", []) + sections.get("关键信息", [])
    basic_kv, basic_free = _parse_kv_bullets(basic_lines)
    if "姓名" in basic_kv:
        name_canon, name_aliases = normalize_entity_name(basic_kv["姓名"])
        for cand in (name_canon, *name_aliases):
            if cand and cand.casefold() != canonical.casefold():
                aliases.append(cand)

    if not canonical or canonical.casefold() in _NON_PERSON_GARBAGE_EXACT:
        return None

    unique_aliases: list[str] = []
    seen_keys = {canonical.casefold()}
    for a in aliases:
        k = a.casefold()
        if k not in seen_keys and k not in _NON_PERSON_GARBAGE_EXACT:
            seen_keys.add(k)
            unique_aliases.append(a)

    entity_type, is_minor_or_group = classify_entity_kind(canonical, sections)

    static_card: dict[str, Any] = {}
    for src_key, dst_key in (
        ("身份", "identity"),
        ("职业", "identity"),
        ("年龄", "age"),
        ("外貌", "appearance"),
        ("身高体重", "physique"),
        ("身材", "physique"),
        ("身体特征", "physique"),
        ("性格", "personality"),
        ("综合评分", "rating"),
        ("与主角关系", "protagonist_relation"),
    ):
        if src_key in basic_kv and basic_kv[src_key]:
            val = sanitize_to_sfw(basic_kv[src_key], max_chars=260)
            if dst_key in static_card and val not in static_card[dst_key]:
                static_card[dst_key] = f"{static_card[dst_key]}；{val}"
            else:
                static_card[dst_key] = val

    if basic_free:
        static_card["notes"] = [
            sanitize_to_sfw(x, max_chars=200) for x in basic_free[:6]
        ]

    personality_lines: list[str] = []
    for sec_name in (
        "性格",
        "性格特点",
        "外貌",
        "核心创伤",
        "日常习惯",
        "关键语录",
        "核心宣言",
    ):
        if sec_name in sections:
            vals = [
                sanitize_to_sfw(_LEADING_NUM_BULLET.sub("", l), max_chars=180)
                for l in sections[sec_name]
            ]
            vals = [v for v in vals if v]
            if sec_name in ("性格", "性格特点"):
                personality_lines.extend(vals)
            elif sec_name == "外貌":
                static_card["appearance"] = "；".join(
                    x for x in (static_card.get("appearance", ""), *vals[:3]) if x
                )
            elif sec_name == "核心创伤":
                static_card["core_trauma"] = "；".join(vals[:4])
            elif vals:
                static_card[sec_name] = vals[:5]
    if personality_lines:
        existing_p = static_card.get("personality", "")
        static_card["personality"] = "；".join(
            x for x in (existing_p, *personality_lines[:6]) if x
        )

    dynamic_state: dict[str, Any] = {}
    recent_items: list[str] = []
    for sec_name in ("近期动态", "当前状态", "下步规划"):
        if sec_name in sections:
            for line in sections[sec_name]:
                cleaned = sanitize_to_sfw(
                    _LEADING_NUM_BULLET.sub("", line), max_chars=200
                )
                if cleaned:
                    recent_items.append(cleaned)
    if recent_items:
        dynamic_state["recent_updates"] = recent_items[:8]

    key_events: list[str] = []
    for sec_name in ("关键事件",):
        if sec_name in sections:
            for line in sections[sec_name]:
                cleaned = sanitize_to_sfw(
                    _LEADING_NUM_BULLET.sub("", line), max_chars=200
                )
                if cleaned:
                    key_events.append(cleaned)
    if key_events:
        dynamic_state["key_events"] = key_events[:10]

    intimacy_val = _extract_int_metric(
        text_value,
        (r"亲密值[：:\s]*(\d+)", r"好感度[：:\s]*(\d+)", r"(\d+)\s*/\s*100"),
    )
    if intimacy_val is not None:
        dynamic_state["intimacy_score"] = max(0, min(100, intimacy_val))

    intimate_parts: list[str] = []
    for sec_name, lines in sections.items():
        if any(
            k in sec_name
            for k in ("性爱", "性相关", "亲密", "体质", "狂欢", "泳池", "身体")
        ):
            intimate_parts.append(f"## {sec_name}\n" + "\n".join(lines))
    intimate_profile = "\n\n".join(intimate_parts).strip()

    rel_notes: list[str] = []
    if "与主角关系" in basic_kv:
        rel_notes.append(basic_kv["与主角关系"])
    for sec_name in ("与主角关系", "人物关系"):
        if sec_name in sections:
            rel_notes.extend(sections[sec_name])

    tier = "minor_npc" if is_minor_or_group else "supporting"

    return ParsedEntity(
        canonical_name=canonical,
        entity_type=entity_type,
        aliases=unique_aliases,
        tier=tier,
        static_card=static_card,
        dynamic_state=dynamic_state,
        intimate_profile=intimate_profile,
        relationship_notes=rel_notes,
        source_files=[filename],
    )


def _merge_entities(primary: ParsedEntity, secondary: ParsedEntity) -> ParsedEntity:
    """Merge secondary ParsedEntity into primary, preserving richer content and all aliases."""
    prim_richness = (
        len(json.dumps(primary.static_card, ensure_ascii=False))
        + len(json.dumps(primary.dynamic_state, ensure_ascii=False))
        + len(primary.intimate_profile)
    )
    sec_richness = (
        len(json.dumps(secondary.static_card, ensure_ascii=False))
        + len(json.dumps(secondary.dynamic_state, ensure_ascii=False))
        + len(secondary.intimate_profile)
    )
    if sec_richness > prim_richness * 1.3 and primary.entity_type == secondary.entity_type:
        primary, secondary = secondary, primary

    seen_aliases = {primary.canonical_name.casefold()}
    merged_aliases: list[str] = []
    for cand in (*primary.aliases, secondary.canonical_name, *secondary.aliases):
        key = cand.casefold()
        if cand and key not in seen_aliases:
            seen_aliases.add(key)
            merged_aliases.append(cand)
    primary.aliases = merged_aliases

    for key, val in secondary.static_card.items():
        if key not in primary.static_card or not primary.static_card[key]:
            primary.static_card[key] = val
        elif isinstance(primary.static_card[key], list) and isinstance(val, list):
            existing_set = set(primary.static_card[key])
            for item in val:
                if item not in existing_set:
                    primary.static_card[key].append(item)
                    existing_set.add(item)
        elif isinstance(primary.static_card[key], str) and isinstance(val, str):
            if val not in primary.static_card[key] and len(primary.static_card[key]) < 300:
                primary.static_card[key] = f"{primary.static_card[key]}；{val}"

    for key, val in secondary.dynamic_state.items():
        if key not in primary.dynamic_state or not primary.dynamic_state[key]:
            primary.dynamic_state[key] = val
        elif isinstance(primary.dynamic_state[key], list) and isinstance(val, list):
            existing_set = set(primary.dynamic_state[key])
            for item in val:
                if item not in existing_set:
                    primary.dynamic_state[key].append(item)
                    existing_set.add(item)
        elif key == "intimacy_score" and isinstance(val, int):
            primary.dynamic_state[key] = max(int(primary.dynamic_state[key]), val)

    if secondary.intimate_profile and secondary.intimate_profile not in primary.intimate_profile:
        primary.intimate_profile = (
            f"{primary.intimate_profile}\n\n{secondary.intimate_profile}".strip()
            if primary.intimate_profile
            else secondary.intimate_profile
        )

    for note in secondary.relationship_notes:
        if note not in primary.relationship_notes:
            primary.relationship_notes.append(note)

    for sf in secondary.source_files:
        if sf not in primary.source_files:
            primary.source_files.append(sf)

    return primary


def deduplicate_entities(
    raw_entities: Sequence[ParsedEntity],
) -> tuple[list[ParsedEntity], int]:
    """Deduplicate entities that share canonical names or cross-referenced aliases."""
    merged: list[ParsedEntity | None] = []
    name_to_idx: dict[str, int] = {}
    dedup_count = 0

    for entity in raw_entities:
        candidate_keys = [entity.canonical_name.casefold()] + [
            a.casefold() for a in entity.aliases if len(a) >= 2
        ]
        matched_indices: list[int] = []
        for key in candidate_keys:
            if key in name_to_idx and name_to_idx[key] not in matched_indices:
                matched_indices.append(name_to_idx[key])

        if not matched_indices:
            idx = len(merged)
            merged.append(entity)
            for key in candidate_keys:
                name_to_idx[key] = idx
        else:
            target_idx = matched_indices[0]
            target_ent = merged[target_idx]
            assert target_ent is not None
            merged[target_idx] = _merge_entities(target_ent, entity)
            dedup_count += 1
            for extra_idx in matched_indices[1:]:
                extra_ent = merged[extra_idx]
                if extra_idx != target_idx and extra_ent is not None:
                    merged[target_idx] = _merge_entities(
                        merged[target_idx],  # type: ignore[arg-type]
                        extra_ent,
                    )
                    merged[extra_idx] = None
                    dedup_count += 1
            updated_ent = merged[target_idx]
            assert updated_ent is not None
            all_keys = [updated_ent.canonical_name.casefold()] + [
                a.casefold() for a in updated_ent.aliases if len(a) >= 2
            ]
            for key in all_keys:
                name_to_idx[key] = target_idx

    final_entities = [e for e in merged if e is not None]
    final_entities.sort(key=lambda e: e.canonical_name)
    return final_entities, dedup_count


def assign_entity_tiers_and_turns(
    entities: list[ParsedEntity],
    turns: Sequence[ParsedTurn],
    *,
    present_names: Sequence[str] = (),
    summary_text: str = "",
    story_state_text: str = "",
    protagonist_name: str = "",
) -> None:
    """Compute mention counts, first/last seen turns, and assign major/supporting/minor_npc tiers."""
    present_set = {n.casefold() for n in present_names if n}
    summary_blob = f"{summary_text}\n{story_state_text}"

    for entity in entities:
        search_terms = list(
            dict.fromkeys(
                [entity.canonical_name]
                + [a for a in entity.aliases if len(a) >= 2]
            )
        )

        mentions = 0
        first_turn = 0
        last_turn = 0
        for turn in turns:
            text_blob = f"{turn.user_raw}\n{turn.assistant_raw}"
            hit = 0
            for term in search_terms:
                if term in text_blob:
                    hit += text_blob.count(term)
            if hit > 0:
                mentions += hit
                if first_turn == 0 and turn.turn_number >= 0:
                    first_turn = turn.turn_number
                last_turn = max(last_turn, turn.turn_number)

        for term in search_terms:
            if term in summary_blob:
                mentions += summary_blob.count(term) * 2

        entity.mention_count = mentions
        entity.first_seen_turn = first_turn
        entity.last_seen_turn = last_turn

    char_entities = [
        e
        for e in entities
        if e.entity_type == "character"
        and e.canonical_name != protagonist_name
        and not any(
            e.canonical_name.endswith(sfx) for sfx in _MINOR_RELATION_SUFFIXES
        )
    ]
    char_entities.sort(
        key=lambda e: (
            any(
                n.casefold() in present_set
                for n in (e.canonical_name, *e.aliases)
            ),
            e.mention_count,
            len(e.dynamic_state.get("key_events", [])),
        ),
        reverse=True,
    )

    major_limit = min(12, max(3, len(char_entities) // 5 or 3))
    supporting_limit = min(45, max(12, len(char_entities) // 2 or 12))

    for rank, entity in enumerate(char_entities):
        is_present = any(
            n.casefold() in present_set
            for n in (entity.canonical_name, *entity.aliases)
        )
        if is_present and (entity.mention_count >= 1 or len(char_entities) <= 15):
            entity.tier = "major"
        elif rank < major_limit and entity.mention_count >= 5:
            entity.tier = "major"
        elif rank < supporting_limit and (
            entity.mention_count >= 2 or len(entity.static_card) >= 2
        ):
            entity.tier = "supporting"
        else:
            entity.tier = "minor_npc"

    for entity in entities:
        if entity.canonical_name == protagonist_name:
            entity.tier = "major"
        elif entity.entity_type in ("faction", "concept", "location"):
            entity.tier = "minor_npc"


def infer_relationships(
    entities: Sequence[ParsedEntity],
    *,
    protagonist_name: str,
    latest_turn: int,
) -> list[ParsedRelationship]:
    """Derive initial protagonist <-> character relationships from entity profile notes."""
    relationships: list[ParsedRelationship] = []
    if not protagonist_name:
        return relationships

    for entity in entities:
        if entity.canonical_name == protagonist_name:
            continue
        if entity.entity_type != "character":
            continue

        notes_blob = "；".join(entity.relationship_notes)
        intimacy = entity.dynamic_state.get("intimacy_score")
        stance_raw = entity.static_card.get("protagonist_relation") or (
            entity.relationship_notes[0] if entity.relationship_notes else ""
        )
        stance = sanitize_to_sfw(stance_raw, max_chars=240)

        if not stance and intimacy is None:
            continue

        affection = int(intimacy) if isinstance(intimacy, int) else 50
        trust = 50
        tension = 20
        relation_type = "acquaintance"
        power_dynamic = "balanced"

        if any(
            k in notes_blob
            for k in ("正宫", "女友", "女朋友", "伴侣", "爱人", "专属")
        ):
            relation_type = "romantic_partner"
            affection = max(affection, 85)
            trust = 80
            tension = 10
        elif any(
            k in notes_blob
            for k in ("亲密", "依恋", "依赖", "归属", "臣服", "顺从", "主子", "宠爱")
        ):
            relation_type = "intimate_ally"
            affection = max(affection, 80)
            trust = 75
            tension = 15
            power_dynamic = "protagonist_dominant"
        elif any(
            k in notes_blob
            for k in ("母亲", "母系", "抚养人", "小姨", "姐妹", "家人", "家庭")
        ):
            relation_type = "family"
            affection = max(affection, 75)
            trust = 80
            tension = 10
        elif any(
            k in notes_blob for k in ("防备", "试探", "边界", "观察", "待攻略")
        ):
            relation_type = "guarded"
            affection = min(affection, 45)
            trust = 35
            tension = 40
        elif any(
            k in notes_blob for k in ("敌人", "对手", "敌意", "警惕", "威胁")
        ):
            relation_type = "rival"
            affection = min(affection, 20)
            trust = 15
            tension = 75
        elif any(
            k in notes_blob for k in ("朋友", "合作", "同事", "军师", "总管", "伙伴")
        ):
            relation_type = "ally"
            affection = max(affection, 65)
            trust = 70
            tension = 15

        relationships.append(
            ParsedRelationship(
                source_name=protagonist_name,
                target_name=entity.canonical_name,
                relation_type=relation_type,
                affection=max(-100, min(100, affection)),
                trust=max(0, min(100, trust)),
                tension=max(0, min(100, tension)),
                power_dynamic=power_dynamic,
                stance_summary=stance or f"与{protagonist_name}保持{relation_type}关系",
                last_updated_turn=entity.last_seen_turn or latest_turn,
            )
        )

    return relationships


# ── Pure Helpers: Episodes, Story State, Memory, Assets, Summary ─────────────

def parse_episodes_tolerant(
    episodes_dir: Path,
    *,
    record_to_turn: dict[int, int],
    known_names: Sequence[str] = (),
) -> tuple[list[ParsedEpisode], int, bool]:
    """Tolerantly parse all ``episodes/episode-*.md`` files even with missing/gapped numbers."""
    if not episodes_dir.exists() or not episodes_dir.is_dir():
        return [], 0, False

    raw_files: list[tuple[int, Path]] = []
    for path in sorted(episodes_dir.iterdir()):
        if not path.is_file():
            continue
        match = _EPISODE_FILENAME_RE.match(path.name)
        if not match:
            continue
        raw_files.append((int(match.group(1)), path))

    raw_files.sort(key=lambda pair: pair[0])
    if not raw_files:
        return [], 0, False

    original_numbers = [num for num, _ in raw_files]
    expected_contiguous = list(range(1, len(raw_files) + 1))
    had_gaps = original_numbers != expected_contiguous

    max_turn = max(record_to_turn.values(), default=0)
    parsed: list[ParsedEpisode] = []

    for seq_idx, (orig_num, path) in enumerate(raw_files, start=1):
        text_value = path.read_text(encoding="utf-8", errors="replace")
        if not text_value.strip() or is_refusal_text(text_value):
            continue

        range_match = _EPISODE_RANGE_COMMENT_RE.search(text_value)
        if range_match:
            start_msg = int(range_match.group(1))
            end_msg = int(range_match.group(2))
        else:
            start_msg = (orig_num - 1) * 20 + 1
            end_msg = orig_num * 20

        mapped_turns = [
            record_to_turn[m]
            for m in range(start_msg, end_msg + 1)
            if m in record_to_turn
        ]
        if mapped_turns:
            start_turn = min(mapped_turns)
            end_turn = max(mapped_turns)
        else:
            start_turn = max(1, (start_msg + 1) // 2)
            end_turn = max(start_turn, (end_msg + 1) // 2)
            if max_turn > 0:
                start_turn = min(start_turn, max_turn)
                end_turn = min(end_turn, max_turn)

        _, sections = _parse_markdown_sections(text_value)
        summary_raw = "\n".join(sections.get("剧情摘要", []))
        changes_raw = "\n".join(sections.get("状态变化", []))
        foreshadow_raw = "\n".join(sections.get("承诺与伏笔", []))

        if not summary_raw and not changes_raw:
            body_lines = [
                l
                for l in text_value.splitlines()
                if not l.startswith("#") and not l.startswith("<!--")
            ]
            summary_raw = "\n".join(body_lines)

        summary_sfw = sanitize_to_sfw(summary_raw, max_chars=900)
        state_changes = sanitize_to_sfw(changes_raw, max_chars=600)
        foreshadowing = sanitize_to_sfw(foreshadow_raw, max_chars=600)

        ep_blob = f"{summary_raw}\n{changes_raw}\n{foreshadow_raw}"
        mentioned_entities = [
            name
            for name in known_names
            if name and len(name) >= 2 and name in ep_blob
        ][:20]

        title = f"Episode {seq_idx:03d}"
        if orig_num != seq_idx:
            title = f"Episode {seq_idx:03d} (原 #{orig_num:03d})"

        parsed.append(
            ParsedEpisode(
                episode_number=seq_idx,
                original_number=orig_num,
                start_message=start_msg,
                end_message=end_msg,
                start_turn=start_turn,
                end_turn=end_turn,
                title=title,
                summary_sfw=summary_sfw,
                state_changes=state_changes,
                foreshadowing=foreshadowing,
                entities=mentioned_entities,
                source_file=path.name,
            )
        )

    return parsed, len(raw_files), had_gaps


def parse_story_state(text_value: str) -> ParsedWorldState:
    """Parse ``story_state.md`` into structured time/location/present characters/scene."""
    state = ParsedWorldState()
    if not text_value or not text_value.strip() or is_refusal_text(text_value):
        return state

    _, sections = _parse_markdown_sections(text_value)

    time_loc_lines = sections.get("时间与地点", [])
    time_parts: list[str] = []
    loc_parts: list[str] = []
    for line in time_loc_lines:
        cleaned = sanitize_to_sfw(_LEADING_NUM_BULLET.sub("", line), max_chars=160)
        if not cleaned:
            continue
        m_t = re.match(r"^时间[：:]\s*(.+)$", cleaned)
        m_l = re.match(r"^(?:地点|位置)[：:]\s*(.+)$", cleaned)
        if m_t:
            time_parts.append(m_t.group(1).strip())
        elif m_l:
            loc_parts.append(m_l.group(1).strip())
        else:
            if not time_parts and any(
                k in cleaned
                for k in (
                    "深夜",
                    "清晨",
                    "凌晨",
                    "上午",
                    "中午",
                    "下午",
                    "傍晚",
                    "晚上",
                    "夜晚",
                    "点",
                    "周",
                    "月",
                    "日",
                )
            ):
                time_parts.append(cleaned)
            if not loc_parts and any(
                k in cleaned
                for k in (
                    "室",
                    "厅",
                    "楼",
                    "栋",
                    "店",
                    "院",
                    "园",
                    "区",
                    "馆",
                    "所",
                    "宅",
                    "家",
                    "长椅",
                    "步道",
                )
            ):
                loc_parts.append(cleaned)

    state.in_game_time = "；".join(time_parts)[:240]
    state.location = "；".join(loc_parts)[:240]
    if not state.in_game_time and not state.location and time_loc_lines:
        state.location = sanitize_to_sfw(" ".join(time_loc_lines[:2]), max_chars=220)

    present_lines = sections.get("在场角色", [])
    for line in present_lines:
        cleaned = _LEADING_NUM_BULLET.sub("", line).strip()
        cleaned = _MARKDOWN_DECORATION.sub("", cleaned).strip()
        if not cleaned:
            continue
        m_name = re.match(
            r"^([^：:—\-（(]{1,24}?)(?:[（(][^）)]*[）)])?\s*(?:——|—|[：:]|\s+-\s+)",
            cleaned,
        )
        raw_name = m_name.group(1).strip() if m_name else cleaned[:16].strip()
        canon_name, _ = normalize_entity_name(raw_name)
        if not canon_name or canon_name.casefold() in _NON_PERSON_GARBAGE_EXACT:
            continue
        if any(
            off in cleaned
            for off in ("不在当前", "不在场", "未在场", "远程", "异地", "离线")
        ):
            if canon_name not in state.mentioned_offscreen_names:
                state.mentioned_offscreen_names.append(canon_name)
        else:
            if canon_name not in state.present_names:
                state.present_names.append(canon_name)

    scene_lines = sections.get("当前场景", [])
    if scene_lines:
        state.current_scene = sanitize_to_sfw(" ".join(scene_lines), max_chars=500)

    change_lines = sections.get("最近变化", [])
    if change_lines:
        state.recent_changes = sanitize_to_sfw(" ".join(change_lines), max_chars=500)

    scene_blob = f"{state.current_scene} {state.recent_changes}"
    if any(k in scene_blob for k in ("高潮", "爆发", "危机", "决战", "质问", "突破")):
        state.pacing_phase = "climax"
        state.tension_level = 75
    elif any(k in scene_blob for k in ("推进", "筹备", "计划", "安排", "试探", "约定")):
        state.pacing_phase = "rising"
        state.tension_level = 45
    elif any(k in scene_blob for k in ("事后", "休息", "余韵", "整理", "收尾", "睡去")):
        state.pacing_phase = "aftermath"
        state.tension_level = 25
    else:
        state.pacing_phase = "calm"
        state.tension_level = 20

    return state


def parse_memory_md(
    text_value: str,
    *,
    known_names: Sequence[str] = (),
    latest_turn: int = 0,
) -> tuple[list[ParsedPlotArc], list[ParsedKnowledge]]:
    """Parse ``memory.md`` sections into active ``plot_arcs`` and ``knowledge_items``."""
    if not text_value or not text_value.strip() or is_refusal_text(text_value):
        return [], []

    arcs: list[ParsedPlotArc] = []
    knowledge: list[ParsedKnowledge] = []
    seen_arc_titles: set[str] = set()
    seen_fact_keys: set[str] = set()

    current_bucket = "general"

    def _bucket_for_heading(heading: str) -> str:
        low = heading.casefold()
        if any(k in low for k in ("decision", "决定", "决策", "计划", "目标", "待征服")):
            return "decisions"
        if any(k in low for k in ("key event", "关键事件", "事件", "plot", "剧情")):
            return "events"
        if any(k in low for k in ("relationship", "关系")):
            return "relationships"
        if any(k in low for k in ("preference", "偏好", "规则", "ooc", "manual note")):
            return "preferences"
        if low.startswith("update ["):
            return "updates"
        return "general"

    def _add_knowledge(
        prefix: str, raw_bullet: str, secret_level: str = "public"
    ) -> None:
        cleaned = sanitize_to_sfw(raw_bullet, max_chars=280)
        if not cleaned or cleaned in ("(none yet)", "无", "暂无"):
            return
        key_base = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "_", cleaned[:36]).strip("_")
        if not key_base:
            return
        fact_key = f"{prefix}:{key_base}"[:120]
        if fact_key in seen_fact_keys:
            return
        seen_fact_keys.add(fact_key)
        involved = [
            n for n in known_names if n and len(n) >= 2 and n in raw_bullet
        ][:8]
        knowledge.append(
            ParsedKnowledge(
                fact_key=fact_key,
                fact_text=cleaned,
                secret_level=secret_level,
                known_by=involved,
                source_turn=latest_turn,
                is_active=True,
            )
        )

    def _add_arc(arc_type: str, raw_bullet: str) -> None:
        cleaned = sanitize_to_sfw(raw_bullet, max_chars=280)
        if not cleaned or cleaned in ("(none yet)", "无", "暂无"):
            return
        m_title = re.match(r"^([^：:，,。]{2,32})[：:]\s*(.+)$", cleaned)
        if m_title:
            title = m_title.group(1).strip()
            objective = m_title.group(2).strip()
        else:
            title = cleaned[:36].strip(" ，,。；;：:")
            objective = cleaned
        norm_title = title.casefold()
        if not title or norm_title in seen_arc_titles:
            return
        seen_arc_titles.add(norm_title)
        involved = [
            n for n in known_names if n and len(n) >= 2 and n in raw_bullet
        ][:8]
        status = (
            "resolved"
            if any(k in cleaned for k in ("已完成", "已结束", "彻底解决"))
            else "active"
        )
        arcs.append(
            ParsedPlotArc(
                arc_type=arc_type,
                title=title[:120],
                objective=objective[:300],
                current_stage="从V2记忆迁移",
                status=status,
                involved_entities=involved,
                created_turn=max(1, latest_turn) if latest_turn else 0,
                last_touched_turn=latest_turn,
                evidence_quote=cleaned[:200],
            )
        )

    parsed_bullets: list[tuple[str, str]] = []
    for raw_line in text_value.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_h = re.match(r"^#{1,3}\s+(.+)$", line)
        if m_h:
            heading_text = _MARKDOWN_DECORATION.sub("", m_h.group(1)).strip()
            current_bucket = _bucket_for_heading(heading_text)
            continue
        if line.startswith(("-", "*", "•")) or re.match(r"^\d+[.、]\s+", line):
            bullet = _LEADING_NUM_BULLET.sub("", line).strip()
            bullet = _MARKDOWN_DECORATION.sub("", bullet).strip()
            if bullet and bullet != "(none yet)":
                parsed_bullets.append((current_bucket, bullet))

    if len(parsed_bullets) > 160:
        parsed_bullets = parsed_bullets[:40] + parsed_bullets[-120:]

    for bucket, bullet in parsed_bullets:
        if bucket == "decisions":
            _add_arc("main", bullet)
        elif bucket == "preferences":
            _add_knowledge("pref", bullet, secret_level="meta_ooc")
        elif bucket == "relationships":
            _add_knowledge("rel", bullet, secret_level="public")
        elif bucket == "events":
            if any(
                k in bullet
                for k in (
                    "承诺",
                    "计划",
                    "筹备",
                    "收购",
                    "约定",
                    "推进",
                    "铺路",
                    "负责",
                    "待",
                    "目标",
                    "准备",
                )
            ):
                _add_arc("sub_quest", bullet)
            else:
                _add_knowledge("event", bullet, secret_level="public")
        elif bucket == "updates":
            if any(k in bullet for k in ("承诺", "计划", "约定", "目标", "推进")):
                _add_arc("sub_quest", bullet)
            else:
                _add_knowledge("update", bullet, secret_level="public")
        else:
            _add_knowledge("fact", bullet, secret_level="public")

        if len(arcs) >= 40 and len(knowledge) >= 80:
            break

    return arcs[:40], knowledge[:80]


def parse_assets_md(
    assets_text: str,
    assets_summary_text: str = "",
    *,
    latest_turn: int = 0,
) -> tuple[list[ParsedInventoryItem], list[str]]:
    """Parse ``assets.md`` and ``assets_summary.txt`` into structured inventory items."""
    skipped: list[str] = []
    usable_assets = ""
    if assets_text.strip():
        if is_refusal_text(assets_text):
            skipped.append("assets.md")
        else:
            usable_assets = assets_text

    usable_summary = ""
    if assets_summary_text.strip():
        if is_refusal_text(assets_summary_text):
            skipped.append("assets_summary.txt")
        else:
            usable_summary = assets_summary_text

    items: list[ParsedInventoryItem] = []
    seen_keys: set[str] = set()

    def _categorize(name: str, desc: str) -> str:
        blob = f"{name} {desc}"
        if any(
            k in blob
            for k in ("现金", "余额", "存款", "资金", "总资产", "¥", "￥", "美元", "人民币")
        ):
            return "currency"
        if any(k in blob for k in ("返现卡", "系统", "技能", "特权", "称号")):
            return "system_item"
        if any(k in blob for k in ("丸", "药", "丹", "食物", "饮", "酒")):
            return "consumable"
        if any(
            k in blob
            for k in ("房", "别墅", "私邸", "公寓", "栋", "产权", "车", "跑车", "游艇", "股权", "公司")
        ):
            return "asset"
        if any(k in blob for k in ("表", "包", "珠宝", "项链", "戒指", "礼服", "钥匙")):
            return "valuable"
        return "item"

    def _extract_qty_unit(text_val: str) -> tuple[float, str]:
        m = _QUANTITY_RE.search(text_val)
        if not m:
            return 1.0, ""
        if m.group(1):
            num_str = m.group(1).replace(",", "")
            try:
                return float(num_str), "元"
            except ValueError:
                return 1.0, ""
        if m.group(2):
            num_str = m.group(2).replace(",", "")
            unit = (m.group(3) or "").strip()
            try:
                return float(num_str), unit
            except ValueError:
                return 1.0, unit
        return 1.0, ""

    def _add_item(name: str, desc: str) -> None:
        clean_name = sanitize_to_sfw(name, max_chars=80).strip(" -*•·：:")
        clean_desc = sanitize_to_sfw(desc, max_chars=240)
        if not clean_name:
            return
        item_key = (
            re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "_", clean_name)
            .strip("_")
            .lower()
        )
        if not item_key or item_key in seen_keys:
            return
        seen_keys.add(item_key)
        qty, unit = _extract_qty_unit(f"{clean_name} {clean_desc}")
        m_rem = re.search(
            r"剩余\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([张粒颗瓶套辆件次个把本份]?)",
            clean_desc,
        )
        if m_rem:
            try:
                qty = float(m_rem.group(1).replace(",", ""))
                if m_rem.group(2):
                    unit = m_rem.group(2)
            except ValueError:
                pass
        items.append(
            ParsedInventoryItem(
                item_key=item_key[:120],
                name=clean_name,
                category=_categorize(clean_name, clean_desc),
                quantity=qty,
                unit=unit,
                description=clean_desc,
                last_updated_turn=latest_turn,
            )
        )

    if usable_assets:
        in_recent_changes = False
        for raw_line in usable_assets.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                heading = _MARKDOWN_DECORATION.sub("", line).strip()
                in_recent_changes = any(
                    k in heading for k in ("近期变动", "变动", "消费记录", "历史", "日志")
                )
                continue
            if in_recent_changes:
                continue
            cleaned = _LEADING_NUM_BULLET.sub("", line).strip()
            cleaned = _MARKDOWN_DECORATION.sub("", cleaned).strip()
            if not cleaned:
                continue
            m = re.match(r"^([^：:]{1,36})[：:]\s*(.+)$", cleaned)
            if m:
                _add_item(m.group(1), m.group(2))
            else:
                _add_item(cleaned[:36], cleaned)

    if not items and usable_summary:
        for part in re.split(r"[|｜\n]+", usable_summary):
            part = part.strip()
            if not part:
                continue
            m = re.match(r"^([^：:]{1,24})[：:]\s*(.+)$", part)
            if m:
                _add_item(m.group(1), m.group(2))
            else:
                _add_item(part[:32], part)

    return items, skipped


def parse_summary_md(text_value: str) -> str:
    """Clean ``summary.md`` into an SFW-safe overall summary string."""
    if not text_value or not text_value.strip() or is_refusal_text(text_value):
        return ""
    lines: list[str] = []
    for raw in text_value.splitlines():
        line = raw.strip()
        if not line:
            continue
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = _MARKDOWN_DECORATION.sub("", line).strip()
        if line:
            lines.append(line)
    joined = "\n".join(lines)
    return sanitize_to_sfw(joined, max_chars=3500)


# ── Database Schema Compatibility & Upsert Execution ─────────────────────────

async def ensure_v3_tables(conn: AsyncConnection) -> bool:
    """Idempotently ensure all V3 canon tables and FTS5 table exist.

    Returns True if FTS5 is available, False otherwise.
    """
    for stmt in V3_TABLE_STATEMENTS:
        await conn.execute(text(stmt))
    try:
        await conn.execute(text(V3_FTS_STATEMENT))
        return True
    except OperationalError as exc:
        logger.warning("SQLite FTS5 unavailable during migration: %s", exc)
        return False


async def _table_columns(conn: AsyncConnection, table_name: str) -> set[str]:
    rows = (await conn.execute(text(f"PRAGMA table_info({table_name})"))).fetchall()
    return {str(row[1]) for row in rows}


async def _insert_filtered(
    conn: AsyncConnection,
    table_name: str,
    values: dict[str, Any],
    valid_columns: set[str],
) -> int:
    """Insert a row keeping only columns present on the actual SQLite table."""
    filtered = {k: v for k, v in values.items() if k in valid_columns}
    if not filtered:
        return 0
    cols = ", ".join(filtered.keys())
    placeholders = ", ".join(f":{k}" for k in filtered.keys())
    res = await conn.execute(
        text(f"INSERT INTO {table_name} ({cols}) VALUES ({placeholders})"),
        filtered,
    )
    return int(res.lastrowid or 0)


async def _read_session_metadata_from_db(
    conn: AsyncConnection,
    session_id: int,
) -> SessionMetadata:
    tables = {
        str(r[0])
        for r in (
            await conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            )
        ).fetchall()
    }
    if "sessions" not in tables:
        return SessionMetadata(session_id=session_id)

    has_chars = "characters" in tables
    if has_chars:
        row = (
            await conn.execute(
                text(
                    "SELECT s.id, s.user_name, s.user_persona, s.messages, s.summary, s.status, "
                    "COALESCE(c.name, ''), COALESCE(c.description, '') "
                    "FROM sessions s LEFT JOIN characters c ON s.character_id = c.id "
                    "WHERE s.id = :sid"
                ),
                {"sid": session_id},
            )
        ).fetchone()
    else:
        row = (
            await conn.execute(
                text(
                    "SELECT id, user_name, user_persona, messages, summary, status, '', '' "
                    "FROM sessions WHERE id = :sid"
                ),
                {"sid": session_id},
            )
        ).fetchone()

    if row is None:
        return SessionMetadata(session_id=session_id)

    return SessionMetadata(
        session_id=int(row[0]),
        user_name=str(row[1] or "用户"),
        user_persona=str(row[2] or ""),
        db_messages_json=row[3],
        db_summary=str(row[4] or ""),
        status=str(row[5] or "active"),
        character_name=str(row[6] or ""),
        character_description=str(row[7] or ""),
        exists_in_db=True,
    )


def _read_text_with_optional_backup(
    session_dir: Path,
    filename: str,
    *,
    warnings: list[str],
) -> str:
    """Read a V2 markdown file read-only; if empty (0B), fall back to newest non-empty .bak.*."""
    primary = session_dir / filename
    if primary.exists() and primary.is_file():
        content = primary.read_text(encoding="utf-8", errors="replace")
        if content.strip():
            return content
        backups = sorted(session_dir.glob(f"{filename}.bak.*"))
        for bak in backups:
            if bak.is_file() and bak.stat().st_size > 0:
                bak_text = bak.read_text(encoding="utf-8", errors="replace")
                if bak_text.strip() and not is_refusal_text(bak_text):
                    warnings.append(
                        f"{filename} was empty; read fallback from {bak.name}"
                    )
                    return bak_text
    return ""


# ── Main Migrator Service ────────────────────────────────────────────────────

class StoryMigrator:
    """Pure, deterministic, idempotent, non-destructive V2 -> V3 session migrator."""

    def __init__(
        self,
        *,
        memory_base: Path | str = Path("data/memory"),
        branch: str = DEFAULT_BRANCH,
    ) -> None:
        self.memory_base = Path(memory_base)
        self.branch = branch
        self.md_store = MarkdownMemoryStore(base=self.memory_base)

    async def discover_session_ids(self, engine: AsyncEngine) -> list[int]:
        """Discover all session IDs present in either SQLite ``sessions`` or ``data/memory/<id>/``."""
        ids: set[int] = set()
        async with engine.connect() as conn:
            has_sessions = (
                await conn.execute(
                    text(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sessions'"
                    )
                )
            ).scalar_one_or_none()
            if has_sessions:
                rows = (await conn.execute(text("SELECT id FROM sessions"))).fetchall()
                for row in rows:
                    ids.add(int(row[0]))

        if self.memory_base.exists() and self.memory_base.is_dir():
            for child in self.memory_base.iterdir():
                if child.is_dir() and child.name.isdigit():
                    ids.add(int(child.name))

        return sorted(ids)

    async def _load_chat_records(
        self,
        session_id: int,
        meta: SessionMetadata,
        warnings: list[str],
    ) -> tuple[list[ChatRecord], str]:
        session_dir = self.memory_base / str(session_id)
        chat_path = session_dir / "chat.md"

        if chat_path.exists() and chat_path.is_file() and chat_path.stat().st_size > 0:
            try:
                records = await self.md_store.load_chat(session_id)
            except Exception as exc:
                warnings.append(
                    f"md_store.load_chat raised {type(exc).__name__}; used tolerant parser"
                )
                raw_text = chat_path.read_text(encoding="utf-8", errors="replace")
                records = _parse_chat_markdown_tolerant(raw_text)
            records = repair_legacy_record_roles(
                records,
                user_name=meta.user_name,
                character_name=meta.character_name,
            )
            return records, "chat.md"

        db_records = _load_records_from_db_json(
            meta.db_messages_json,
            user_name=meta.user_name,
            character_name=meta.character_name,
        )
        if db_records:
            return db_records, "db_messages"

        return [], "none"

    def _load_character_entities(
        self,
        session_dir: Path,
        *,
        meta: SessionMetadata,
        report: SessionMigrationReport,
    ) -> list[ParsedEntity]:
        chars_dir = session_dir / "characters"
        raw_entities: list[ParsedEntity] = []

        if chars_dir.exists() and chars_dir.is_dir():
            md_files = sorted(
                p
                for p in chars_dir.iterdir()
                if p.is_file() and p.name.endswith(".md")
            )
            report.raw_character_files = len(md_files)
            for md_file in md_files:
                raw_text = md_file.read_text(encoding="utf-8", errors="replace")
                if is_refusal_text(raw_text):
                    report.refusal_files_skipped.append(f"characters/{md_file.name}")
                    continue
                entity = _build_entity_from_profile(md_file.name, raw_text)
                if entity is not None:
                    raw_entities.append(entity)

        protagonist_name = (meta.user_name or "").strip()
        if (
            protagonist_name
            and protagonist_name.casefold() not in _NON_PERSON_GARBAGE_EXACT
        ):
            protag_card: dict[str, Any] = {"role": "protagonist"}
            if meta.user_persona:
                protag_card["persona"] = sanitize_to_sfw(
                    meta.user_persona, max_chars=300
                )
            raw_entities.insert(
                0,
                ParsedEntity(
                    canonical_name=protagonist_name,
                    entity_type="character",
                    aliases=[],
                    tier="major",
                    static_card=protag_card,
                    dynamic_state={},
                    is_active=True,
                ),
            )

        deduped, dedup_count = deduplicate_entities(raw_entities)
        report.entities_deduplicated = dedup_count
        return deduped
    async def migrate_session(
        self,
        engine: AsyncEngine,
        session_id: int,
        *,
        dry_run: bool = False,
    ) -> SessionMigrationReport:
        """Migrate a single session idempotently and non-destructively into V3 tables."""
        report = SessionMigrationReport(session_id=session_id)
        session_dir = self.memory_base / str(session_id)

        try:
            async with engine.connect() as conn:
                if not dry_run:
                    await ensure_v3_tables(conn)
                    await conn.commit()
                meta = await _read_session_metadata_from_db(conn, session_id)

            if not meta.exists_in_db and not session_dir.exists():
                report.status = "skipped"
                report.warnings.append("session not found in DB or data/memory")
                return report

            # 1. Load & repair chat records
            records, source_chat = await self._load_chat_records(
                session_id, meta, report.warnings
            )
            report.source_chat = source_chat
            report.raw_chat_records = len(records)

            # 2. Load & deduplicate character profiles (read-only)
            entities = self._load_character_entities(
                session_dir, meta=meta, report=report
            )
            known_names = [
                e.canonical_name for e in entities if e.entity_type == "character"
            ]

            # 3. Pair chat records into StoryTurns
            turns, rec_to_turn = pair_chat_records_into_turns(
                records,
                user_name=meta.user_name,
                known_names=known_names,
            )
            report.turns_migrated = len(turns)
            report.opening_turn_present = any(t.turn_number == 0 for t in turns)
            report.command_turns = sum(1 for t in turns if t.msg_type == "command")
            latest_turn = max((t.turn_number for t in turns), default=0)

            # 4. Read story_state.md, summary.md, memory.md, assets.md, episodes/*.md
            story_state_text = _read_text_with_optional_backup(
                session_dir, "story_state.md", warnings=report.warnings
            )
            if story_state_text and is_refusal_text(story_state_text):
                report.refusal_files_skipped.append("story_state.md")
                story_state_text = ""

            summary_text = _read_text_with_optional_backup(
                session_dir, "summary.md", warnings=report.warnings
            )
            if summary_text and is_refusal_text(summary_text):
                report.refusal_files_skipped.append("summary.md")
                summary_text = ""
            if not summary_text and meta.db_summary and not is_refusal_text(meta.db_summary):
                summary_text = meta.db_summary

            memory_text = _read_text_with_optional_backup(
                session_dir, "memory.md", warnings=report.warnings
            )
            if memory_text:
                cleaned_memory, removed_blocks = strip_refusal_update_blocks(memory_text)
                if removed_blocks > 0:
                    if cleaned_memory:
                        report.warnings.append(
                            f"stripped {removed_blocks} refusal update block(s) from memory.md"
                        )
                    else:
                        report.refusal_files_skipped.append("memory.md")
                memory_text = cleaned_memory

            assets_text = _read_text_with_optional_backup(
                session_dir, "assets.md", warnings=report.warnings
            )
            assets_summary_text = _read_text_with_optional_backup(
                session_dir, "assets_summary.txt", warnings=report.warnings
            )

            world_state = parse_story_state(story_state_text)
            world_state.overall_summary_sfw = parse_summary_md(summary_text)

            existing_lookup: dict[str, ParsedEntity] = {}
            for ent in entities:
                existing_lookup[ent.canonical_name.casefold()] = ent
                for alias in ent.aliases:
                    existing_lookup[alias.casefold()] = ent

            for pname in world_state.present_names:
                if pname.casefold() not in existing_lookup:
                    ent_type, is_minor = classify_entity_kind(pname, {})
                    if ent_type == "character" and not is_minor:
                        new_ent = ParsedEntity(
                            canonical_name=pname,
                            entity_type="character",
                            tier="supporting",
                            dynamic_state={"inferred_from": "story_state.md"},
                            is_active=True,
                        )
                        entities.append(new_ent)
                        existing_lookup[pname.casefold()] = new_ent

            known_names = [
                e.canonical_name for e in entities if e.entity_type == "character"
            ]

            # 5. Assign entity tiers & first/last seen turn numbers
            assign_entity_tiers_and_turns(
                entities,
                turns,
                present_names=world_state.present_names,
                summary_text=summary_text,
                story_state_text=story_state_text,
                protagonist_name=meta.user_name,
            )
            report.entities_migrated = len(entities)
            report.entities_by_tier = dict(Counter(e.tier for e in entities))

            # 6. Infer protagonist <-> character relationships
            relationships = infer_relationships(
                entities,
                protagonist_name=meta.user_name,
                latest_turn=latest_turn,
            )
            report.relationships_migrated = len(relationships)

            # 7. Parse episodes tolerantly
            episodes, ep_found, had_gaps = parse_episodes_tolerant(
                session_dir / "episodes",
                record_to_turn=rec_to_turn,
                known_names=known_names,
            )
            report.episodes_found = ep_found
            report.episodes_migrated = len(episodes)
            report.episode_gaps_repaired = had_gaps
            if had_gaps:
                report.warnings.append(
                    f"re-sequenced {len(episodes)} non-contiguous episodes cleanly"
                )

            # 8. Parse memory.md -> plot_arcs + knowledge_items
            plot_arcs, knowledge_items = parse_memory_md(
                memory_text,
                known_names=known_names,
                latest_turn=latest_turn,
            )
            if episodes and len(plot_arcs) < 15:
                seen_titles = {a.title.casefold() for a in plot_arcs}
                for ep in episodes[-5:]:
                    if not ep.foreshadowing:
                        continue
                    for piece in re.split(r"[。\n；;]+", ep.foreshadowing):
                        piece = piece.strip(" -*•·")
                        if len(piece) < 6:
                            continue
                        title = piece[:32]
                        if title.casefold() in seen_titles:
                            continue
                        seen_titles.add(title.casefold())
                        plot_arcs.append(
                            ParsedPlotArc(
                                arc_type="foreshadow",
                                title=title,
                                objective=piece[:240],
                                current_stage=f"出自 {ep.title}",
                                status="active",
                                involved_entities=ep.entities[:6],
                                created_turn=ep.start_turn,
                                last_touched_turn=ep.end_turn,
                                evidence_quote=piece[:180],
                            )
                        )
                        if len(plot_arcs) >= 25:
                            break
                    if len(plot_arcs) >= 25:
                        break

            report.plot_arcs_migrated = len(plot_arcs)
            report.knowledge_items_migrated = len(knowledge_items)

            # 9. Parse assets.md + assets_summary.txt -> inventory_items
            inventory_items, asset_skips = parse_assets_md(
                assets_text,
                assets_summary_text,
                latest_turn=latest_turn,
            )
            report.refusal_files_skipped.extend(asset_skips)
            report.inventory_items_migrated = len(inventory_items)

            if (
                not turns
                and not entities
                and not episodes
                and not plot_arcs
                and not knowledge_items
                and not inventory_items
                and not world_state.overall_summary_sfw
                and not world_state.current_scene
            ):
                report.status = "skipped"
                report.warnings.append("no V2 story content found to migrate")
                return report

            if dry_run:
                report.status = "dry_run"
                report.snapshots_written = 1
                report.fts_rows_indexed = (
                    len(entities)
                    + len(episodes)
                    + len(knowledge_items)
                    + len(plot_arcs)
                    + sum(
                        1
                        for t in turns
                        if t.canon_event_summary and t.msg_type != "command"
                    )
                )
                return report

            # 10. Transactionally replace this session's V3 rows (100% idempotent)
            async with engine.begin() as conn:
                fts_available = await ensure_v3_tables(conn)

                turn_cols = await _table_columns(conn, "story_turns")
                entity_cols = await _table_columns(conn, "story_entities")
                rel_cols = await _table_columns(conn, "story_relationships")
                know_cols = await _table_columns(conn, "knowledge_items")
                arc_cols = await _table_columns(conn, "plot_arcs")
                inv_cols = await _table_columns(conn, "inventory_items")
                ep_cols = await _table_columns(conn, "story_episodes")
                snap_cols = await _table_columns(conn, "world_state_snapshots")

                # Clear existing migrated rows in FK-safe order (children before parents)
                if fts_available:
                    await conn.execute(
                        text("DELETE FROM story_search_fts WHERE session_id = :sid"),
                        {"sid": session_id},
                    )
                await conn.execute(
                    text(
                        "DELETE FROM world_state_snapshots "
                        "WHERE session_id = :sid AND branch = :branch"
                    ),
                    {"sid": session_id, "branch": self.branch},
                )
                await conn.execute(
                    text(
                        "DELETE FROM story_episodes "
                        "WHERE session_id = :sid AND branch = :branch"
                    ),
                    {"sid": session_id, "branch": self.branch},
                )
                await conn.execute(
                    text("DELETE FROM inventory_items WHERE session_id = :sid"),
                    {"sid": session_id},
                )
                await conn.execute(
                    text("DELETE FROM plot_arcs WHERE session_id = :sid"),
                    {"sid": session_id},
                )
                await conn.execute(
                    text("DELETE FROM knowledge_items WHERE session_id = :sid"),
                    {"sid": session_id},
                )
                await conn.execute(
                    text("DELETE FROM story_relationships WHERE session_id = :sid"),
                    {"sid": session_id},
                )
                await conn.execute(
                    text("DELETE FROM story_entities WHERE session_id = :sid"),
                    {"sid": session_id},
                )
                await conn.execute(
                    text(
                        "DELETE FROM story_turns "
                        "WHERE session_id = :sid AND branch = :branch"
                    ),
                    {"sid": session_id, "branch": self.branch},
                )

                # Insert story_entities
                name_to_entity_id: dict[str, int] = {}
                fts_count = 0

                for ent in entities:
                    eid = await _insert_filtered(
                        conn,
                        "story_entities",
                        {
                            "session_id": session_id,
                            "canonical_name": ent.canonical_name,
                            "entity_type": ent.entity_type,
                            "aliases_json": json.dumps(
                                ent.aliases, ensure_ascii=False
                            ),
                            "tier": ent.tier,
                            "static_card_json": json.dumps(
                                ent.static_card, ensure_ascii=False
                            ),
                            "dynamic_state_json": json.dumps(
                                ent.dynamic_state, ensure_ascii=False
                            ),
                            "intimate_profile": ent.intimate_profile,
                            "first_seen_turn": ent.first_seen_turn,
                            "last_seen_turn": ent.last_seen_turn,
                            "is_active": 1 if ent.is_active else 0,
                        },
                        entity_cols,
                    )
                    name_to_entity_id[ent.canonical_name.casefold()] = eid
                    for alias in ent.aliases:
                        name_to_entity_id[alias.casefold()] = eid

                    if fts_available:
                        ent_title = " ".join([ent.canonical_name, *ent.aliases])
                        ent_body = " ".join(
                            [
                                json.dumps(ent.static_card, ensure_ascii=False),
                                json.dumps(ent.dynamic_state, ensure_ascii=False),
                            ]
                        )
                        await conn.execute(
                            text(
                                "INSERT INTO story_search_fts (session_id, doc_type, ref_id, title, body) "
                                "VALUES (:sid, :dtype, :rid, :title, :body)"
                            ),
                            {
                                "sid": session_id,
                                "dtype": "entity",
                                "rid": eid,
                                "title": cjk_bigram_expand(ent_title),
                                "body": cjk_bigram_expand(
                                    sanitize_to_sfw(ent_body, max_chars=800)
                                ),
                            },
                        )
                        fts_count += 1

                def _resolve_ids(names: Iterable[str]) -> list[int]:
                    resolved: list[int] = []
                    for name in names:
                        eid = name_to_entity_id.get(name.casefold())
                        if eid and eid not in resolved:
                            resolved.append(eid)
                    return resolved

                # Insert story_turns + FTS entries
                protag_id = name_to_entity_id.get(meta.user_name.casefold())
                for turn in turns:
                    turn_blob = f"{turn.user_raw}\n{turn.assistant_raw}"
                    turn_entity_ids = [
                        name_to_entity_id[ent.canonical_name.casefold()]
                        for ent in entities
                        if ent.entity_type == "character"
                        and (
                            ent.canonical_name in turn_blob
                            or any(a in turn_blob for a in ent.aliases if len(a) >= 2)
                        )
                    ][:12]
                    turn_id = await _insert_filtered(
                        conn,
                        "story_turns",
                        {
                            "session_id": session_id,
                            "branch": self.branch,
                            "turn_number": turn.turn_number,
                            "user_raw": turn.user_raw,
                            "assistant_raw": turn.assistant_raw,
                            "canon_event_summary": turn.canon_event_summary,
                            "scene_mode": turn.scene_mode,
                            "content_rating": turn.content_rating,
                            "in_game_time": turn.in_game_time,
                            "location": turn.location,
                            "present_entity_ids": json.dumps(turn_entity_ids),
                            "plan_json": "{}",
                            "delta_json": "{}",
                            "action_suggestions": "[]",
                            "writer_model": "migrated-v2",
                            "director_model": "",
                            "msg_type": turn.msg_type,
                        },
                        turn_cols,
                    )
                    if (
                        fts_available
                        and turn.canon_event_summary
                        and turn.msg_type != "command"
                    ):
                        turn_title = f"Turn {turn.turn_number} {turn.location}".strip()
                        await conn.execute(
                            text(
                                "INSERT INTO story_search_fts (session_id, doc_type, ref_id, title, body) "
                                "VALUES (:sid, :dtype, :rid, :title, :body)"
                            ),
                            {
                                "sid": session_id,
                                "dtype": "turn",
                                "rid": turn_id,
                                "title": cjk_bigram_expand(turn_title),
                                "body": cjk_bigram_expand(turn.canon_event_summary),
                            },
                        )
                        fts_count += 1

                # Insert story_relationships
                written_rel_pairs: set[tuple[int, int]] = set()
                rels_written = 0
                for rel in relationships:
                    src_id = name_to_entity_id.get(rel.source_name.casefold())
                    tgt_id = name_to_entity_id.get(rel.target_name.casefold())
                    if not src_id or not tgt_id or src_id == tgt_id:
                        continue
                    pair = (src_id, tgt_id)
                    if pair in written_rel_pairs:
                        continue
                    written_rel_pairs.add(pair)
                    await _insert_filtered(
                        conn,
                        "story_relationships",
                        {
                            "session_id": session_id,
                            "source_entity_id": src_id,
                            "target_entity_id": tgt_id,
                            "relation_type": rel.relation_type,
                            "affection": rel.affection,
                            "trust": rel.trust,
                            "tension": rel.tension,
                            "power_dynamic": rel.power_dynamic,
                            "stance_summary": rel.stance_summary,
                            "last_updated_turn": rel.last_updated_turn,
                        },
                        rel_cols,
                    )
                    rels_written += 1
                report.relationships_migrated = rels_written

                # Insert knowledge_items + FTS entries
                for item in knowledge_items:
                    kid = await _insert_filtered(
                        conn,
                        "knowledge_items",
                        {
                            "session_id": session_id,
                            "fact_key": item.fact_key,
                            "fact_text": item.fact_text,
                            "secret_level": item.secret_level,
                            "known_by_json": json.dumps(
                                _resolve_ids(item.known_by), ensure_ascii=False
                            ),
                            "unknown_by_json": json.dumps(
                                _resolve_ids(item.unknown_by), ensure_ascii=False
                            ),
                            "source_turn": item.source_turn,
                            "is_active": 1 if item.is_active else 0,
                        },
                        know_cols,
                    )
                    if fts_available and kid:
                        await conn.execute(
                            text(
                                "INSERT INTO story_search_fts (session_id, doc_type, ref_id, title, body) "
                                "VALUES (:sid, :dtype, :rid, :title, :body)"
                            ),
                            {
                                "sid": session_id,
                                "dtype": "knowledge",
                                "rid": kid,
                                "title": cjk_bigram_expand(item.fact_key),
                                "body": cjk_bigram_expand(item.fact_text),
                            },
                        )
                        fts_count += 1

                # Insert plot_arcs + FTS entries
                for arc in plot_arcs:
                    aid = await _insert_filtered(
                        conn,
                        "plot_arcs",
                        {
                            "session_id": session_id,
                            "arc_type": arc.arc_type,
                            "title": arc.title,
                            "objective": arc.objective,
                            "current_stage": arc.current_stage,
                            "status": arc.status,
                            "stakes": arc.stakes,
                            "involved_entities_json": json.dumps(
                                _resolve_ids(arc.involved_entities),
                                ensure_ascii=False,
                            ),
                            "due_trigger": arc.due_trigger,
                            "created_turn": arc.created_turn,
                            "last_touched_turn": arc.last_touched_turn,
                            "evidence_quote": arc.evidence_quote,
                        },
                        arc_cols,
                    )
                    if fts_available and aid:
                        arc_body = " ".join(
                            x for x in (arc.objective, arc.current_stage, arc.evidence_quote) if x
                        )
                        await conn.execute(
                            text(
                                "INSERT INTO story_search_fts (session_id, doc_type, ref_id, title, body) "
                                "VALUES (:sid, :dtype, :rid, :title, :body)"
                            ),
                            {
                                "sid": session_id,
                                "dtype": "arc",
                                "rid": aid,
                                "title": cjk_bigram_expand(arc.title),
                                "body": cjk_bigram_expand(arc_body),
                            },
                        )
                        fts_count += 1

                # Insert inventory_items
                for inv in inventory_items:
                    await _insert_filtered(
                        conn,
                        "inventory_items",
                        {
                            "session_id": session_id,
                            "owner_entity_id": protag_id,
                            "item_key": inv.item_key,
                            "name": inv.name,
                            "category": inv.category,
                            "quantity": inv.quantity,
                            "unit": inv.unit,
                            "description": inv.description,
                            "last_updated_turn": inv.last_updated_turn,
                        },
                        inv_cols,
                    )

                # Insert story_episodes + FTS entries
                for ep in episodes:
                    ep_id = await _insert_filtered(
                        conn,
                        "story_episodes",
                        {
                            "session_id": session_id,
                            "branch": self.branch,
                            "episode_number": ep.episode_number,
                            "start_turn": ep.start_turn,
                            "end_turn": ep.end_turn,
                            "title": ep.title,
                            "summary_sfw": ep.summary_sfw,
                            "state_changes": ep.state_changes,
                            "foreshadowing": ep.foreshadowing,
                            "entities_json": json.dumps(
                                _resolve_ids(ep.entities), ensure_ascii=False
                            ),
                        },
                        ep_cols,
                    )
                    if fts_available:
                        ep_body = " ".join(
                            x
                            for x in (ep.summary_sfw, ep.state_changes, ep.foreshadowing)
                            if x
                        )
                        await conn.execute(
                            text(
                                "INSERT INTO story_search_fts (session_id, doc_type, ref_id, title, body) "
                                "VALUES (:sid, :dtype, :rid, :title, :body)"
                            ),
                            {
                                "sid": session_id,
                                "dtype": "episode",
                                "rid": ep_id,
                                "title": cjk_bigram_expand(ep.title),
                                "body": cjk_bigram_expand(ep_body),
                            },
                        )
                        fts_count += 1

                # Insert world_state_snapshot checkpoint label="migrated-v2"
                present_ids = _resolve_ids(world_state.present_names)
                if not present_ids and protag_id:
                    present_ids = [protag_id]

                in_game_time = world_state.in_game_time
                location = world_state.location
                if (not in_game_time or not location) and turns:
                    for turn in reversed(turns):
                        if not in_game_time and turn.in_game_time:
                            in_game_time = turn.in_game_time
                        if not location and turn.location:
                            location = turn.location
                        if in_game_time and location:
                            break

                # Build CanonStore-compatible state_blob_json so rollback/branching
                # from the migrated-v2 checkpoint restores full structured state.
                ent_rows = (
                    await conn.execute(
                        text(
                            "SELECT id, canonical_name, entity_type, aliases_json, tier, "
                            "static_card_json, dynamic_state_json, intimate_profile, "
                            "first_seen_turn, last_seen_turn, is_active "
                            "FROM story_entities WHERE session_id = :sid ORDER BY id ASC"
                        ),
                        {"sid": session_id},
                    )
                ).fetchall()
                rel_rows = (
                    await conn.execute(
                        text(
                            "SELECT id, source_entity_id, target_entity_id, relation_type, "
                            "affection, trust, tension, power_dynamic, stance_summary, last_updated_turn "
                            "FROM story_relationships WHERE session_id = :sid ORDER BY id ASC"
                        ),
                        {"sid": session_id},
                    )
                ).fetchall()
                know_rows = (
                    await conn.execute(
                        text(
                            "SELECT id, fact_key, fact_text, secret_level, known_by_json, "
                            "unknown_by_json, source_turn, is_active "
                            "FROM knowledge_items WHERE session_id = :sid ORDER BY id ASC"
                        ),
                        {"sid": session_id},
                    )
                ).fetchall()
                arc_rows = (
                    await conn.execute(
                        text(
                            "SELECT id, arc_type, title, objective, current_stage, status, stakes, "
                            "involved_entities_json, due_trigger, created_turn, last_touched_turn, evidence_quote "
                            "FROM plot_arcs WHERE session_id = :sid ORDER BY id ASC"
                        ),
                        {"sid": session_id},
                    )
                ).fetchall()
                inv_rows = (
                    await conn.execute(
                        text(
                            "SELECT id, owner_entity_id, item_key, name, category, quantity, "
                            "unit, description, last_updated_turn "
                            "FROM inventory_items WHERE session_id = :sid ORDER BY id ASC"
                        ),
                        {"sid": session_id},
                    )
                ).fetchall()
                state_blob = {
                    "migrated_from": "v2",
                    "source_chat": source_chat,
                    "current_scene": world_state.current_scene,
                    "recent_changes": world_state.recent_changes,
                    "present_names": world_state.present_names,
                    "offscreen_names": world_state.mentioned_offscreen_names,
                    "raw_chat_records": report.raw_chat_records,
                    "entities": [
                        {
                            "id": r[0],
                            "canonical_name": r[1],
                            "entity_type": r[2],
                            "aliases_json": r[3],
                            "tier": r[4],
                            "static_card_json": r[5],
                            "dynamic_state_json": r[6],
                            "intimate_profile": r[7],
                            "first_seen_turn": r[8],
                            "last_seen_turn": r[9],
                            "is_active": bool(r[10]),
                        }
                        for r in ent_rows
                    ],
                    "relationships": [
                        {
                            "id": r[0],
                            "source_entity_id": r[1],
                            "target_entity_id": r[2],
                            "relation_type": r[3],
                            "affection": r[4],
                            "trust": r[5],
                            "tension": r[6],
                            "power_dynamic": r[7],
                            "stance_summary": r[8],
                            "last_updated_turn": r[9],
                        }
                        for r in rel_rows
                    ],
                    "knowledge_items": [
                        {
                            "id": r[0],
                            "fact_key": r[1],
                            "fact_text": r[2],
                            "secret_level": r[3],
                            "known_by_json": r[4],
                            "unknown_by_json": r[5],
                            "source_turn": r[6],
                            "is_active": bool(r[7]),
                        }
                        for r in know_rows
                    ],
                    "plot_arcs": [
                        {
                            "id": r[0],
                            "arc_type": r[1],
                            "title": r[2],
                            "objective": r[3],
                            "current_stage": r[4],
                            "status": r[5],
                            "stakes": r[6],
                            "involved_entities_json": r[7],
                            "due_trigger": r[8],
                            "created_turn": r[9],
                            "last_touched_turn": r[10],
                            "evidence_quote": r[11],
                        }
                        for r in arc_rows
                    ],
                    "inventory_items": [
                        {
                            "id": r[0],
                            "owner_entity_id": r[1],
                            "item_key": r[2],
                            "name": r[3],
                            "category": r[4],
                            "quantity": r[5],
                            "unit": r[6],
                            "description": r[7],
                            "last_updated_turn": r[8],
                        }
                        for r in inv_rows
                    ],
                    "director_notes": [],
                }
                await _insert_filtered(
                    conn,
                    "world_state_snapshots",
                    {
                        "session_id": session_id,
                        "branch": self.branch,
                        "turn_number": latest_turn,
                        "label": CHECKPOINT_LABEL,
                        "in_game_time": in_game_time,
                        "location": location,
                        "present_entity_ids_json": json.dumps(present_ids),
                        "pacing_phase": world_state.pacing_phase,
                        "stagnation_count": 0,
                        "tension_level": world_state.tension_level,
                        "overall_summary_sfw": world_state.overall_summary_sfw,
                        "state_blob_json": json.dumps(state_blob, ensure_ascii=False),
                    },
                    snap_cols,
                )
                report.snapshots_written = 1
                report.fts_rows_indexed = fts_count

            report.status = "ok"
            return report

        except Exception as exc:
            logger.exception("Failed to migrate session %s", session_id)
            report.status = "error"
            report.error = f"{type(exc).__name__}: {exc}"
            return report

    async def migrate_many(
        self,
        engine: AsyncEngine,
        session_ids: Sequence[int] | None = None,
        *,
        dry_run: bool = False,
        db_path: str = "",
        backup_path: str = "",
    ) -> MigrationSummaryReport:
        """Migrate multiple (or all discovered) sessions and build a full summary report."""
        started_at = dt.datetime.now(dt.timezone.utc).isoformat()
        target_ids = (
            sorted(set(session_ids))
            if session_ids is not None
            else await self.discover_session_ids(engine)
        )

        summary = MigrationSummaryReport(
            started_at=started_at,
            dry_run=dry_run,
            db_path=db_path,
            memory_base=str(self.memory_base),
            backup_path=backup_path,
            sessions_total=len(target_ids),
        )
        totals: Counter[str] = Counter()

        for sid in target_ids:
            rep = await self.migrate_session(engine, sid, dry_run=dry_run)
            summary.sessions.append(rep)
            if rep.status in ("ok", "dry_run"):
                summary.sessions_succeeded += 1
            elif rep.status == "skipped":
                summary.sessions_skipped += 1
            else:
                summary.sessions_failed += 1

            totals["raw_chat_records"] += rep.raw_chat_records
            totals["turns_migrated"] += rep.turns_migrated
            totals["entities_migrated"] += rep.entities_migrated
            totals["entities_deduplicated"] += rep.entities_deduplicated
            totals["relationships_migrated"] += rep.relationships_migrated
            totals["knowledge_items_migrated"] += rep.knowledge_items_migrated
            totals["plot_arcs_migrated"] += rep.plot_arcs_migrated
            totals["inventory_items_migrated"] += rep.inventory_items_migrated
            totals["episodes_migrated"] += rep.episodes_migrated
            totals["snapshots_written"] += rep.snapshots_written
            totals["fts_rows_indexed"] += rep.fts_rows_indexed

        summary.totals = dict(totals)
        summary.finished_at = dt.datetime.now(dt.timezone.utc).isoformat()
        return summary


def create_sqlite_backup(
    db_path: Path | str, backup_dir: Path | str | None = None
) -> Path:
    """Create a consistent timestamped SQLite backup copy before migration."""
    src = Path(db_path)
    if not src.exists():
        raise FileNotFoundError(f"SQLite database not found: {src}")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_dir = Path(backup_dir) if backup_dir else src.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{src.stem}.pre_v3_{stamp}{src.suffix}"
    with sqlite3.connect(str(src)) as src_conn, sqlite3.connect(str(dest)) as dst_conn:
        src_conn.backup(dst_conn)
    return dest
