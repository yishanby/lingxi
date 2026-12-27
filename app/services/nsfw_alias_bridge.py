"""Opt-in ephemeral NSFW alias transcoder for single-call character de-identification.

Strictly opt-in (active only when a writer backend sets `PromptProfile.ephemeral_alias_map=True`).
Enforces the four anti-hallucination iron rules:
1. Scoped strictly to 1–3 currently present non-protagonist characters for a single call.
2. Rare non-overlapping two-character Chinese pseudonyms guaranteed not to collide with any
   existing entity name or alias in the session.
3. Address cluster mapping (full name + safe 2+ char aliases + honorific variants) with
   boundary guards against common Chinese adjectives/phrases, plus a strict prompt name lock
   and real-world celebrity/media tag stripping on the temporary NSFW-only copy.
4. Longest-first reverse restoration, streaming sliding-window restorer (`StreamingAliasRestorer`),
   and residue detection gate (`detect_alias_residue`) so no temporary pseudonym ever enters
   `chat.md`, `StoryTurn`, or Canon DB.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

MAX_MAPPED_ENTITIES = 3

ALIAS_LOCK_SYSTEM_CONSTRAINT = (
    "本场景角色称呼已锁定为指定姓名（仅可使用给定全名或对应简称，严禁自造新昵称、外号或改名）。"
)

RARE_PSEUDONYM_POOL: tuple[str, ...] = (
    "慕晴",
    "晏宁",
    "岑微",
    "虞疏",
    "闻昭",
    "嵇月",
    "覃汐",
    "芮棠",
    "郗兰",
    "栾清",
    "荀瑶",
    "闵岚",
    "殳凝",
    "逯汐",
    "缪绾",
    "璩音",
    "晁宁",
    "邬霜",
    "郇雪",
    "扈澜",
    "蒯芷",
    "迮韵",
    "乜芙",
    "訾若",
    "酆晚",
    "甄婳",
    "谌璃",
    "澹影",
    "阙姝",
    "晏辞",
)

_HONORIFIC_SUFFIXES: tuple[str, ...] = (
    "姐",
    "姐姐",
    "妹",
    "妹妹",
    "老师",
    "小姐",
    "女士",
    "太太",
    "夫人",
    "总",
    "导",
    "哥",
    "哥哥",
    "先生",
    "学姐",
    "师姐",
    "宝贝",
    "宝宝",
)

_SURNAME_HONORIFICS: tuple[str, ...] = (
    "小姐",
    "女士",
    "老师",
    "太太",
    "夫人",
    "总",
    "导",
    "姐",
    "妹",
    "先生",
    "哥",
)

_DANGEROUS_ADJECTIVE_SUBSTRINGS: frozenset[str] = frozenset(
    {
        "冰冰",
        "甜甜",
        "圆圆",
        "慢慢",
        "轻轻",
        "静静",
        "明明",
        "亮亮",
        "婷婷",
        "菲菲",
        "微微",
        "暖暖",
        "娇娇",
        "软软",
        "羞羞",
        "莹莹",
        "盈盈",
        "楚楚",
        "姗姗",
        "翩翩",
        "依依",
        "悄悄",
        "淡淡",
        "深深",
        "浅浅",
        "柔柔",
        "绵绵",
        "清清",
        "纯纯",
        "真真",
        "笑笑",
        "乐乐",
        "欢欢",
        "欣欣",
        "美美",
        "佳佳",
        "多多",
        "小小",
        "大大",
        "好好",
    }
)

_COMMON_BOUNDARY_PREFIXES: tuple[str, ...] = (
    "冷",
    "凉",
    "寒",
    "白",
    "黑",
    "红",
    "绿",
    "蓝",
    "黄",
    "清",
    "甜",
    "苦",
    "酸",
    "辣",
    "热",
    "温",
    "暖",
    "湿",
    "干",
    "软",
    "硬",
    "滑",
    "脆",
    "嫩",
    "香",
    "臭",
    "静",
    "悄",
    "轻",
    "重",
    "慢",
    "快",
    "亮",
    "暗",
    "明",
    "圆",
    "扁",
    "胖",
    "瘦",
    "高",
    "矮",
    "水",
    "雾",
    "雪",
    "霜",
    "玉",
    "泪",
    "眼",
    "羞",
    "怯",
    "笑",
    "喜",
    "气",
    "急",
    "匆",
    "稳",
    "沉",
    "直",
    "紧",
    "松",
    "满",
    "空",
    "孤",
    "独",
    "傻",
    "呆",
    "痴",
    "笨",
    "娇",
    "柔",
    "美",
    "艳",
    "纯",
    "假",
    "真",
    "生",
    "死",
    "活",
    "半",
    "全",
    "很",
    "太",
    "最",
    "更",
    "好",
    "极",
    "透",
)

_COMPOUND_SURNAMES: frozenset[str] = frozenset(
    {
        "欧阳",
        "太史",
        "端木",
        "上官",
        "司马",
        "东方",
        "独孤",
        "南宫",
        "万俟",
        "闻人",
        "夏侯",
        "诸葛",
        "尉迟",
        "公羊",
        "赫连",
        "澹台",
        "皇甫",
        "宗政",
        "濮阳",
        "公冶",
        "太叔",
        "申屠",
        "公孙",
        "慕容",
        "仲孙",
        "钟离",
        "长孙",
        "宇文",
        "司徒",
        "鲜于",
        "司空",
        "闾丘",
        "子车",
        "亓官",
        "司寇",
        "巫马",
        "公西",
        "颛孙",
        "壤驷",
        "公良",
        "漆雕",
        "乐正",
        "宰父",
        "谷梁",
        "拓跋",
        "夹谷",
        "轩辕",
        "令狐",
        "段干",
        "百里",
        "呼延",
        "东郭",
        "南门",
        "羊舌",
        "微生",
        "公户",
        "公玉",
        "公仪",
        "梁丘",
        "公仲",
        "公上",
        "公门",
        "公山",
        "公坚",
        "左丘",
        "公伯",
        "西门",
        "公祖",
        "第五",
        "公乘",
        "贯丘",
        "公皙",
        "南荣",
        "东里",
        "东宫",
        "仲长",
        "子书",
        "子桑",
        "即墨",
        "达奚",
        "褚师",
    }
)

_REALWORLD_STATIC_KEYS_TO_STRIP: frozenset[str] = frozenset(
    {
        "external_background",
        "external_source",
        "external_url",
        "wiki_url",
        "wikipedia_url",
        "baike_url",
        "source_url",
        "realworld_bio",
        "celebrity_profile",
    }
)

_REALWORLD_TAG_LINE_RE = re.compile(
    r"(?im)^\s*(?:[-*•]\s*)?(?:外部背景参考|外部资料|外部来源|资料来源|百科链接|维基百科|百度百科|"
    r"现实身份|现实丈夫|现实配偶|现实婚姻|现实背景|真实身份|external_background|external_source|"
    r"external_url|wiki_url)\s*[：:].*$"
)

_RESEARCH_BLOCK_RE = re.compile(
    r"\[外部背景参考[^\]]*\][\s\S]*?(?=\n\s*\n|\n\[|\Z)"
)

_REALWORLD_URL_RE = re.compile(
    r"https?://(?:[a-z0-9.-]+\.)?(?:wikipedia\.org|baike\.baidu\.com|duckduckgo\.com|wikidata\.org|imdb\.com|douban\.com)\S*",
    re.IGNORECASE,
)

_REALWORLD_ROLE_PHRASES_RE = re.compile(
    r"(?:"
    r"(?:中国|华语|内地|大陆|港台|香港|台湾|美籍华裔|华裔|知名|著名|人气|当红|一线|顶流|国民|资深|前|现役)?"
    r"(?:央视(?:记者|主持人|主播)|中央电视台(?:记者|主持人|主播)|电视(?:台)?(?:记者|主持人|主播)|"
    r"女演员|男演员|影视演员|知名影星|影星|明星|歌手|偶像|模特|艺人|网红|主播|主持人|记者|"
    r"国民女神|当红小花|一线女星|金马影后|金像影后|百花影后)"
    r"|(?:现实(?:中的)?(?:丈夫|老公|妻子|老婆|配偶|婚姻|伴侣|绯闻|男友|女友)[^，。；;\n]*)"
    r"|(?:代表作(?:品)?(?:包括|有|为)?[^，。；;\n]*)"
    r"|(?:毕业于[^，。；;\n]*(?:大学|学院|系))"
    r"|(?:出生(?:于)?\d{4}年[^，。；;\n]*)"
    r")"
)

_CJK_ONLY_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_DOUBLE_PUNCT_RE = re.compile(r"([，、；;])\1+")
_EMPTY_PARENS_RE = re.compile(r"[（(]\s*[，、；;：:\s]*[）)]")


@dataclass(frozen=True, slots=True)
class AliasPair:
    """Single mapped character entry for one ephemeral NSFW call."""

    real_name: str
    pseudonym: str
    real_aliases: tuple[str, ...] = ()
    forward_rules: tuple[tuple[str, str, bool], ...] = ()
    reverse_rules: tuple[tuple[str, str], ...] = ()
    residue_tokens: tuple[str, ...] = ()


@dataclass(slots=True)
class EphemeralAliasMapping:
    """Session-ephemeral mapping for 1–3 present non-protagonist characters."""

    entries: list[AliasPair] = field(default_factory=list)
    forward_rules: list[tuple[str, str, bool]] = field(default_factory=list)
    reverse_rules: list[tuple[str, str]] = field(default_factory=list)
    residue_tokens: list[str] = field(default_factory=list)
    system_constraint: str = ALIAS_LOCK_SYSTEM_CONSTRAINT
    max_alias_len: int = 2

    @property
    def is_active(self) -> bool:
        return bool(self.entries)

    @property
    def real_to_pseudo(self) -> dict[str, str]:
        return {entry.real_name: entry.pseudonym for entry in self.entries}

    @property
    def pseudo_to_real(self) -> dict[str, str]:
        return {entry.pseudonym: entry.real_name for entry in self.entries}

    def prompt_lock_note(self) -> str:
        if not self.entries:
            return ""
        allowed_parts: list[str] = []
        for entry in self.entries:
            pseudo_given = entry.pseudonym[-1]
            short_hints = [entry.pseudonym]
            for suffix in ("姐", "小姐", "老师"):
                candidate = f"{pseudo_given}{suffix}"
                if any(rev_src == candidate for rev_src, _ in entry.reverse_rules):
                    short_hints.append(candidate)
            allowed_parts.append(" / ".join(dict.fromkeys(short_hints)))
        roster = "；".join(allowed_parts)
        return f"{self.system_constraint} 本场景允许使用的角色称呼：{roster}。"


def _normalize_token(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip())


def _is_cjk_only(text: str) -> bool:
    return bool(text) and _CJK_ONLY_RE.fullmatch(text) is not None


def _split_chinese_name(name: str) -> tuple[str, str]:
    cleaned = _normalize_token(name)
    if not _is_cjk_only(cleaned) or len(cleaned) < 2:
        return "", ""
    if len(cleaned) >= 3 and cleaned[:2] in _COMPOUND_SURNAMES:
        return cleaned[:2], cleaned[2:]
    return cleaned[0], cleaned[1:]


def _needs_boundary_guard(token: str) -> bool:
    if token in _DANGEROUS_ADJECTIVE_SUBSTRINGS:
        return True
    if _is_cjk_only(token) and len(token) == 2 and token[0] == token[1]:
        return True
    return False


def _collect_forbidden_tokens(
    all_session_entities: Sequence[Mapping[str, Any] | Any],
    *,
    excluded_names: Iterable[str] = (),
) -> tuple[set[str], set[str]]:
    """Collect normalized full names/aliases to prevent pseudonym collisions."""
    forbidden_exact: set[str] = set()
    forbidden_substrings: set[str] = set()

    def _register(raw: str) -> None:
        cleaned = _normalize_token(raw)
        if not cleaned:
            return
        folded = cleaned.casefold()
        forbidden_exact.add(folded)
        if len(cleaned) >= 2:
            forbidden_substrings.add(folded)

    for name in excluded_names:
        _register(str(name or ""))

    for entity in all_session_entities or ():
        if isinstance(entity, Mapping):
            _register(str(entity.get("canonical_name") or entity.get("name") or ""))
            for alias in entity.get("aliases") or ():
                _register(str(alias or ""))
        else:
            _register(
                str(
                    getattr(entity, "canonical_name", "")
                    or getattr(entity, "name", "")
                    or ""
                )
            )
            for alias in getattr(entity, "aliases", ()) or ():
                _register(str(alias or ""))

    return forbidden_exact, forbidden_substrings


def _pseudonym_collides(
    candidate: str,
    forbidden_exact: set[str],
    forbidden_substrings: set[str],
    used_pseudonyms: set[str],
    used_surnames: set[str],
    used_givens: set[str],
) -> bool:
    folded = candidate.casefold()
    if folded in used_pseudonyms or folded in forbidden_exact:
        return True
    surname, given = _split_chinese_name(candidate)
    if surname and surname in used_surnames:
        return True
    if given and given in used_givens:
        return True
    for existing in forbidden_substrings:
        if folded in existing or existing in folded:
            return True
    return False


def _pick_pseudonym(
    forbidden_exact: set[str],
    forbidden_substrings: set[str],
    used_pseudonyms: set[str],
    used_surnames: set[str],
    used_givens: set[str],
) -> str | None:
    for candidate in RARE_PSEUDONYM_POOL:
        if not _pseudonym_collides(
            candidate,
            forbidden_exact,
            forbidden_substrings,
            used_pseudonyms,
            used_surnames,
            used_givens,
        ):
            return candidate

    fallback_surnames = (
        "慕",
        "晏",
        "岑",
        "虞",
        "闻",
        "嵇",
        "覃",
        "芮",
        "郗",
        "栾",
        "荀",
        "闵",
        "甄",
        "谌",
        "阙",
    )
    fallback_givens = (
        "晴",
        "宁",
        "微",
        "疏",
        "昭",
        "月",
        "汐",
        "棠",
        "兰",
        "清",
        "瑶",
        "岚",
        "凝",
        "绾",
        "音",
    )
    for surname in fallback_surnames:
        if surname in used_surnames:
            continue
        for given in fallback_givens:
            if given in used_givens:
                continue
            candidate = f"{surname}{given}"
            if not _pseudonym_collides(
                candidate,
                forbidden_exact,
                forbidden_substrings,
                used_pseudonyms,
                used_surnames,
                used_givens,
            ):
                return candidate
    return None


def _entity_field(entity: Mapping[str, Any] | Any, key: str, default: Any = None) -> Any:
    if isinstance(entity, Mapping):
        return entity.get(key, default)
    return getattr(entity, key, default)


def _is_protagonist_entity(
    entity: Mapping[str, Any] | Any,
    protagonist_names: set[str],
) -> bool:
    tier = str(_entity_field(entity, "tier", "") or "").strip().lower()
    if tier in ("protagonist", "user", "player", "mc"):
        return True
    canonical = _normalize_token(
        str(_entity_field(entity, "canonical_name", "") or _entity_field(entity, "name", "") or "")
    )
    if canonical.casefold() in protagonist_names:
        return True
    for alias in _entity_field(entity, "aliases", ()) or ():
        if _normalize_token(str(alias or "")).casefold() in protagonist_names:
            return True
    return False


def _build_address_cluster(
    real_name: str,
    pseudonym: str,
    aliases: Sequence[str],
) -> AliasPair:
    """Build forward, reverse, and residue rules for a single character."""
    pseudo_surname, pseudo_given = _split_chinese_name(pseudonym)
    real_surname, real_given = _split_chinese_name(real_name)

    forward_map: dict[str, tuple[str, bool]] = {}
    reverse_map: dict[str, str] = {}
    cleaned_aliases: list[str] = []

    def _add_forward(src: str, dst: str, *, boundary_guard: bool = False) -> None:
        token = _normalize_token(src)
        if len(token) < 2 or not dst:
            return
        if token in forward_map:
            return
        forward_map[token] = (dst, boundary_guard)

    def _add_reverse(src: str, dst: str) -> None:
        token = _normalize_token(src)
        if len(token) < 2 or not dst:
            return
        if token in reverse_map:
            return
        reverse_map[token] = dst

    _add_forward(real_name, pseudonym, boundary_guard=False)
    _add_reverse(pseudonym, real_name)

    if real_given and len(real_given) >= 2:
        for suffix in _HONORIFIC_SUFFIXES:
            real_form = f"{real_given}{suffix}"
            pseudo_form = f"{pseudo_given}{suffix}"
            _add_forward(real_form, pseudo_form, boundary_guard=False)
            _add_reverse(pseudo_form, real_form)

        if not _needs_boundary_guard(real_given):
            _add_forward(real_given, pseudonym, boundary_guard=False)

    if real_surname:
        for suffix in _SURNAME_HONORIFICS:
            real_form = f"{real_surname}{suffix}"
            pseudo_form = f"{pseudo_surname}{suffix}"
            _add_forward(real_form, pseudo_form, boundary_guard=False)
            _add_reverse(pseudo_form, real_form)

    for suffix in _HONORIFIC_SUFFIXES:
        real_full_form = f"{real_name}{suffix}"
        pseudo_full_form = f"{pseudonym}{suffix}"
        _add_forward(real_full_form, pseudo_full_form, boundary_guard=False)
        _add_reverse(pseudo_full_form, real_full_form)

    for raw_alias in aliases:
        alias = _normalize_token(str(raw_alias or ""))
        if len(alias) < 2:
            continue
        if alias.casefold() == real_name.casefold():
            continue
        cleaned_aliases.append(alias)

        matched_suffix = ""
        for suffix in sorted(_HONORIFIC_SUFFIXES, key=len, reverse=True):
            if alias.endswith(suffix) and len(alias) > len(suffix):
                matched_suffix = suffix
                break

        if matched_suffix:
            stem = alias[: -len(matched_suffix)]
            if real_surname and stem == real_surname and matched_suffix in _SURNAME_HONORIFICS:
                pseudo_alias = f"{pseudo_surname}{matched_suffix}"
            else:
                pseudo_alias = f"{pseudo_given}{matched_suffix}"
            _add_forward(alias, pseudo_alias, boundary_guard=False)
            _add_reverse(pseudo_alias, alias)
            continue

        for suffix in _HONORIFIC_SUFFIXES:
            real_suffixed = f"{alias}{suffix}"
            pseudo_suffixed = f"{pseudo_given}{suffix}"
            _add_forward(real_suffixed, pseudo_suffixed, boundary_guard=False)
            if pseudo_suffixed not in reverse_map:
                _add_reverse(pseudo_suffixed, real_suffixed)

        if alias.startswith(("小", "阿", "大", "老")) and len(alias) == 2:
            prefix = alias[0]
            pseudo_prefixed = f"{prefix}{pseudo_given}"
            _add_forward(alias, pseudo_prefixed, boundary_guard=False)
            _add_reverse(pseudo_prefixed, alias)
            continue

        if _needs_boundary_guard(alias):
            _add_forward(alias, pseudonym, boundary_guard=True)
        else:
            _add_forward(alias, pseudonym, boundary_guard=False)

    residue_set: set[str] = {pseudonym}
    for pseudo_token in reverse_map:
        residue_set.add(pseudo_token)
    if pseudo_surname:
        for suffix in _SURNAME_HONORIFICS:
            residue_set.add(f"{pseudo_surname}{suffix}")
        for prefix in ("小", "阿", "老", "大"):
            residue_set.add(f"{prefix}{pseudo_surname}")
    if pseudo_given:
        for suffix in _HONORIFIC_SUFFIXES:
            residue_set.add(f"{pseudo_given}{suffix}")
        for prefix in ("小", "阿"):
            residue_set.add(f"{prefix}{pseudo_given}")

    forward_rules = tuple(
        sorted(
            ((src, dst, guard) for src, (dst, guard) in forward_map.items()),
            key=lambda item: len(item[0]),
            reverse=True,
        )
    )
    reverse_rules = tuple(
        sorted(reverse_map.items(), key=lambda item: len(item[0]), reverse=True)
    )
    residue_tokens = tuple(sorted(residue_set, key=len, reverse=True))

    return AliasPair(
        real_name=real_name,
        pseudonym=pseudonym,
        real_aliases=tuple(dict.fromkeys(cleaned_aliases)),
        forward_rules=forward_rules,
        reverse_rules=reverse_rules,
        residue_tokens=residue_tokens,
    )


def build_ephemeral_alias_mapping(
    present_entities: Sequence[Mapping[str, Any] | Any],
    *,
    all_session_entities: Sequence[Mapping[str, Any] | Any] = (),
    protagonist_names: Iterable[str] = (),
    max_entities: int = MAX_MAPPED_ENTITIES,
) -> EphemeralAliasMapping:
    """Create a single-call alias mapping for up to 3 present non-protagonist characters.

    Never persists anything to DB, memory, or chat history.
    """
    cap = max(0, min(int(max_entities), MAX_MAPPED_ENTITIES))
    if cap == 0 or not present_entities:
        return EphemeralAliasMapping()

    protagonist_keys = {
        _normalize_token(str(name or "")).casefold()
        for name in protagonist_names
        if _normalize_token(str(name or ""))
    }

    combined_pool: list[Any] = list(all_session_entities or ())
    combined_pool.extend(present_entities)
    forbidden_exact, forbidden_substrings = _collect_forbidden_tokens(
        combined_pool,
        excluded_names=protagonist_names,
    )

    entries: list[AliasPair] = []
    seen_real: set[str] = set()
    used_pseudonyms: set[str] = set()
    used_surnames: set[str] = set()
    used_givens: set[str] = set()

    for entity in present_entities:
        if len(entries) >= cap:
            break
        if _is_protagonist_entity(entity, protagonist_keys):
            continue
        entity_type = str(
            _entity_field(entity, "entity_type", "character") or "character"
        ).strip().lower()
        if entity_type not in ("character", "person", "npc", ""):
            continue

        real_name = _normalize_token(
            str(
                _entity_field(entity, "canonical_name", "")
                or _entity_field(entity, "name", "")
                or ""
            )
        )
        if len(real_name) < 2:
            continue
        real_key = real_name.casefold()
        if real_key in seen_real:
            continue

        pseudonym = _pick_pseudonym(
            forbidden_exact,
            forbidden_substrings,
            used_pseudonyms,
            used_surnames,
            used_givens,
        )
        if not pseudonym:
            break

        seen_real.add(real_key)
        used_pseudonyms.add(pseudonym.casefold())
        surname, given = _split_chinese_name(pseudonym)
        if surname:
            used_surnames.add(surname)
        if given:
            used_givens.add(given)

        raw_aliases = _entity_field(entity, "aliases", ()) or ()
        pair = _build_address_cluster(
            real_name,
            pseudonym,
            [str(item) for item in raw_aliases if str(item or "").strip()],
        )
        entries.append(pair)

    if not entries:
        return EphemeralAliasMapping()

    merged_forward: dict[str, tuple[str, bool]] = {}
    merged_reverse: dict[str, str] = {}
    merged_residue: set[str] = set()

    for entry in entries:
        for src, dst, guard in entry.forward_rules:
            if src not in merged_forward:
                merged_forward[src] = (dst, guard)
        for src, dst in entry.reverse_rules:
            if src not in merged_reverse:
                merged_reverse[src] = dst
        merged_residue.update(entry.residue_tokens)

    forward_rules = sorted(
        ((src, dst, guard) for src, (dst, guard) in merged_forward.items()),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    reverse_rules = sorted(
        merged_reverse.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    residue_tokens = sorted(merged_residue, key=len, reverse=True)
    max_alias_len = max((len(src) for src, _ in reverse_rules), default=2)

    return EphemeralAliasMapping(
        entries=entries,
        forward_rules=forward_rules,
        reverse_rules=reverse_rules,
        residue_tokens=residue_tokens,
        max_alias_len=max(2, max_alias_len),
    )


def strip_realworld_tags(text: str) -> str:
    """Strip real-world celebrity/media labels and wiki URLs from NSFW-only prompt text.

    Preserves personality, appearance, outfit, posture, relationship tension, and intimate
    preferences.
    """
    if not text:
        return ""
    cleaned = _RESEARCH_BLOCK_RE.sub("", text)
    cleaned = _REALWORLD_TAG_LINE_RE.sub("", cleaned)
    cleaned = _REALWORLD_URL_RE.sub("", cleaned)
    cleaned = _REALWORLD_ROLE_PHRASES_RE.sub("", cleaned)
    cleaned = _EMPTY_PARENS_RE.sub("", cleaned)
    cleaned = _DOUBLE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"(?m)^[-*•]\s*身份\s*[：:]\s*[，、；;。.\s]*$", "", cleaned)
    cleaned = re.sub(r"(?m)^[-*•]\s*背景\s*[：:]\s*[，、；;。.\s]*$", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def strip_realworld_tags_from_snapshot(world_snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of world_snapshot with real-world bio fields stripped for NSFW use."""
    copied = copy.deepcopy(dict(world_snapshot or {}))

    def _clean_entity_list(entities: Any) -> None:
        if not isinstance(entities, list):
            return
        for item in entities:
            if not isinstance(item, dict):
                continue
            static_card = item.get("static_card")
            if isinstance(static_card, dict):
                for key in list(static_card.keys()):
                    if key in _REALWORLD_STATIC_KEYS_TO_STRIP:
                        static_card.pop(key, None)
                    elif isinstance(static_card[key], str) and key in ("identity", "background"):
                        static_card[key] = strip_realworld_tags(static_card[key])

    _clean_entity_list(copied.get("present_entities"))
    _clean_entity_list(copied.get("entities"))
    return copied


def _replace_with_boundary_guard(text: str, src: str, dst: str) -> str:
    """Replace sensitive nickname tokens only when not embedded in common Chinese adjectives."""
    if not text or src not in text:
        return text

    out_parts: list[str] = []
    pos = 0
    src_len = len(src)
    text_len = len(text)

    while pos < text_len:
        idx = text.find(src, pos)
        if idx == -1:
            out_parts.append(text[pos:])
            break

        out_parts.append(text[pos:idx])
        prev_char = text[idx - 1] if idx > 0 else ""
        next_char = text[idx + src_len] if idx + src_len < text_len else ""

        is_adjective_compound = bool(
            (prev_char and prev_char in _COMMON_BOUNDARY_PREFIXES)
            or (next_char == "地")
            or (prev_char == "得" and next_char in ("", "。", "，", "！", "？", "的"))
        )
        if is_adjective_compound:
            out_parts.append(src)
        else:
            out_parts.append(dst)
        pos = idx + src_len

    return "".join(out_parts)


def _replace_latin_safe(text: str, src: str, dst: str) -> str:
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(src)}(?![A-Za-z0-9_])")
    return pattern.sub(dst, text)


def encode_text(
    text: str,
    mapping: EphemeralAliasMapping | None,
    *,
    strip_realworld: bool = False,
) -> str:
    """Replace mapped real names and address cluster variants with ephemeral pseudonyms."""
    if not text:
        return ""
    result = strip_realworld_tags(text) if strip_realworld else text
    if mapping is None or not mapping.is_active:
        return result

    for src, dst, boundary_guard in mapping.forward_rules:
        if src not in result:
            continue
        if boundary_guard:
            result = _replace_with_boundary_guard(result, src, dst)
        elif re.fullmatch(r"[A-Za-z0-9_ .-]+", src):
            result = _replace_latin_safe(result, src, dst)
        else:
            result = result.replace(src, dst)
    return result


def encode_messages(
    messages: Sequence[Mapping[str, str]],
    mapping: EphemeralAliasMapping | None,
    *,
    strip_realworld: bool = True,
) -> list[dict[str, str]]:
    """Create a deep-copied, alias-encoded message list with strict name-lock constraint."""
    copied = [
        {"role": str(msg.get("role") or "user"), "content": str(msg.get("content") or "")}
        for msg in messages
    ]
    if mapping is None or not mapping.is_active:
        return copied

    encoded: list[dict[str, str]] = []
    constraint_injected = False
    lock_note = mapping.prompt_lock_note()

    for msg in copied:
        role = msg["role"]
        content = msg["content"]
        should_strip = strip_realworld and role == "system"
        transformed = encode_text(content, mapping, strip_realworld=should_strip)
        if role == "system" and not constraint_injected and lock_note:
            transformed = f"{transformed}\n\n{lock_note}" if transformed else lock_note
            constraint_injected = True
        encoded.append({"role": role, "content": transformed})

    if not constraint_injected and lock_note:
        encoded.insert(0, {"role": "system", "content": lock_note})

    return encoded


def restore_text(text: str, mapping: EphemeralAliasMapping | None) -> str:
    """Restore mapped pseudonyms and address clusters back to real names (longest-first)."""
    if not text or mapping is None or not mapping.is_active:
        return text or ""
    result = text
    for src, dst in mapping.reverse_rules:
        if src in result:
            result = result.replace(src, dst)
    return result


def detect_alias_residue(
    restored_text: str,
    mapping: EphemeralAliasMapping | None,
) -> list[str]:
    """Detect any leftover temporary pseudonym or surname/honorific stem after restoration."""
    if not restored_text or mapping is None or not mapping.is_active:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for token in mapping.residue_tokens:
        if token in restored_text and token not in seen:
            seen.add(token)
            found.append(token)
    return found


class StreamingAliasRestorer:
    """Streaming sliding-window restorer preventing split-token pseudonym leakage.

    Buffers a trailing tail of `max_alias_len + 2` characters (minimum 8 chars) across
    chunks so pseudonyms split across chunk boundaries (e.g., `慕` + `晴`) are always
    restored cleanly before yielding downstream.
    """

    def __init__(self, mapping: EphemeralAliasMapping | None) -> None:
        self._mapping = mapping
        self._buffer = ""
        if mapping is not None and mapping.is_active:
            self._window_size = max(8, mapping.max_alias_len + 2)
        else:
            self._window_size = 0

    @property
    def window_size(self) -> int:
        return self._window_size

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if self._mapping is None or not self._mapping.is_active:
            return chunk

        self._buffer += chunk
        if len(self._buffer) <= self._window_size:
            return ""

        safe_cut = len(self._buffer) - self._window_size
        safe_prefix = self._buffer[:safe_cut]
        raw_tail = self._buffer[safe_cut:]

        # Check whether any reverse rule spans across the cut boundary; if so,
        # pull the cut back so the full token stays intact in raw_tail until complete.
        for src, _ in self._mapping.reverse_rules:
            token_len = len(src)
            if token_len <= 1:
                continue
            search_start = max(0, safe_cut - token_len + 1)
            search_end = min(len(self._buffer), safe_cut + token_len - 1)
            span = self._buffer[search_start:search_end]
            idx = span.find(src)
            if idx != -1:
                match_start = search_start + idx
                if match_start < safe_cut < match_start + token_len:
                    safe_cut = match_start
                    safe_prefix = self._buffer[:safe_cut]
                    raw_tail = self._buffer[safe_cut:]

        if not safe_prefix:
            return ""

        self._buffer = raw_tail
        return restore_text(safe_prefix, self._mapping)

    def flush(self) -> str:
        if not self._buffer:
            return ""
        tail = restore_text(self._buffer, self._mapping)
        self._buffer = ""
        return tail
