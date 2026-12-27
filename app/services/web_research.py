"""Web Character/Entity Background Research service for V3 canon enrichment.

Automatically looks up concise real-world or canon background summaries for newly
introduced public figures, historical figures, or fictional characters when the
story's CanonStore does not yet hold enough background information.

Key properties:
- Pure ``httpx`` + Python stdlib (no extra dependencies).
- Multi-source fallback: Chinese Wikipedia -> English Wikipedia -> Baidu Baike ->
  DuckDuckGo Instant Answer.
- Persistent JSON disk cache with separate positive (30d) and negative (1d) TTLs.
- Strict timeouts and defensive error handling so network failures never break a
  chat turn.
- Non-destructive CanonStore integration that never clobbers established story
  canon.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import html as html_mod
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

POSITIVE_CACHE_TTL_SECONDS = 30 * 24 * 3600
NEGATIVE_CACHE_TTL_SECONDS = 1 * 24 * 3600
DEFAULT_MIN_BACKGROUND_CHARS = 40

_DEFAULT_USER_AGENT = (
    "SillyTavernFeishu/3.0 (CharacterBackgroundResearch; "
    "https://github.com/openai/codex)"
)
_ZH_HEADERS = {
    "User-Agent": _DEFAULT_USER_AGENT,
    "Accept": "application/json",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.5",
}
_EN_HEADERS = {
    "User-Agent": _DEFAULT_USER_AGENT,
    "Accept": "application/json",
    "Accept-Language": "en-US,en;q=0.9",
}

_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "",
        "未知",
        "待补充",
        "待完善",
        "待定",
        "暂无",
        "暂无资料",
        "无",
        "(无)",
        "（无）",
        "none",
        "n/a",
        "na",
        "unknown",
        "tbd",
        "-",
        "—",
        "...",
    }
)

_BACKGROUND_STATIC_FIELDS = (
    "identity",
    "appearance",
    "personality",
    "background",
)

_WHITESPACE_RE = re.compile(r"\s+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CITATION_RE = re.compile(
    r"\[\d+\]|\[注\s*\d+\]|\[来源请求\]|\[citation needed\]",
    re.IGNORECASE,
)
_LATIN_CHARS_RE = re.compile(r"[A-Za-z]")
_CJK_CHARS_RE = re.compile(r"[\u4e00-\u9fff]")
_PAREN_ALIAS_RE = re.compile(r"[（(]([^()（）]{2,80})[)）]")
_ENGLISH_ALIAS_RE = re.compile(
    r"[A-Z][A-Za-z0-9'.-]*(?:\s+[A-Z][A-Za-z0-9'.-]*){0,3}"
)
_SLASH_RESEARCH_RE = re.compile(r"(?:^|\s)/research\s+([^\r\n]+)", re.IGNORECASE)
_QUOTED_NAME_RE = re.compile(r"[“\"「『]([^”\"」』\n]{2,32})[”\"」』]")
_WORK_CHARACTER_RE = re.compile(
    r"《[^《》\n]{1,30}》(?:里|中|的|里面|当中)的?([\u4e00-\u9fff·]{2,8}|[A-Z][A-Za-z0-9'.-]*(?:\s+[A-Z][A-Za-z0-9'.-]*){0,3})"
)
_INTRO_CUE_RE = re.compile(
    r"(?:"
    r"新角色|找来?|叫来?|约来?|约上|约到|请来?|带着?|认识(?:一下|了)?|遇到|遇见|偶遇|"
    r"碰见|碰到|见到|见了|提到|提及|说起|聊起|扮演|饰演|COS|cos|变成|化身|"
    r"介绍(?:一下)?|出场|登场|邀请|联系|叫上|喊来?|喊上|召唤|偶遇到"
    r")\s*[:：]?\s*([\u4e00-\u9fff·]{2,6}|[A-Z][A-Za-z0-9'.-]*(?:\s+[A-Z][A-Za-z0-9'.-]*){0,3})"
)
_CAP_ENGLISH_NAME_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Z][a-zA-Z0-9'.-]*(?:\s+[A-Z][a-zA-Z0-9'.-]*){1,3})(?![A-Za-z0-9])"
)
_CAMEL_OR_BRAND_NAME_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Z][a-z]{2,}(?:[A-Z][a-z]+)+)(?![A-Za-z0-9])"
)
_SINGLE_ENGLISH_AFTER_CUE_RE = re.compile(
    r"(?:"
    r"新角色|找来?|叫来?|约来?|约上|约到|请来?|带着?|认识(?:一下|了)?|遇到|遇见|偶遇|"
    r"提到|提及|说起|聊起|扮演|饰演|COS|cos|介绍(?:一下)?|邀请|联系|叫上|喊来?|喊上|和|跟|与"
    r")\s*[:：]?\s*([A-Z][a-z]{3,}(?:[A-Za-z0-9'.-]*)?)(?![A-Za-z0-9]|\s+[A-Z])"
)
_CJK_NOISE_PREFIX_RE = re.compile(r"^(?:个|一个|两个|几个|那|这|那个|这个|什么|怎么|哪里|随便|到处|好好)")
_CJK_NON_NAME_CONTAINS = (
    "地方",
    "东西",
    "事情",
    "时候",
    "问题",
    "办法",
    "机会",
    "随便",
    "一下",
    "一点",
    "什么",
    "怎么",
    "哪里",
    "这里",
    "那里",
)

_CHINESE_BOUNDARY_CUT_RE = re.compile(
    r"(?:今天|明天|昨天|今晚|明晚|早上|中午|下午|晚上|待会|现在|刚|正在|一起|一下|"
    r"过来|进来|出来|回去|过去|来了|出场|登场|出现|聊天|聊聊|说话|吃饭|喝酒|喝茶|喝咖啡|"
    r"逛街|散步|看看|帮忙|玩|去|来|吧|啊|吗|呢|了|的|地|得|和|跟|与|在|给|把|被).*$"
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "我",
        "你",
        "您",
        "他",
        "她",
        "它",
        "我们",
        "你们",
        "他们",
        "她们",
        "咱们",
        "自己",
        "大家",
        "别人",
        "他人",
        "某人",
        "有人",
        "没人",
        "谁",
        "什么",
        "怎么",
        "为什么",
        "哪里",
        "这里",
        "那里",
        "这边",
        "那边",
        "这个",
        "那个",
        "这些",
        "那些",
        "一个",
        "两个",
        "几个",
        "很多",
        "一些",
        "一切",
        "所有",
        "全部",
        "主角",
        "女主",
        "男主",
        "角色",
        "人物",
        "朋友",
        "同学",
        "同事",
        "老板",
        "老师",
        "学生",
        "医生",
        "护士",
        "服务员",
        "经理",
        "小姐",
        "先生",
        "女士",
        "姑娘",
        "美女",
        "帅哥",
        "女孩",
        "男孩",
        "女人",
        "男人",
        "路人",
        "陌生人",
        "大家伙",
        "对方",
        "人家",
        "一下",
        "一点",
        "一起",
        "一会",
        "一会儿",
        "吃饭",
        "喝茶",
        "喝酒",
        "咖啡",
        "散步",
        "逛街",
        "聊天",
        "说话",
        "看看",
        "帮忙",
        "工作",
        "学习",
        "休息",
        "睡觉",
        "回家",
        "出门",
        "出去",
        "进来",
        "过来",
        "回去",
        "过去",
        "地方",
        "房间",
        "家里",
        "公司",
        "学校",
        "医院",
        "餐厅",
        "酒店",
        "咖啡厅",
        "酒吧",
        "公园",
        "街头",
        "今天",
        "明天",
        "昨天",
        "今晚",
        "早上",
        "中午",
        "下午",
        "晚上",
        "现在",
        "刚才",
        "待会",
        "以后",
        "以前",
        "时候",
        "时间",
        "事情",
        "问题",
        "东西",
        "办法",
        "机会",
        "理由",
        "故事",
        "剧情",
        "世界",
        "背景",
        "资料",
        "信息",
        "名字",
        "感觉",
        "心情",
        "气氛",
        "情况",
        "样子",
        "声音",
        "眼神",
        "微笑",
        "动作",
        "计划",
        "安排",
        "秘密",
        "线索",
        "真相",
        "任务",
        "麻烦",
        "危险",
        "安全",
        "开心",
        "高兴",
        "生气",
        "难过",
        "安静",
        "温柔",
        "漂亮",
        "可爱",
        "突然",
        "慢慢",
        "继续",
        "开始",
        "结束",
        "直接",
        "顺便",
        "专门",
        "故意",
        "其实",
        "不过",
        "但是",
        "然后",
        "因为",
        "所以",
        "如果",
        "虽然",
        "还是",
        "或者",
        "已经",
        "正在",
        "可以",
        "应该",
        "需要",
        "想要",
        "希望",
        "觉得",
        "知道",
        "明白",
        "发现",
        "决定",
        "准备",
        "打算",
        "喜欢",
        "讨厌",
        "害怕",
        "担心",
        "相信",
        "忘记",
        "记得",
        "不会",
        "不能",
        "没有",
        "不是",
        "不要",
        "不用",
        "好的",
        "可以的",
        "没事",
        "没问题",
        "不知道",
        "怎么办",
        "the",
        "this",
        "that",
        "hello",
        "please",
        "thanks",
        "thank you",
        "new york",
        "los angeles",
        "good morning",
        "good evening",
        "good night",
    }
)


@dataclass(slots=True)
class CharacterResearchResult:
    name: str
    canonical_title: str
    summary: str
    source: str
    source_url: str
    fetched_at: str
    aliases: list[str] = field(default_factory=list)
    found: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CharacterResearchResult:
        aliases_raw = data.get("aliases")
        aliases = (
            [str(item).strip() for item in aliases_raw if str(item).strip()]
            if isinstance(aliases_raw, list)
            else []
        )
        return cls(
            name=str(data.get("name") or "").strip(),
            canonical_title=str(data.get("canonical_title") or "").strip(),
            summary=str(data.get("summary") or "").strip(),
            source=str(data.get("source") or "none").strip() or "none",
            source_url=str(data.get("source_url") or "").strip(),
            fetched_at=str(data.get("fetched_at") or "").strip(),
            aliases=aliases,
            found=bool(data.get("found", False)),
        )


FetcherFn = Callable[[str, float, int], Awaitable[CharacterResearchResult | None]]


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().replace(microsecond=0).isoformat()


def _parse_iso_timestamp(value: str) -> datetime.datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.timezone.utc)
    return parsed


def _get_setting(name: str, default: Any) -> Any:
    return getattr(settings, name, default)


def _is_enabled() -> bool:
    return bool(_get_setting("web_research_enabled", True))


def _default_timeout_sec() -> float:
    raw = _get_setting("web_research_timeout_sec", 4.0)
    try:
        val = float(raw)
        return val if val > 0 else 4.0
    except (TypeError, ValueError):
        return 4.0


def _default_max_chars() -> int:
    raw = _get_setting("web_research_max_chars", 900)
    try:
        val = int(raw)
        return val if val > 0 else 900
    except (TypeError, ValueError):
        return 900


def _default_cache_dir() -> Path:
    raw = _get_setting("web_research_cache_dir", "data/research_cache")
    return Path(str(raw or "data/research_cache"))


def _default_max_per_turn() -> int:
    raw = _get_setting("web_research_max_per_turn", 2)
    try:
        val = int(raw)
        return val if val > 0 else 2
    except (TypeError, ValueError):
        return 2


def normalize_research_key(name: str) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", str(name or "").strip())
    return cleaned.casefold()


def _cache_file_path(cache_dir: Path, name: str) -> Path:
    normalized = normalize_research_key(name)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]
    slug = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", normalized).strip("_")[:32]
    filename = f"{slug}_{digest}.json" if slug else f"{digest}.json"
    return cache_dir / filename


def _read_cache(
    cache_dir: Path,
    name: str,
    *,
    now: datetime.datetime | None = None,
) -> CharacterResearchResult | None:
    path = _cache_file_path(cache_dir, name)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            return None
        result = CharacterResearchResult.from_dict(payload)
    except Exception:
        logger.debug("Corrupt web research cache file ignored: %s", path, exc_info=True)
        return None

    fetched_dt = _parse_iso_timestamp(result.fetched_at)
    if fetched_dt is None:
        return None

    current_time = now or _utc_now()
    ttl = POSITIVE_CACHE_TTL_SECONDS if result.found else NEGATIVE_CACHE_TTL_SECONDS
    age_seconds = (current_time - fetched_dt).total_seconds()
    if age_seconds > ttl:
        return None

    if not result.name:
        result.name = name.strip()
    return result


def _write_cache(cache_dir: Path, name: str, result: CharacterResearchResult) -> None:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = _cache_file_path(cache_dir, name)
        temp_path = path.with_suffix(".json.tmp")
        serialized = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
        temp_path.write_text(serialized, encoding="utf-8")
        os.replace(temp_path, path)
    except Exception:
        logger.debug("Failed writing web research cache for %r", name, exc_info=True)


def _clean_text(text: str, *, max_chars: int) -> str:
    if not text:
        return ""
    cleaned = html_mod.unescape(str(text))
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _CITATION_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rstrip()
    for sep in ("。", "！", "？", ".", "!", "?", "；", ";"):
        idx = clipped.rfind(sep)
        if idx >= int(max_chars * 0.55):
            return clipped[: idx + 1].strip()
    return clipped.rstrip(" ,，、；;:") + "…"


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = _WHITESPACE_RE.sub(" ", str(item or "").strip())
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


def _extract_aliases_from_summary(
    query: str,
    canonical_title: str,
    summary: str,
) -> list[str]:
    candidates: list[str] = []
    if canonical_title and normalize_research_key(canonical_title) != normalize_research_key(query):
        candidates.append(canonical_title)

    head = summary[:240]
    for match in _PAREN_ALIAS_RE.finditer(head):
        segment = match.group(1)
        for part in re.split(r"[、，,；;/|]", segment):
            part = re.sub(
                r"^(?:原名|本名|又名|别名|艺名|英文名|英语|日语|韩语|法语|昵称|简称)\s*[:：]?\s*",
                "",
                part.strip(),
            ).strip()
            if not part or len(part) > 40:
                continue
            if re.search(r"\d{4}年|\d+月|\d+日", part):
                continue
            if _LATIN_CHARS_RE.search(part):
                for eng in _ENGLISH_ALIAS_RE.findall(part):
                    if len(eng) >= 2:
                        candidates.append(eng)
            elif 2 <= len(part) <= 12 and _CJK_CHARS_RE.search(part):
                candidates.append(part)

    query_key = normalize_research_key(query)
    aliases: list[str] = []
    for item in _dedupe_preserve_order(candidates):
        key = normalize_research_key(item)
        if key == query_key:
            continue
        if key in _STOPWORDS:
            continue
        aliases.append(item)
    return aliases[:8]


def _is_primarily_latin(text: str) -> bool:
    latin_count = len(_LATIN_CHARS_RE.findall(text))
    cjk_count = len(_CJK_CHARS_RE.findall(text))
    return latin_count > 0 and cjk_count == 0


def _looks_disambiguation(payload: Mapping[str, Any], summary: str) -> bool:
    page_type = str(payload.get("type") or "").strip().lower()
    if page_type == "disambiguation":
        return True
    description = str(payload.get("description") or "").lower()
    if "消歧义" in description or "disambiguation" in description:
        return True
    head = summary[:120].lower()
    if "可以指：" in head or "可能是指：" in head or "may refer to:" in head:
        return True
    return False


async def _fetch_wikipedia_summary_by_title(
    client: httpx.AsyncClient,
    lang: str,
    title: str,
    *,
    query: str,
    max_chars: int,
) -> CharacterResearchResult | None:
    encoded = quote(title.replace(" ", "_"), safe="")
    url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    headers = _ZH_HEADERS if lang == "zh" else _EN_HEADERS
    try:
        resp = await client.get(url, headers=headers)
    except Exception:
        logger.debug("%s.wikipedia summary request failed for %r", lang, title, exc_info=True)
        return None
    if resp.status_code != 200:
        return None
    try:
        payload = resp.json()
    except Exception:
        return None
    if not isinstance(payload, Mapping):
        return None

    extract = str(payload.get("extract") or "").strip()
    if not extract or _looks_disambiguation(payload, extract):
        return None

    canonical_title = str(payload.get("title") or title).strip()
    description = str(payload.get("description") or "").strip()
    combined = extract
    if description and description.casefold() not in extract.casefold():
        combined = f"{description}。{extract}" if lang == "zh" else f"{description}. {extract}"
    summary = _clean_text(combined, max_chars=max_chars)
    if len(summary) < 12:
        return None

    content_urls = payload.get("content_urls")
    source_url = ""
    if isinstance(content_urls, Mapping):
        desktop = content_urls.get("desktop")
        if isinstance(desktop, Mapping):
            source_url = str(desktop.get("page") or "").strip()
    if not source_url:
        source_url = f"https://{lang}.wikipedia.org/wiki/{encoded}"

    aliases = _extract_aliases_from_summary(query, canonical_title, extract)
    return CharacterResearchResult(
        name=query,
        canonical_title=canonical_title,
        summary=summary,
        source=f"{lang}.wikipedia",
        source_url=source_url,
        fetched_at=_utc_now_iso(),
        aliases=aliases,
        found=True,
    )


async def _search_wikipedia_titles(
    client: httpx.AsyncClient,
    lang: str,
    query: str,
    *,
    limit: int = 3,
) -> list[str]:
    url = f"https://{lang}.wikipedia.org/w/api.php"
    headers = _ZH_HEADERS if lang == "zh" else _EN_HEADERS
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": str(limit),
        "format": "json",
        "utf8": "1",
    }
    try:
        resp = await client.get(url, params=params, headers=headers)
    except Exception:
        logger.debug("%s.wikipedia search failed for %r", lang, query, exc_info=True)
        return []
    if resp.status_code != 200:
        return []
    try:
        payload = resp.json()
    except Exception:
        return []
    results = payload.get("query", {}).get("search", []) if isinstance(payload, Mapping) else []
    titles: list[str] = []
    if isinstance(results, list):
        for entry in results:
            if isinstance(entry, Mapping):
                title = str(entry.get("title") or "").strip()
                if title:
                    titles.append(title)
    return titles


async def _lookup_wikipedia(
    client: httpx.AsyncClient,
    lang: str,
    query: str,
    *,
    max_chars: int,
) -> CharacterResearchResult | None:
    direct = await _fetch_wikipedia_summary_by_title(
        client,
        lang,
        query,
        query=query,
        max_chars=max_chars,
    )
    if direct is not None:
        return direct

    candidate_titles = await _search_wikipedia_titles(client, lang, query, limit=3)
    seen_title = normalize_research_key(query)
    for title in candidate_titles:
        if normalize_research_key(title) == seen_title:
            continue
        hit = await _fetch_wikipedia_summary_by_title(
            client,
            lang,
            title,
            query=query,
            max_chars=max_chars,
        )
        if hit is not None:
            return hit
    return None


async def _lookup_baidu_baike(
    client: httpx.AsyncClient,
    query: str,
    *,
    max_chars: int,
) -> CharacterResearchResult | None:
    url = "https://baike.baidu.com/api/openapi/BaikeLemmaCardApi"
    params = {
        "scope": "103",
        "format": "json",
        "appid": "379020",
        "bk_key": query,
        "bk_length": str(min(max(max_chars, 300), 1200)),
    }
    try:
        resp = await client.get(url, params=params, headers=_ZH_HEADERS)
    except Exception:
        logger.debug("Baidu Baike lookup failed for %r", query, exc_info=True)
        return None
    if resp.status_code != 200:
        return None
    try:
        payload = resp.json()
    except Exception:
        return None
    if not isinstance(payload, Mapping) or not payload:
        return None

    abstract = str(payload.get("abstract") or "").strip()
    desc = str(payload.get("desc") or "").strip()
    if not abstract and not desc:
        return None

    canonical_title = str(payload.get("title") or query).strip()
    combined = abstract
    if desc and desc.casefold() not in abstract.casefold():
        combined = f"{desc}。{abstract}" if abstract else desc
    summary = _clean_text(combined, max_chars=max_chars)
    if len(summary) < 12:
        return None

    source_url = str(payload.get("url") or "").strip()
    if not source_url:
        source_url = f"https://baike.baidu.com/item/{quote(canonical_title)}"
    aliases = _extract_aliases_from_summary(query, canonical_title, combined)
    return CharacterResearchResult(
        name=query,
        canonical_title=canonical_title,
        summary=summary,
        source="baidu_baike",
        source_url=source_url,
        fetched_at=_utc_now_iso(),
        aliases=aliases,
        found=True,
    )


async def _lookup_duckduckgo(
    client: httpx.AsyncClient,
    query: str,
    *,
    max_chars: int,
) -> CharacterResearchResult | None:
    url = "https://api.duckduckgo.com/"
    params = {
        "q": query,
        "format": "json",
        "no_html": "1",
        "skip_disambig": "1",
    }
    try:
        resp = await client.get(url, params=params, headers=_EN_HEADERS)
    except Exception:
        logger.debug("DuckDuckGo lookup failed for %r", query, exc_info=True)
        return None
    if resp.status_code not in (200, 202):
        return None
    try:
        payload = resp.json()
    except Exception:
        return None
    if not isinstance(payload, Mapping):
        return None

    abstract = str(payload.get("AbstractText") or payload.get("Abstract") or "").strip()
    source_url = str(payload.get("AbstractURL") or "").strip()
    heading = str(payload.get("Heading") or query).strip()

    if not abstract:
        related = payload.get("RelatedTopics")
        if isinstance(related, list):
            for item in related:
                if isinstance(item, Mapping) and item.get("Text"):
                    abstract = str(item.get("Text") or "").strip()
                    source_url = source_url or str(item.get("FirstURL") or "").strip()
                    break

    summary = _clean_text(abstract, max_chars=max_chars)
    if len(summary) < 12:
        return None

    aliases = _extract_aliases_from_summary(query, heading, abstract)
    return CharacterResearchResult(
        name=query,
        canonical_title=heading,
        summary=summary,
        source="duckduckgo",
        source_url=source_url,
        fetched_at=_utc_now_iso(),
        aliases=aliases,
        found=True,
    )


async def _default_web_lookup(
    name: str,
    *,
    timeout_sec: float,
    max_chars: int,
    client: httpx.AsyncClient | None = None,
) -> CharacterResearchResult:
    owns_client = client is None
    active_client = client or httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_sec),
        follow_redirects=True,
        headers=_ZH_HEADERS,
    )
    try:
        if _is_primarily_latin(name):
            providers: list[Callable[[], Awaitable[CharacterResearchResult | None]]] = [
                lambda: _lookup_wikipedia(active_client, "en", name, max_chars=max_chars),
                lambda: _lookup_wikipedia(active_client, "zh", name, max_chars=max_chars),
                lambda: _lookup_duckduckgo(active_client, name, max_chars=max_chars),
                lambda: _lookup_baidu_baike(active_client, name, max_chars=max_chars),
            ]
        else:
            providers = [
                lambda: _lookup_wikipedia(active_client, "zh", name, max_chars=max_chars),
                lambda: _lookup_wikipedia(active_client, "en", name, max_chars=max_chars),
                lambda: _lookup_baidu_baike(active_client, name, max_chars=max_chars),
                lambda: _lookup_duckduckgo(active_client, name, max_chars=max_chars),
            ]

        for provider in providers:
            try:
                result = await provider()
            except Exception:
                logger.debug("Web research provider raised for %r", name, exc_info=True)
                result = None
            if result is not None and result.found and result.summary:
                return result
    finally:
        if owns_client:
            await active_client.aclose()

    return CharacterResearchResult(
        name=name,
        canonical_title=name,
        summary="",
        source="none",
        source_url="",
        fetched_at=_utc_now_iso(),
        aliases=[],
        found=False,
    )


async def research_character_background(
    name: str,
    *,
    force: bool = False,
    timeout_sec: float | None = None,
    max_chars: int | None = None,
    cache_dir: Path | str | None = None,
    client: httpx.AsyncClient | None = None,
    fetcher: FetcherFn | None = None,
    use_cache: bool = True,
) -> CharacterResearchResult:
    """Look up real-world or canon background info for a character/entity.

    Always returns a ``CharacterResearchResult`` and never raises network errors.
    """
    cleaned_name = _WHITESPACE_RE.sub(" ", str(name or "").strip())
    if not cleaned_name:
        return CharacterResearchResult(
            name="",
            canonical_title="",
            summary="",
            source="none",
            source_url="",
            fetched_at=_utc_now_iso(),
            aliases=[],
            found=False,
        )

    if not force and not _is_enabled():
        return CharacterResearchResult(
            name=cleaned_name,
            canonical_title=cleaned_name,
            summary="",
            source="none",
            source_url="",
            fetched_at=_utc_now_iso(),
            aliases=[],
            found=False,
        )

    effective_timeout = (
        _default_timeout_sec() if timeout_sec is None else max(0.01, float(timeout_sec))
    )
    effective_max_chars = (
        _default_max_chars() if max_chars is None else max(50, int(max_chars))
    )
    effective_cache_dir = (
        Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    )

    if use_cache and not force:
        cached = _read_cache(effective_cache_dir, cleaned_name)
        if cached is not None:
            return CharacterResearchResult(
                name=cleaned_name,
                canonical_title=cached.canonical_title or cleaned_name,
                summary=_clean_text(cached.summary, max_chars=effective_max_chars),
                source="cache" if cached.found else "none",
                source_url=cached.source_url,
                fetched_at=cached.fetched_at,
                aliases=list(cached.aliases),
                found=cached.found,
            )

    async def _run_lookup() -> CharacterResearchResult:
        if fetcher is not None:
            fetched = await fetcher(cleaned_name, effective_timeout, effective_max_chars)
            if fetched is not None:
                fetched.summary = _clean_text(fetched.summary, max_chars=effective_max_chars)
                return fetched
            return CharacterResearchResult(
                name=cleaned_name,
                canonical_title=cleaned_name,
                summary="",
                source="none",
                source_url="",
                fetched_at=_utc_now_iso(),
                aliases=[],
                found=False,
            )
        return await _default_web_lookup(
            cleaned_name,
            timeout_sec=effective_timeout,
            max_chars=effective_max_chars,
            client=client,
        )

    try:
        result = await asyncio.wait_for(_run_lookup(), timeout=effective_timeout)
    except asyncio.TimeoutError:
        logger.debug("Web research timed out for %r after %.2fs", cleaned_name, effective_timeout)
        result = CharacterResearchResult(
            name=cleaned_name,
            canonical_title=cleaned_name,
            summary="",
            source="none",
            source_url="",
            fetched_at=_utc_now_iso(),
            aliases=[],
            found=False,
        )
    except Exception:
        logger.debug("Web research failed unexpectedly for %r", cleaned_name, exc_info=True)
        result = CharacterResearchResult(
            name=cleaned_name,
            canonical_title=cleaned_name,
            summary="",
            source="none",
            source_url="",
            fetched_at=_utc_now_iso(),
            aliases=[],
            found=False,
        )

    if use_cache:
        _write_cache(effective_cache_dir, cleaned_name, result)
    return result


def _extract_static_card(entity: Any) -> dict[str, Any]:
    if entity is None:
        return {}
    if isinstance(entity, Mapping):
        static = entity.get("static_card")
        if isinstance(static, Mapping):
            return dict(static)
        raw_json = entity.get("static_card_json")
        if isinstance(raw_json, str) and raw_json.strip():
            try:
                parsed = json.loads(raw_json)
                return dict(parsed) if isinstance(parsed, Mapping) else {}
            except Exception:
                return {}
        return {}

    static_attr = getattr(entity, "static_card", None)
    if isinstance(static_attr, Mapping):
        return dict(static_attr)
    raw_json = getattr(entity, "static_card_json", None)
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
            return dict(parsed) if isinstance(parsed, Mapping) else {}
        except Exception:
            return {}
    return {}


def _is_placeholder_text(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, set)):
        joined = " ".join(str(item).strip() for item in value if str(item).strip())
        return _is_placeholder_text(joined)
    text = _WHITESPACE_RE.sub(" ", str(value).strip())
    if not text:
        return True
    if text.casefold() in _PLACEHOLDER_VALUES:
        return True
    return False


def entity_lacks_background(
    entity: Mapping[str, Any] | Any | None,
    *,
    force: bool = False,
    min_chars: int = DEFAULT_MIN_BACKGROUND_CHARS,
) -> bool:
    """Return True when an entity needs external background research."""
    if entity is None:
        return True

    static_card = _extract_static_card(entity)
    if not force and bool(static_card.get("research_attempted")):
        return False

    external_bg = static_card.get("external_background")
    if not _is_placeholder_text(external_bg):
        return False

    combined_parts: list[str] = []
    for field_name in _BACKGROUND_STATIC_FIELDS:
        raw_val = static_card.get(field_name)
        if _is_placeholder_text(raw_val):
            continue
        if isinstance(raw_val, (list, tuple)):
            text = " ".join(
                str(item).strip() for item in raw_val if not _is_placeholder_text(item)
            )
        else:
            text = _WHITESPACE_RE.sub(" ", str(raw_val).strip())
        if text:
            combined_parts.append(text)

    total_length = sum(len(part) for part in combined_parts)
    return total_length < min_chars


def needs_background_research(
    entity: Mapping[str, Any] | Any | None,
    *,
    force: bool = False,
    min_chars: int = DEFAULT_MIN_BACKGROUND_CHARS,
) -> bool:
    """Alias for ``entity_lacks_background``."""
    return entity_lacks_background(entity, force=force, min_chars=min_chars)


def _strip_candidate_noise(raw: str) -> str:
    candidate = _WHITESPACE_RE.sub(" ", str(raw or "").strip())
    candidate = candidate.strip(" \t\r\n.,，。！？!?：:；;、（）()[]【】“”\"'‘’「」『』《》<>")
    if not candidate:
        return ""
    if _CJK_CHARS_RE.search(candidate) and not _LATIN_CHARS_RE.search(candidate):
        trimmed = _CHINESE_BOUNDARY_CUT_RE.sub("", candidate).strip()
        if len(trimmed) >= 2:
            candidate = trimmed
    return candidate.strip()


def _is_valid_candidate_name(name: str, *, strict_english: bool = False) -> bool:
    if not name:
        return False
    if len(name) < 2 or len(name) > 40:
        return False
    if any(ch.isdigit() for ch in name) and not _LATIN_CHARS_RE.search(name):
        return False
    folded = name.casefold()
    if folded in _STOPWORDS:
        return False
    if _CJK_CHARS_RE.search(name):
        if len(name) > 10 and not _LATIN_CHARS_RE.search(name):
            return False
        if any(punct in name for punct in ("，", "。", "！", "？", "：", "；", "、", "\n")):
            return False
        if _CJK_NOISE_PREFIX_RE.match(name):
            return False
        if any(token in name for token in _CJK_NON_NAME_CONTAINS):
            return False
        return True
    if _LATIN_CHARS_RE.search(name):
        words = name.split()
        if strict_english and len(words) == 1 and not _CAMEL_OR_BRAND_NAME_RE.fullmatch(name):
            return False
        if all(word.casefold() in _STOPWORDS for word in words):
            return False
        return True
    return False


def extract_candidate_names(
    user_message: str,
    known_names: Iterable[str] = (),
    director_unknown_names: Iterable[str] = (),
    *,
    max_candidates: int | None = None,
) -> list[str]:
    """Extract probable unknown character/entity names that merit web lookup.

    Priority order:
    1. Explicit ``/research <name>`` command arguments.
    2. Names flagged by Director (``plan.unknown_entities`` or ``entrances``).
    3. Heuristic character mentions in ``user_message`` (work+character, intro
       cues, quoted names, capitalized English names).
    """
    limit = (
        _default_max_per_turn() if max_candidates is None else max(0, int(max_candidates))
    )
    if limit == 0:
        return []

    known_keys = {
        normalize_research_key(item)
        for item in known_names
        if str(item or "").strip()
    }
    ordered: list[str] = []
    seen_keys: set[str] = set()

    def _add(raw_name: str, *, allow_known: bool = False, strict_english: bool = False) -> None:
        cleaned = _strip_candidate_noise(raw_name)
        if not _is_valid_candidate_name(cleaned, strict_english=strict_english):
            return
        key = normalize_research_key(cleaned)
        if not allow_known and key in known_keys:
            return
        if key in seen_keys:
            return
        if _is_primarily_latin(cleaned) and " " not in cleaned:
            for existing in ordered:
                if _is_primarily_latin(existing) and key in existing.casefold().split():
                    return
        seen_keys.add(key)
        ordered.append(cleaned)

    text = str(user_message or "")

    for match in _SLASH_RESEARCH_RE.finditer(text):
        arg_block = match.group(1).strip()
        for part in re.split(r"[、，,;；|]+", arg_block):
            _add(part, allow_known=True)

    for entry in director_unknown_names:
        if isinstance(entry, Mapping):
            raw_entry = str(entry.get("name") or entry.get("canonical_name") or "").strip()
        else:
            raw_entry = str(entry or "").strip()
        if raw_entry:
            _add(raw_entry)

    for match in _WORK_CHARACTER_RE.finditer(text):
        _add(match.group(1))

    for match in _INTRO_CUE_RE.finditer(text):
        _add(match.group(1))

    for match in _QUOTED_NAME_RE.finditer(text):
        quoted = match.group(1).strip()
        if len(quoted) <= 16:
            _add(quoted)

    for match in _CAP_ENGLISH_NAME_RE.finditer(text):
        _add(match.group(1), strict_english=True)

    for match in _CAMEL_OR_BRAND_NAME_RE.finditer(text):
        _add(match.group(1))

    for match in _SINGLE_ENGLISH_AFTER_CUE_RE.finditer(text):
        _add(match.group(1))

    return ordered[:limit]


def extract_unknown_candidates(
    user_message: str,
    known_names: Iterable[str] = (),
    director_unknown_names: Iterable[str] = (),
    *,
    max_candidates: int | None = None,
) -> list[str]:
    """Alias for ``extract_candidate_names``."""
    return extract_candidate_names(
        user_message,
        known_names=known_names,
        director_unknown_names=director_unknown_names,
        max_candidates=max_candidates,
    )


def _derive_identity_snippet(summary: str, canonical_title: str) -> str:
    text = _WHITESPACE_RE.sub(" ", summary.strip())
    if not text:
        return ""
    for sep in ("。", ".", "；", ";"):
        idx = text.find(sep)
        if 8 <= idx <= 120:
            return text[:idx].strip()
    if len(text) <= 100:
        return text
    snippet = text[:100].rstrip(" ,，、；;:")
    return snippet if snippet != canonical_title else ""


async def research_and_enrich_entities(
    db: Any,
    session_id: int,
    names: Sequence[str],
    *,
    canon_store: Any = None,
    force: bool = False,
    timeout_sec: float | None = None,
    max_chars: int | None = None,
    cache_dir: Path | str | None = None,
    client: httpx.AsyncClient | None = None,
    fetcher: FetcherFn | None = None,
    turn_number: int | None = None,
    max_per_turn: int | None = None,
) -> list[CharacterResearchResult]:
    """Research missing entity backgrounds concurrently and enrich CanonStore."""
    if not names:
        return []
    if not force and not _is_enabled():
        return []

    effective_timeout = (
        _default_timeout_sec() if timeout_sec is None else max(0.01, float(timeout_sec))
    )
    effective_max_chars = (
        _default_max_chars() if max_chars is None else max(50, int(max_chars))
    )
    effective_limit = (
        len(names)
        if force and max_per_turn is None
        else (_default_max_per_turn() if max_per_turn is None else max(0, int(max_per_turn)))
    )

    cleaned_names = _dedupe_preserve_order(names)
    if effective_limit <= 0:
        return []

    work_items: list[tuple[str, Any | None]] = []
    for candidate_name in cleaned_names:
        existing_entity: Any | None = None
        if canon_store is not None and db is not None:
            try:
                existing_entity = await canon_store.resolve_entity(
                    db, session_id, candidate_name
                )
            except Exception:
                logger.debug(
                    "CanonStore.resolve_entity failed for %r (session=%s)",
                    candidate_name,
                    session_id,
                    exc_info=True,
                )
                existing_entity = None

        if (
            not force
            and existing_entity is not None
            and not entity_lacks_background(existing_entity)
        ):
            continue

        work_items.append((candidate_name, existing_entity))
        if len(work_items) >= effective_limit:
            break

    if not work_items:
        return []

    async def _lookup_one(target_name: str) -> CharacterResearchResult:
        return await research_character_background(
            target_name,
            force=force,
            timeout_sec=effective_timeout,
            max_chars=effective_max_chars,
            cache_dir=cache_dir,
            client=client,
            fetcher=fetcher,
        )

    tasks = [_lookup_one(target_name) for target_name, _ in work_items]
    try:
        raw_results = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True),
            timeout=effective_timeout + 0.25,
        )
    except asyncio.TimeoutError:
        logger.debug("Overall web research batch timed out after %.2fs", effective_timeout)
        raw_results = [
            CharacterResearchResult(
                name=target_name,
                canonical_title=target_name,
                summary="",
                source="none",
                source_url="",
                fetched_at=_utc_now_iso(),
                aliases=[],
                found=False,
            )
            for target_name, _ in work_items
        ]

    final_results: list[CharacterResearchResult] = []
    for (target_name, existing_entity), outcome in zip(work_items, raw_results):
        if isinstance(outcome, BaseException):
            logger.debug("Web research task failed for %r", target_name, exc_info=outcome)
            result = CharacterResearchResult(
                name=target_name,
                canonical_title=target_name,
                summary="",
                source="none",
                source_url="",
                fetched_at=_utc_now_iso(),
                aliases=[],
                found=False,
            )
        else:
            result = outcome

        final_results.append(result)

        if canon_store is None or db is None:
            continue

        try:
            if result.found and result.summary:
                existing_static = _extract_static_card(existing_entity)
                static_patch: dict[str, Any] = {
                    "external_background": result.summary,
                    "external_source": result.source,
                    "external_url": result.source_url,
                    "research_attempted": True,
                }
                if _is_placeholder_text(existing_static.get("identity")):
                    derived_identity = _derive_identity_snippet(
                        result.summary,
                        result.canonical_title,
                    )
                    if derived_identity:
                        static_patch["identity"] = derived_identity

                merged_aliases = list(result.aliases)
                canonical_for_upsert = (
                    existing_entity.canonical_name
                    if existing_entity is not None
                    else target_name
                )
                if (
                    result.canonical_title
                    and normalize_research_key(result.canonical_title)
                    != normalize_research_key(canonical_for_upsert)
                ):
                    merged_aliases.append(result.canonical_title)
                if (
                    normalize_research_key(target_name)
                    != normalize_research_key(canonical_for_upsert)
                ):
                    merged_aliases.append(target_name)

                await canon_store.upsert_entity(
                    db,
                    session_id,
                    canonical_name=canonical_for_upsert,
                    aliases=_dedupe_preserve_order(merged_aliases),
                    static_card=static_patch,
                    turn_number=turn_number,
                )
            elif existing_entity is not None:
                await canon_store.upsert_entity(
                    db,
                    session_id,
                    canonical_name=existing_entity.canonical_name,
                    static_card={"research_attempted": True},
                    turn_number=turn_number,
                )
        except Exception:
            logger.debug(
                "Failed persisting web research into CanonStore for %r",
                target_name,
                exc_info=True,
            )

    return final_results


def format_research_context(
    results: Sequence[CharacterResearchResult],
    *,
    max_total_chars: int = 1800,
) -> str:
    """Format found background results into a concise prompt reference block."""
    found_items = [item for item in results if item.found and item.summary]
    if not found_items:
        return ""

    header = "[外部背景参考（仅用于补充人物基础资料，若与本故事已发生设定冲突，一律以本故事真相为准）]"
    lines = [header]
    used_chars = len(header)

    for item in found_items:
        title_part = item.name or item.canonical_title
        if (
            item.canonical_title
            and normalize_research_key(item.canonical_title)
            != normalize_research_key(title_part)
        ):
            title_part = f"{title_part}（{item.canonical_title}）"

        source_tag = f"[{item.source}]" if item.source and item.source != "none" else ""
        alias_tag = f" 别名：{' / '.join(item.aliases[:3])}。" if item.aliases else ""
        entry = f"- {title_part}{source_tag}：{alias_tag}{item.summary}"

        if used_chars + len(entry) + 1 > max_total_chars:
            remaining = max_total_chars - used_chars - 1
            if remaining <= 24:
                break
            entry = _clean_text(entry, max_chars=remaining)
            lines.append(entry)
            break

        lines.append(entry)
        used_chars += len(entry) + 1

    return "\n".join(lines) if len(lines) > 1 else ""
