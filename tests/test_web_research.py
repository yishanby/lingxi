"""Offline unit and CanonStore integration tests for app.services.web_research."""

from __future__ import annotations

import asyncio
import datetime
import json
from pathlib import Path
from urllib.parse import unquote

import httpx
import pytest
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.models.tables import Base, Character, Session
from app.services.canon_store import CanonStore
from app.services.db_migrations import migrate_database
from app.services.web_research import (
    NEGATIVE_CACHE_TTL_SECONDS,
    POSITIVE_CACHE_TTL_SECONDS,
    CharacterResearchResult,
    _cache_file_path,
    entity_lacks_background,
    extract_candidate_names,
    format_research_context,
    needs_background_research,
    research_and_enrich_entities,
    research_character_background,
)


async def _setup_canon_db(
    tmp_path: Path,
    name: str = "web_research_canon.db",
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession], int]:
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
            user_persona="编剧",
            messages=None,
            summary="",
            summary_up_to=0,
            status="active",
        )
        db.add(session)
        await db.commit()
        session_id = session.id

    return engine, factory, session_id


@pytest.mark.asyncio
async def test_zh_wikipedia_direct_hit_extracts_summary_and_aliases(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        assert "zh-CN" in request.headers.get("Accept-Language", "")
        if request.url.host == "zh.wikipedia.org" and "/api/rest_v1/page/summary/" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "type": "standard",
                    "title": "刘亦菲",
                    "description": "美籍华裔女演员、歌手",
                    "extract": (
                        "刘亦菲（英语：Crystal Liu，1987年8月25日—），原名安风，"
                        "曾用名刘茜美子，美籍华裔女演员与歌手，代表作包括《仙剑奇侠传》《神雕侠侣》《花木兰》等[1]。"
                    ),
                    "content_urls": {
                        "desktop": {"page": "https://zh.wikipedia.org/wiki/%E5%88%98%E4%BA%A6%E8%8F%B2"}
                    },
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await research_character_background(
            "刘亦菲",
            cache_dir=tmp_path / "cache",
            client=client,
        )

    assert result.found is True
    assert result.source == "zh.wikipedia"
    assert result.canonical_title == "刘亦菲"
    assert "仙剑奇侠传" in result.summary
    assert "[1]" not in result.summary
    assert "Crystal Liu" in result.aliases
    assert result.source_url.startswith("https://zh.wikipedia.org/wiki/")
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_zh_wikipedia_search_fallback_skips_disambiguation(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host != "zh.wikipedia.org":
            return httpx.Response(404)

        path = unquote(request.url.path)
        if path.endswith("/api/rest_v1/page/summary/热巴"):
            return httpx.Response(
                200,
                json={
                    "type": "disambiguation",
                    "title": "热巴",
                    "description": "维基媒体消歧义页",
                    "extract": "热巴可以指：藏族传统艺术形式或演员简称。",
                },
            )
        if path == "/w/api.php":
            assert request.url.params.get("list") == "search"
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {"title": "热巴"},
                            {"title": "迪丽热巴"},
                        ]
                    }
                },
            )
        if path.endswith("/api/rest_v1/page/summary/迪丽热巴"):
            return httpx.Response(
                200,
                json={
                    "type": "standard",
                    "title": "迪丽热巴",
                    "description": "中国维吾尔族女演员",
                    "extract": (
                        "迪丽热巴·迪力木拉提（英语：Dilraba Dilmurat），"
                        "中国内地女演员，毕业于上海戏剧学院，代表作有《三生三世十里桃花》《你是我的荣耀》。"
                    ),
                    "content_urls": {
                        "desktop": {"page": "https://zh.wikipedia.org/wiki/%E8%BF%AA%E4%B8%BD%E7%83%AD%E5%B7%B4"}
                    },
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await research_character_background(
            "热巴",
            cache_dir=tmp_path / "cache",
            client=client,
        )

    assert result.found is True
    assert result.source == "zh.wikipedia"
    assert result.canonical_title == "迪丽热巴"
    assert "三生三世十里桃花" in result.summary
    assert "迪丽热巴" in result.aliases


@pytest.mark.asyncio
async def test_en_wikipedia_fallback_when_zh_misses_or_latin_query(tmp_path: Path) -> None:
    visited_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        visited_hosts.append(request.url.host)
        if request.url.host == "en.wikipedia.org" and "/api/rest_v1/page/summary/" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "type": "standard",
                    "title": "Angelababy",
                    "description": "Chinese actress and model",
                    "extract": (
                        "Angela Yeung Wing, known professionally as Angelababy, "
                        "is a Hong Kong-based Chinese model, actress, and singer."
                    ),
                    "content_urls": {
                        "desktop": {"page": "https://en.wikipedia.org/wiki/Angelababy"}
                    },
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        latin_result = await research_character_background(
            "Angelababy",
            cache_dir=tmp_path / "cache",
            client=client,
        )

    assert latin_result.found is True
    assert latin_result.source == "en.wikipedia"
    assert visited_hosts == ["en.wikipedia.org"]

    # Now verify CJK query falls back from zh.wikipedia -> en.wikipedia
    visited_cjk_hosts: list[str] = []

    def cjk_fallback_handler(request: httpx.Request) -> httpx.Response:
        visited_cjk_hosts.append(request.url.host)
        if request.url.host == "zh.wikipedia.org":
            return httpx.Response(404)
        if request.url.host == "en.wikipedia.org" and request.url.path == "/w/api.php":
            return httpx.Response(
                200,
                json={"query": {"search": [{"title": "Sherlock Holmes"}]}},
            )
        if (
            request.url.host == "en.wikipedia.org"
            and request.url.path.endswith("/api/rest_v1/page/summary/Sherlock_Holmes")
        ):
            return httpx.Response(
                200,
                json={
                    "type": "standard",
                    "title": "Sherlock Holmes",
                    "extract": (
                        "Sherlock Holmes is a fictional detective created by British author "
                        "Arthur Conan Doyle, famous for his proficiency with observation and deduction."
                    ),
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(cjk_fallback_handler)) as client:
        cjk_result = await research_character_background(
            "福尔摩斯",
            cache_dir=tmp_path / "cache",
            client=client,
        )

    assert cjk_result.found is True
    assert cjk_result.source == "en.wikipedia"
    assert cjk_result.canonical_title == "Sherlock Holmes"
    assert "zh.wikipedia.org" in visited_cjk_hosts
    assert "en.wikipedia.org" in visited_cjk_hosts


@pytest.mark.asyncio
async def test_baidu_baike_and_duckduckgo_fallbacks(tmp_path: Path) -> None:
    def baike_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "baike.baidu.com":
            return httpx.Response(
                200,
                json={
                    "title": "林黛玉",
                    "desc": "古典小说《红楼梦》女主角",
                    "abstract": "林黛玉是清代作家曹雪芹长篇小说《红楼梦》中的女主角，才情出众、心思细腻，居于潇湘馆。",
                    "url": "https://baike.baidu.com/item/%E6%9E%97%E9%BB%9B%E7%8E%89",
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(baike_handler)) as client:
        baike_res = await research_character_background(
            "林黛玉",
            cache_dir=tmp_path / "cache_baike",
            client=client,
        )

    assert baike_res.found is True
    assert baike_res.source == "baidu_baike"
    assert "潇湘馆" in baike_res.summary

    def ddg_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.duckduckgo.com":
            return httpx.Response(
                200,
                json={
                    "Heading": "Geralt of Rivia",
                    "AbstractText": (
                        "Geralt of Rivia is a fictional character and the protagonist of "
                        "Andrzej Sapkowski's The Witcher series of fantasy novels."
                    ),
                    "AbstractURL": "https://duckduckgo.com/Geralt_of_Rivia",
                },
            )
        if request.url.host == "baike.baidu.com":
            return httpx.Response(200, text="<html>captcha</html>")
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(ddg_handler)) as client:
        ddg_res = await research_character_background(
            "Geralt of Rivia",
            cache_dir=tmp_path / "cache_ddg",
            client=client,
        )

    assert ddg_res.found is True
    assert ddg_res.source == "duckduckgo"
    assert "Witcher" in ddg_res.summary
    assert ddg_res.source_url == "https://duckduckgo.com/Geralt_of_Rivia"


@pytest.mark.asyncio
async def test_positive_and_negative_disk_cache_prevent_repeat_http_calls(tmp_path: Path) -> None:
    cache_dir = tmp_path / "disk_cache"
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        path = unquote(request.url.path)
        if request.url.host == "zh.wikipedia.org" and path.endswith("/api/rest_v1/page/summary/周杰伦"):
            return httpx.Response(
                200,
                json={
                    "type": "standard",
                    "title": "周杰伦",
                    "extract": "周杰伦（Jay Chou），台湾华语流行音乐男歌手、音乐制作人、演员与导演。",
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        first_hit = await research_character_background("周杰伦", cache_dir=cache_dir, client=client)
        assert first_hit.found is True
        assert first_hit.source == "zh.wikipedia"
        assert request_count == 1

        second_hit = await research_character_background("周杰伦", cache_dir=cache_dir, client=client)
        assert second_hit.found is True
        assert second_hit.source == "cache"
        assert second_hit.summary == first_hit.summary
        assert request_count == 1

        # Negative cache for nonexistent original character
        first_miss = await research_character_background("完全原创路人甲", cache_dir=cache_dir, client=client)
        assert first_miss.found is False
        assert first_miss.source == "none"
        count_after_first_miss = request_count
        assert count_after_first_miss > 1

        second_miss = await research_character_background("完全原创路人甲", cache_dir=cache_dir, client=client)
        assert second_miss.found is False
        assert second_miss.source == "none"
        assert request_count == count_after_first_miss

        # Expire negative cache entry (> 1 day old) and confirm it retries
        miss_path = _cache_file_path(cache_dir, "完全原创路人甲")
        miss_payload = json.loads(miss_path.read_text(encoding="utf-8"))
        expired_miss_dt = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
            seconds=NEGATIVE_CACHE_TTL_SECONDS + 120
        )
        miss_payload["fetched_at"] = expired_miss_dt.isoformat()
        miss_path.write_text(json.dumps(miss_payload, ensure_ascii=False), encoding="utf-8")

        third_miss = await research_character_background("完全原创路人甲", cache_dir=cache_dir, client=client)
        assert third_miss.found is False
        assert request_count > count_after_first_miss

        # Positive cache still valid at 29 days, expired at 31 days
        hit_path = _cache_file_path(cache_dir, "周杰伦")
        hit_payload = json.loads(hit_path.read_text(encoding="utf-8"))
        count_before_expiry_check = request_count
        hit_payload["fetched_at"] = (
            datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(seconds=POSITIVE_CACHE_TTL_SECONDS - 3600)
        ).isoformat()
        hit_path.write_text(json.dumps(hit_payload, ensure_ascii=False), encoding="utf-8")

        still_cached = await research_character_background("周杰伦", cache_dir=cache_dir, client=client)
        assert still_cached.source == "cache"
        assert request_count == count_before_expiry_check

        hit_payload["fetched_at"] = (
            datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(seconds=POSITIVE_CACHE_TTL_SECONDS + 3600)
        ).isoformat()
        hit_path.write_text(json.dumps(hit_payload, ensure_ascii=False), encoding="utf-8")

        refreshed = await research_character_background("周杰伦", cache_dir=cache_dir, client=client)
        assert refreshed.found is True
        assert refreshed.source == "zh.wikipedia"
        assert request_count == count_before_expiry_check + 1


@pytest.mark.asyncio
async def test_timeout_and_server_errors_degrade_gracefully(tmp_path: Path) -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "zh.wikipedia.org":
            raise httpx.ReadTimeout("simulated timeout", request=request)
        if request.url.host == "en.wikipedia.org":
            return httpx.Response(500, text="Internal Server Error")
        if request.url.host == "baike.baidu.com":
            raise httpx.ConnectError("offline", request=request)
        return httpx.Response(503, text="Service Unavailable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as client:
        res = await research_character_background(
            "断网测试人物",
            timeout_sec=0.2,
            cache_dir=tmp_path / "cache_err",
            client=client,
        )

    assert res.found is False
    assert res.source == "none"
    assert res.summary == ""

    async def slow_fetcher(name: str, timeout_sec: float, max_chars: int) -> CharacterResearchResult:
        await asyncio.sleep(1.5)
        return CharacterResearchResult(
            name=name,
            canonical_title=name,
            summary="should never arrive",
            source="zh.wikipedia",
            source_url="",
            fetched_at="",
            found=True,
        )

    timed_out = await research_character_background(
        "超时角色",
        timeout_sec=0.05,
        cache_dir=tmp_path / "cache_timeout",
        fetcher=slow_fetcher,
    )
    assert timed_out.found is False
    assert timed_out.source == "none"


def test_entity_lacks_background_rules() -> None:
    assert entity_lacks_background(None) is True
    assert needs_background_research(None) is True

    # Empty or placeholder static_card -> lacks background
    assert entity_lacks_background({"static_card": {}}) is True
    assert (
        entity_lacks_background(
            {
                "static_card": {
                    "identity": "未知",
                    "appearance": "待补充",
                    "personality": "(无)",
                    "background": "",
                }
            }
        )
        is True
    )
    assert entity_lacks_background({"static_card": {"identity": "歌手"}}) is True

    # Already has external_background -> False
    assert (
        entity_lacks_background(
            {"static_card": {"external_background": "著名华语歌手与演员，活跃于影视与乐坛。"}}
        )
        is False
    )

    # Rich established in-story static_card (>= 40 chars) -> False
    rich_entity = {
        "static_card": {
            "identity": "江南沈家大小姐，掌管家族茶庄生意",
            "appearance": "眉目如画，常穿素青色刺绣旗袍，乌发挽成低髻",
            "personality": "外柔内刚，处事沉稳敏锐",
        }
    }
    assert entity_lacks_background(rich_entity) is False

    # research_attempted=True suppresses retries unless force=True
    attempted_entity = {"static_card": {"identity": "路人", "research_attempted": True}}
    assert entity_lacks_background(attempted_entity) is False
    assert entity_lacks_background(attempted_entity, force=True) is True


def test_extract_candidate_names_priorities_and_stopword_filtering() -> None:
    # Director unknown entities / entrances take priority over heuristics
    picked = extract_candidate_names(
        "今天去找迪丽热巴吃饭，顺便聊聊杨幂",
        known_names=["林清秋"],
        director_unknown_names=[{"name": "周杰伦", "entrance_action": "推门走进"}],
        max_candidates=2,
    )
    assert picked == ["周杰伦", "迪丽热巴"]

    # Explicit /research works even when name is already known
    forced = extract_candidate_names(
        "/research 林清秋",
        known_names=["林清秋"],
    )
    assert forced == ["林清秋"]

    # Work + character, quoted names, English capitalized names
    assert extract_candidate_names("《原神》里的雷电将军登场了") == ["雷电将军"]
    assert extract_candidate_names("我们在路边遇到了「林黛玉」") == ["林黛玉"]
    assert extract_candidate_names(
        "我想认识一下Taylor Swift和Angelababy",
        max_candidates=3,
    ) == ["Taylor Swift", "Angelababy"]

    # Known names are skipped in normal heuristics
    assert extract_candidate_names("去找林清秋喝茶", known_names=["林清秋"]) == []

    # Common stopwords / generic words / ordinary phrasing never trigger spam
    assert extract_candidate_names("找朋友一起吃饭喝茶看看今天") == []
    assert extract_candidate_names("今天找个地方随便逛逛，不要去人多的地方") == []
    assert extract_candidate_names("我们待会去咖啡厅休息一下吧") == []


@pytest.mark.asyncio
async def test_research_and_enrich_entities_canon_store_integration(tmp_path: Path) -> None:
    engine, factory, session_id = await _setup_canon_db(tmp_path)
    canon_store = CanonStore(factory)
    cache_dir = tmp_path / "canon_cache"

    http_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls.append(str(request.url))
        path = unquote(request.url.path)
        if request.url.host == "zh.wikipedia.org" and path.endswith("/api/rest_v1/page/summary/迪丽热巴"):
            return httpx.Response(
                200,
                json={
                    "type": "standard",
                    "title": "迪丽热巴",
                    "description": "中国女演员",
                    "extract": (
                        "迪丽热巴（英语：Dilraba），中国内地女演员，毕业于上海戏剧学院，"
                        "代表作包括《三生三世十里桃花》《长歌行》等。"
                    ),
                    "content_urls": {
                        "desktop": {"page": "https://zh.wikipedia.org/wiki/%E8%BF%AA%E4%B8%BD%E7%83%AD%E5%B7%B4"}
                    },
                },
            )
        if request.url.host == "zh.wikipedia.org" and path.endswith("/api/rest_v1/page/summary/杨幂"):
            return httpx.Response(
                200,
                json={
                    "type": "standard",
                    "title": "杨幂",
                    "description": "中国女演员、制片人",
                    "extract": (
                        "杨幂（英语：Yang Mi），中国内地女演员及影视制片人，"
                        "代表作包括《宫锁心玉》《三生三世十里桃花》等。"
                    ),
                    "content_urls": {
                        "desktop": {"page": "https://zh.wikipedia.org/wiki/%E6%9D%A8%E5%B9%82"}
                    },
                },
            )
        return httpx.Response(404)

    try:
        async with factory() as db:
            # 1. Existing entity with in-story canon identity (short, < 40 chars):
            #    identity MUST NOT be clobbered, while external_background IS added.
            await canon_store.upsert_entity(
                db,
                session_id,
                canonical_name="迪丽热巴",
                static_card={
                    "identity": "本故事中主角的青梅竹马",
                    "personality": "古灵精怪",
                },
                turn_number=1,
            )

            # 2. Existing entity with rich canon background (>= 40 chars):
            #    MUST be skipped completely (0 HTTP requests for it).
            await canon_store.upsert_entity(
                db,
                session_id,
                canonical_name="沈清欢",
                static_card={
                    "identity": "江南沈氏茶行大当家，精明干练且心思缜密",
                    "appearance": "身姿修长，常着墨绿苏绣旗袍，眉眼带三分英气",
                    "personality": "外冷内热，重情重义，遇事极度冷静",
                },
                turn_number=1,
            )

            # 3. Existing original entity that won't be found online:
            #    MUST be marked research_attempted=True so it isn't retried.
            await canon_store.upsert_entity(
                db,
                session_id,
                canonical_name="虚构无名客",
                static_card={"identity": "未知"},
                turn_number=1,
            )
            await db.commit()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            async with factory() as db:
                results = await research_and_enrich_entities(
                    db,
                    session_id,
                    ["沈清欢", "迪丽热巴", "杨幂", "虚构无名客"],
                    canon_store=canon_store,
                    cache_dir=cache_dir,
                    client=client,
                    turn_number=2,
                    max_per_turn=3,
                )
                await db.commit()

            # 沈清欢 was skipped, so only 迪丽热巴, 杨幂, 虚构无名客 were processed
            assert [item.name for item in results] == ["迪丽热巴", "杨幂", "虚构无名客"]
            assert results[0].found is True
            assert results[1].found is True
            assert results[2].found is False

            # Prompt context formatting includes header & found entries only
            prompt_block = format_research_context(results)
            assert prompt_block.startswith(
                "[外部背景参考（仅用于补充人物基础资料，若与本故事已发生设定冲突，一律以本故事真相为准）]"
            )
            assert "迪丽热巴" in prompt_block
            assert "杨幂" in prompt_block
            assert "虚构无名客" not in prompt_block

            # Verify CanonStore state
            async with factory() as db:
                rebased = await canon_store.resolve_entity(db, session_id, "迪丽热巴")
                assert rebased is not None
                rebased_card = json.loads(rebased.static_card_json)
                assert rebased_card["identity"] == "本故事中主角的青梅竹马"
                assert rebased_card["personality"] == "古灵精怪"
                assert "三生三世十里桃花" in rebased_card["external_background"]
                assert rebased_card["external_source"] == "zh.wikipedia"
                assert rebased_card["research_attempted"] is True
                assert "Dilraba" in json.loads(rebased.aliases_json)

                # New entity 杨幂 created & enriched with derived identity
                ym = await canon_store.resolve_entity(db, session_id, "杨幂")
                assert ym is not None
                ym_card = json.loads(ym.static_card_json)
                assert "宫锁心玉" in ym_card["external_background"]
                assert ym_card["identity"]
                assert ym_card["research_attempted"] is True
                assert "Yang Mi" in json.loads(ym.aliases_json)

                # Unfound existing entity marked research_attempted=True
                unfound = await canon_store.resolve_entity(db, session_id, "虚构无名客")
                assert unfound is not None
                unfound_card = json.loads(unfound.static_card_json)
                assert unfound_card["research_attempted"] is True
                assert "external_background" not in unfound_card

            # Calling again without force skips all already-enriched / attempted entities (0 HTTP calls)
            calls_before_second_run = len(http_calls)
            async with factory() as db:
                second_results = await research_and_enrich_entities(
                    db,
                    session_id,
                    ["沈清欢", "迪丽热巴", "杨幂", "虚构无名客"],
                    canon_store=canon_store,
                    cache_dir=cache_dir,
                    client=client,
                    turn_number=3,
                    max_per_turn=4,
                )
            assert second_results == []
            assert len(http_calls) == calls_before_second_run
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_settings_disabled_and_force_and_truncation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from app.services import web_research as wr

    long_extract = (
        "爱因斯坦是出生在德国的理论物理学家，创立了狭义相对论与广义相对论。"
        "他于1921年因对理论物理学的贡献，特别是发现光电效应定律而获得诺贝尔物理学奖。"
        "他的质能等价公式被视为现代物理学最具代表性的成果之一。"
    )
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if request.url.host == "zh.wikipedia.org" and "/api/rest_v1/page/summary/" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "type": "standard",
                    "title": "阿尔伯特·爱因斯坦",
                    "extract": long_extract,
                },
            )
        return httpx.Response(404)

    cache_dir = tmp_path / "cfg_cache"
    monkeypatch.setattr(wr, "settings", SimpleNamespace(web_research_enabled=False))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        disabled = await research_character_background("爱因斯坦", cache_dir=cache_dir, client=client)
        assert disabled.found is False
        assert calls == 0

        forced = await research_character_background(
            "爱因斯坦",
            force=True,
            max_chars=80,
            cache_dir=cache_dir,
            client=client,
        )
        assert forced.found is True
        assert forced.source == "zh.wikipedia"
        assert len(forced.summary) <= 80
        assert calls == 1

        # Re-enable and confirm cache hits, then force=True bypasses cache
        monkeypatch.setattr(wr, "settings", SimpleNamespace(web_research_enabled=True))
        cached = await research_character_background("爱因斯坦", cache_dir=cache_dir, client=client)
        assert cached.source == "cache"
        assert calls == 1

        refreshed = await research_character_background(
            "爱因斯坦",
            force=True,
            cache_dir=cache_dir,
            client=client,
        )
        assert refreshed.source == "zh.wikipedia"
        assert calls == 2


def test_format_research_context_empty_and_budget_cap() -> None:
    empty = format_research_context(
        [
            CharacterResearchResult(
                name="不存在",
                canonical_title="不存在",
                summary="",
                source="none",
                source_url="",
                fetched_at="",
                found=False,
            )
        ]
    )
    assert empty == ""

    long_item = CharacterResearchResult(
        name="角色甲",
        canonical_title="角色甲全名",
        summary="这是一段很长的背景资料。" * 40,
        source="zh.wikipedia",
        source_url="https://zh.wikipedia.org/wiki/test",
        fetched_at="2026-01-01T00:00:00+00:00",
        aliases=["别名A", "别名B"],
        found=True,
    )
    formatted = format_research_context([long_item], max_total_chars=200)
    assert len(formatted) <= 200
    assert "角色甲（角色甲全名）" in formatted
    assert "别名A" in formatted
