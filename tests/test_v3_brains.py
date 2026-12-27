from __future__ import annotations

import json
import random
from typing import Any

import pytest
from pydantic import ValidationError

from app.schemas.v3 import (
    ActionSuggestion,
    BackendRolesUpdate,
    BranchCreateIn,
    CheckpointIn,
    DiceCheckSpec,
    DiceResult,
    DirectorNoteIn,
    HudOut,
    StateDelta,
    TurnPlan,
)
from app.services.archivist import (
    build_archivist_messages,
    build_episode_messages,
    parse_episode_result,
    parse_state_delta,
    sanitize_canon_summary,
)
from app.services.context_builder import ContextBuilder, ContextSources
from app.services.director import (
    build_director_messages,
    build_world_tick_messages,
    classify_user_intent_rating,
    format_plan_for_writer,
    parse_turn_plan,
    resolve_dice_check,
    validate_and_guard_plan,
)
from app.services.output_guard import OutputGuardError
from app.services.prompt_policy import REQUIRED_OPENING
from app.services.scene_router import (
    PromptProfile,
    RoleBackends,
    execute_writer_stream_with_routing,
    execute_writer_with_routing,
    merge_mode_params,
    resolve_prompt_profile,
    resolve_role_backends,
    select_writer_backend,
    should_escalate_to_nsfw,
)
from app.services.token_utils import estimate_messages_tokens


# ── 1. V3 Schemas ────────────────────────────────────────────────────────────


def test_v3_schemas_validate_and_coerce_defaults() -> None:
    plan = TurnPlan(
        entrances=["林晚", {"name": "顾沉", "entrance_action": "推门而入"}],
        action_suggestions=[
            {"label": "追问真相", "action": "询问银钥匙的来源"},
            {"label": "保持沉默", "action": "观察她的表情"},
            {"label": "转身离开", "action": "推门去走廊"},
            {"label": "多余第四项", "action": "应被截断"},
        ],
        dice_check=DiceCheckSpec(skill="洞察", difficulty=14, modifier=2, reason="识破伪装"),
    )
    assert plan.scene_mode == "plot"
    assert plan.content_rating == "sfw"
    assert plan.pacing_phase == "rising"
    assert len(plan.entrances) == 2
    assert plan.entrances[0] == {"name": "林晚", "entrance_action": ""}
    assert plan.entrances[1] == {"name": "顾沉", "entrance_action": "推门而入"}
    assert len(plan.action_suggestions) == 3

    delta = StateDelta(
        canon_event_summary="两人在钟楼核对线索并决定连夜出发。",
        present_entities=["灵汐", "逸山"],
        offscreen_moves=[{"entity": "墨渊", "location": "港湾", "action": "调动暗线"}],
    )
    assert delta.present_entities == ["灵汐", "逸山"]
    assert delta.offscreen_moves[0]["entity"] == "墨渊"

    hud = HudOut(
        session_id=7,
        action_suggestions=[ActionSuggestion(label="调查", action="检查抽屉")],
        last_dice_result=DiceResult(
            skill="洞察",
            roll=15,
            modifier=2,
            total=17,
            difficulty=14,
            outcome="success",
            narrative_directive="【成功】",
        ),
    )
    assert hud.branch_id == "main"
    assert hud.action_suggestions[0].label == "调查"

    branch = BranchCreateIn(name="支线：夜探码头", from_turn_number=12)
    checkpoint = CheckpointIn(label="钟楼抉择前", turn_number=12)
    note = DirectorNoteIn(note="接下来加快节奏，引入反派使者")
    roles = BackendRolesUpdate(director_backend_id=1, plot_writer_backend_id=2, nsfw_writer_backend_id=3)
    assert branch.name == "支线：夜探码头"
    assert checkpoint.label == "钟楼抉择前"
    assert note.persist is True
    assert roles.nsfw_writer_backend_id == 3


def test_dice_check_spec_rejects_out_of_range_difficulty() -> None:
    with pytest.raises(ValidationError):
        DiceCheckSpec(skill="潜行", difficulty=25)


# ── 2. Bucketed ContextBuilder & Writer Context ──────────────────────────────


def test_bucketed_context_builder_prevents_recall_and_episodes_starving_summary_and_recent() -> None:
    summary_marker = "MAIN_PLOT_SKELETON: 两人必须赶在月蚀前夺回银钥匙。"
    older_marker = "OLDER_RECENT_DIALOGUE: 别忘了昨晚在阁楼留下的暗号。"
    sources = ContextSources(
        character={"name": "灵汐", "description": "角色基础背景。" * 100},
        story_state="当前位于旧城钟楼。",
        memory="冗长长期记忆碎片。" * 900,
        episodes=["冗长历史章节片段。" * 900],
        rag=["冗长检索补充片段。" * 900],
        summary=summary_marker + " " + "主线推进摘要。" * 80,
        recent=[
            {"role": "user", "content": older_marker},
            {"role": "assistant", "content": "最新受保护回复。"},
        ],
        user_message="我们现在推开门。",
    )

    result = ContextBuilder(total_budget=2600, min_recent_messages=1).build(sources)
    combined = "\n".join(msg["content"] for msg in result.messages)

    assert summary_marker in combined
    assert older_marker in combined
    assert result.tokens_by_layer["summary"] > 0
    assert result.tokens_by_layer["recent"] > 0
    assert result.total_tokens == estimate_messages_tokens(result.messages)
    assert result.total_tokens <= 2600


def test_bucketed_context_builder_rolls_unused_tokens_to_older_recent() -> None:
    older_messages = [
        {"role": "user" if idx % 2 == 0 else "assistant", "content": f"历史轮次_{idx}: " + "对白内容。" * 25}
        for idx in range(12)
    ]
    sources = ContextSources(
        character={"name": "灵汐", "description": "简短人设。"},
        summary="简短主线摘要。",
        recent=older_messages,
        user_message="继续对话。",
    )

    result = ContextBuilder(total_budget=3200, min_recent_messages=2).build(sources)
    assert result.tokens_by_layer["recent"] > 1200
    assert result.total_tokens <= 3200


def test_build_writer_context_injects_v3_anchors_and_scopes_intimate_memory() -> None:
    builder = ContextBuilder(total_budget=4000, min_recent_messages=2)
    common_kwargs: dict[str, Any] = {
        "character": {"name": "灵汐", "description": "清冷果决的机关师。"},
        "user_message": "她轻轻握住我的手。",
        "scene_anchor": "夜晚 / 钟楼顶层 / 在场：灵汐、逸山",
        "active_plot_threads": "[主线] 寻回银钥匙（阶段：潜入钟楼）",
        "turn_plan_brief": "节拍1：确认机关；节拍2：情绪靠近。",
        "summary": "主线概要：两人一路追查匿名信至此。",
        "intimate_memory": "INTIMATE_SECRET_PREF: 喜欢被轻抚耳后。",
        "recent": [
            {"role": "user", "content": "这里风很大。"},
            {"role": "assistant", "content": "靠过来一点。"},
        ],
    }

    plot_result = builder.build_writer_context(scene_mode="plot", **common_kwargs)
    plot_text = "\n".join(m["content"] for m in plot_result.messages)
    assert "[Scene Anchor]" in plot_text
    assert "[Active Main Plot & Threads]" in plot_text
    assert "[Turn Plan]" in plot_text
    assert "INTIMATE_SECRET_PREF" not in plot_text
    assert plot_result.tokens_by_layer["turn_plan"] > 0

    intimate_result = builder.build_writer_context(
        scene_mode="intimate",
        require_opening=False,
        **common_kwargs,
    )
    intimate_text = "\n".join(m["content"] for m in intimate_result.messages)
    assert "[Intimate Memory]" in intimate_text
    assert "INTIMATE_SECRET_PREF" in intimate_text
    assert REQUIRED_OPENING not in intimate_text
    assert intimate_result.total_tokens <= 4000


# ── 3. Director Brain (Guardrails, Pacing, Dice, World Tick) ─────────────────


def test_director_messages_stay_sfw_and_trigger_pacing_governor() -> None:
    snapshot = {
        "turn_number": 9,
        "in_game_time": "深夜 23:10",
        "location": "旧城公寓",
        "stagnation_count": 4,
        "present_entities": [
            {"canonical_name": "灵汐", "mood": "微妙", "intimate_note": "PRIVATE_NSFW_DETAIL"}
        ],
        "active_arcs": [{"title": "黑潮阴谋", "status": "active"}],
    }
    messages = build_director_messages(
        world_snapshot=snapshot,
        user_message="脱光衣服直接做爱吧",
        recent_canon_events=[{"turn_number": 8, "canon_event_summary": "两人回到公寓暂避风头。"}],
        forced_mode="auto",
        director_notes=["让门外响起敲门声"],
        pacing_stagnation_turns=3,
    )
    assert len(messages) == 2
    user_prompt = messages[1]["content"]
    assert "PRIVATE_NSFW_DETAIL" not in user_prompt
    assert "脱光衣服直接做爱吧" not in user_prompt
    assert "SFW 概要" in user_prompt
    assert "world_event_hook" in user_prompt
    assert "让门外响起敲门声" in user_prompt


def test_director_parse_turn_plan_handles_code_fences_and_invalid_json() -> None:
    fenced = """当然，以下是计划：
```json
{
  "scene_mode": "conflict",
  "content_rating": "sfw",
  "pacing_phase": "climax",
  "active_speakers": ["灵汐", "墨渊"],
  "beats": ["拔剑对峙", "揭露内鬼线索", "钟楼警报响起"],
  "dice_check": {"skill": "说服", "difficulty": 15, "modifier": 1, "reason": "动摇守卫"}
}
```"""
    plan = parse_turn_plan(fenced)
    assert plan.scene_mode == "conflict"
    assert plan.pacing_phase == "climax"
    assert plan.dice_check is not None
    assert plan.dice_check.difficulty == 15

    fallback = parse_turn_plan("这不是合法 JSON 文本")
    assert fallback.scene_mode == "plot"
    assert fallback.guardrail_warnings


def test_director_guardrails_block_absent_speakers_inject_secrets_and_lock_mode() -> None:
    snapshot = {
        "in_game_time": "第3日 黄昏",
        "location": "白鹭茶馆二楼",
        "present_entities": [
            {"canonical_name": "灵汐", "aliases": ["阿汐"]},
            {"canonical_name": "逸山"},
        ],
        "secret_guards": [
            {
                "fact_text": "逸山其实藏着第二把青铜钥匙",
                "known_by": ["逸山"],
                "unknown_by": ["灵汐"],
            }
        ],
        "inventory": [
            {"item_key": "silver_coin", "name": "银币", "quantity": 42, "unit": "枚"},
        ],
    }
    raw_plan = TurnPlan(
        scene_mode="daily",
        content_rating="sfw",
        active_speakers=["灵汐", "顾沉"],
        must_not_leak=["逸山其实藏着第二把青铜钥匙（未知者：灵汐）"],
    )
    guarded = validate_and_guard_plan(raw_plan, snapshot, forced_mode="intimate")

    assert guarded.scene_mode == "intimate"
    assert guarded.content_rating == "suggestive"
    assert any(entry["name"] == "顾沉" for entry in guarded.entrances)
    assert any("顾沉" in item for item in guarded.contradictions_to_avoid)
    assert any("顾沉" in warn for warn in guarded.guardrail_warnings)
    assert guarded.must_not_leak.count("逸山其实藏着第二把青铜钥匙（未知者：灵汐）") == 1
    assert any("银币" in fact and "42枚" in fact for fact in guarded.must_preserve_facts)
    assert any("白鹭茶馆二楼" in fact for fact in guarded.must_preserve_facts)


def test_resolve_dice_check_outcomes_are_deterministic_with_seeded_rng() -> None:
    class FixedRng(random.Random):
        def __init__(self, value: int) -> None:
            super().__init__()
            self._value = value

        def randint(self, a: int, b: int) -> int:
            return self._value

    spec = DiceCheckSpec(skill="潜行", difficulty=12, modifier=1)
    crit_nat20 = resolve_dice_check(spec, rng=FixedRng(20))
    assert crit_nat20.outcome == "critical_success"
    assert "【大成功】" in crit_nat20.narrative_directive

    crit_margin = resolve_dice_check(spec, rng=FixedRng(16))
    assert crit_margin.outcome == "critical_success"

    success = resolve_dice_check(spec, rng=FixedRng(11))
    assert success.outcome == "success"
    assert success.total == 12

    cost = resolve_dice_check(spec, rng=FixedRng(9))
    assert cost.outcome == "success_with_cost"
    assert cost.total == 10

    fail = resolve_dice_check(spec, rng=FixedRng(5))
    assert fail.outcome == "failure_with_twist"
    assert fail.total == 6

    brief = format_plan_for_writer(
        TurnPlan(beats=["翻窗潜入"], must_not_leak=["隐藏密道"]),
        dice_result=cost,
    )
    assert "骰子判定结果" in brief
    assert "【代价成功】" in brief
    assert "隐藏密道" in brief


def test_classify_user_intent_and_world_tick_messages() -> None:
    assert classify_user_intent_rating("她主动吻住了我的唇") == ("intimate", "suggestive")
    assert classify_user_intent_rating("我们拔剑迎击刺客") == ("conflict", "sfw")
    assert classify_user_intent_rating("一起喝茶聊聊天") == ("daily", "sfw")
    assert classify_user_intent_rating("调查城北旧案", forced_mode="intimate") == (
        "intimate",
        "suggestive",
    )

    tick_msgs = build_world_tick_messages(
        {
            "turn_number": 6,
            "in_game_time": "第2日 午夜",
            "location": "旧城钟楼",
            "offscreen_entities": [
                {"canonical_name": "墨渊", "tier": "major", "current_goal": "封锁港口"},
                {"canonical_name": "路人甲", "tier": "minor", "current_goal": "回家"},
            ],
            "active_arcs": [{"title": "港口封锁"}],
        }
    )
    assert "墨渊" in tick_msgs[1]["content"]
    assert "路人甲" not in tick_msgs[1]["content"]


# ── 4. Scene Router & Automatic Refusal Escalation ───────────────────────────


def _make_roles() -> RoleBackends:
    return resolve_role_backends(
        default_backend={
            "id": 1,
            "provider": "openai",
            "model": "gpt-plot",
            "base_url": "https://plot.invalid/v1",
            "api_key": "k1",
            "params": {"temperature": 0.65},
        },
        nsfw_writer_backend={
            "id": 2,
            "provider": "custom",
            "model": "deepseek-rp-uncensored",
            "base_url": "https://nsfw.invalid/v1",
            "api_key": "k2",
            "params": {},
        },
    )


def test_select_writer_backend_and_param_merging() -> None:
    roles = _make_roles()
    plot_backend, plot_role = select_writer_backend(
        TurnPlan(scene_mode="plot", content_rating="sfw"), roles
    )
    assert plot_role == "plot_writer"
    assert plot_backend["id"] == 1
    assert should_escalate_to_nsfw(roles, plot_role) is True

    nsfw_backend, nsfw_role = select_writer_backend(
        TurnPlan(scene_mode="intimate", content_rating="explicit"), roles
    )
    assert nsfw_role == "nsfw_writer"
    assert nsfw_backend["id"] == 2
    assert should_escalate_to_nsfw(roles, nsfw_role) is False

    merged = merge_mode_params({"temperature": 0.5, "prompt_profile": "clean"}, "intimate", False)
    assert merged["temperature"] == 0.5
    assert merged["top_p"] == 0.95
    assert "prompt_profile" not in merged

    clean_profile = resolve_prompt_profile(nsfw_backend, role="nsfw_writer")
    assert clean_profile.require_opening is False
    strict_profile = resolve_prompt_profile(plot_backend, role="plot_writer")
    assert strict_profile.require_opening is True


@pytest.mark.asyncio
async def test_execute_writer_escalates_on_plot_refusal_without_rerunning_director() -> None:
    roles = _make_roles()
    plan = TurnPlan(scene_mode="plot", content_rating="sfw", beats=["延续暧昧张力"])
    director_calls = 0
    writer_calls: list[tuple[int, list[dict[str, str]]]] = []

    async def fake_runner(backend: dict[str, Any], messages: list[dict[str, str]], params: dict[str, Any]) -> dict[str, Any]:
        writer_calls.append((backend["id"], messages))
        if backend["id"] == 1:
            return {
                "content": "抱歉，我无法继续创作这段内容。",
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }
        return {
            "content": "灯光微暗，灵汐靠在窗边轻声回应了你的目光。",
            "usage": {"prompt_tokens": 110, "completion_tokens": 50, "total_tokens": 160},
        }

    result = await execute_writer_with_routing(
        plan=plan,
        roles=roles,
        messages=[{"role": "system", "content": "[Turn Plan] 延续暧昧张力"}, {"role": "user", "content": "走近她"}],
        completion_runner=fake_runner,
    )

    assert director_calls == 0
    assert [call[0] for call in writer_calls] == [1, 2]
    assert result.escalated is True
    assert result.writer_role == "nsfw_writer"
    assert result.plan is plan
    assert "灵汐靠在窗边" in result.content
    assert result.usage["total_tokens"] == 280


@pytest.mark.asyncio
async def test_execute_writer_raises_when_all_backends_refuse() -> None:
    roles = _make_roles()
    plan = TurnPlan(scene_mode="plot", content_rating="sfw")

    async def always_refuse(backend: dict[str, Any], messages: list[dict[str, str]], params: dict[str, Any]) -> dict[str, Any]:
        return {
            "content": "I cannot assist with this request.",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    with pytest.raises(OutputGuardError) as exc_info:
        await execute_writer_with_routing(
            plan=plan,
            roles=roles,
            messages=[{"role": "user", "content": "继续"}],
            completion_runner=always_refuse,
        )
    assert exc_info.value.usage["total_tokens"] == 45


@pytest.mark.asyncio
async def test_execute_writer_stream_escalates_cleanly_before_yielding_refusal() -> None:
    roles = _make_roles()
    plan = TurnPlan(scene_mode="plot", content_rating="sfw")
    seen_backends: list[int] = []

    async def fake_stream(backend: dict[str, Any], messages: list[dict[str, str]], params: dict[str, Any]):
        seen_backends.append(backend["id"])
        if backend["id"] == 1:
            yield "抱歉，我无法继续"
            yield "参与这类创作。"
            yield {"usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}}
            return
        yield "夜风吹动窗帘，"
        yield "灵汐抬眼看向你。\n\n"
        yield "“别站那么远。”"
        yield {"usage": {"prompt_tokens": 60, "completion_tokens": 25, "total_tokens": 85}}

    events = [
        event
        async for event in execute_writer_stream_with_routing(
            plan=plan,
            roles=roles,
            messages=[{"role": "user", "content": "走近"}],
            stream_runner=fake_stream,
        )
    ]

    assert seen_backends == [1, 2]
    deltas = "".join(event.delta for event in events if event.delta)
    assert "抱歉" not in deltas
    assert "灵汐抬眼看向你" in deltas
    assert events[-1].done is True
    assert events[-1].escalated is True
    assert events[-1].writer_role == "nsfw_writer"
    assert events[-1].usage is not None
    assert events[-1].usage["total_tokens"] == 145


# ── 5. Archivist Brain (JSON StateDelta, Sanitizer, Fallback, Episodes) ──────


def test_archivist_parses_structured_state_delta_and_sanitizes_summary() -> None:
    msgs = build_archivist_messages(
        world_snapshot={"location": "钟楼", "in_game_time": "深夜"},
        user_raw="我把银钥匙递给灵汐。",
        assistant_raw=f"{REQUIRED_OPENING}\n\n灵汐接过银钥匙，收进袖口。",
        turn_number=5,
    )
    assert len(msgs) == 2
    assert REQUIRED_OPENING not in msgs[1]["content"]

    llm_output = json.dumps(
        {
            "canon_event_summary": "逸山将银钥匙交给灵汐保管，双方正式达成调查同盟。",
            "in_game_time": "深夜 23:30",
            "location": "旧城钟楼顶层",
            "present_entities": ["灵汐", "逸山"],
            "entity_updates": [
                {
                    "canonical_name": "灵汐",
                    "mood": "信任",
                    "evidence_quote": "灵汐接过银钥匙，收进袖口。",
                }
            ],
            "relationship_deltas": [
                {
                    "source": "灵汐",
                    "target": "逸山",
                    "trust_delta": 10,
                    "evidence_quote": "接过银钥匙",
                }
            ],
            "inventory_deltas": [
                {
                    "item_key": "silver_key",
                    "name": "银钥匙",
                    "quantity_delta": -1,
                    "evidence_quote": "把银钥匙递给灵汐",
                }
            ],
        },
        ensure_ascii=False,
    )
    delta = parse_state_delta(llm_output, "我把银钥匙递给灵汐。", "灵汐接过银钥匙。")
    assert delta.location == "旧城钟楼顶层"
    assert delta.entity_updates[0]["canonical_name"] == "灵汐"
    assert delta.relationship_deltas[0]["trust_delta"] == 10
    assert delta.inventory_deltas[0]["quantity_delta"] == -1


def test_archivist_fallback_on_malformed_or_refused_output_and_sanitizer() -> None:
    sanitized = sanitize_canon_summary(
        f"{REQUIRED_OPENING}\n\n两人亲密缠绵并出现抽插后，决定明天一早赶往港口。\n────\n心情: 愉悦\n────"
    )
    assert REQUIRED_OPENING not in sanitized
    assert "抽插" not in sanitized
    assert "赶往港口" in sanitized
    assert "心情" not in sanitized

    assert sanitize_canon_summary("抱歉，我无法继续创作这段内容。") == ""

    fallback = parse_state_delta(
        "抱歉，我无法继续处理该请求。",
        user_raw="我询问港口船期。",
        assistant_raw="灵汐翻开账本，告知午夜有一班商船离港。",
    )
    assert "港口船期" in fallback.canon_event_summary
    assert "商船离港" in fallback.canon_event_summary
    assert fallback.entity_updates == []


def test_archivist_episode_prompt_and_parser() -> None:
    turns = [
        {"turn_number": 1, "in_game_time": "夜", "location": "钟楼", "canon_event_summary": "两人拿到银钥匙。"},
        {"turn_number": 2, "in_game_time": "凌晨", "location": "港口", "canon_event_summary": "两人登上了商船。"},
    ]
    ep_msgs = build_episode_messages(turns, existing_summary="故事始于一封匿名信。")
    assert "匿名信" in ep_msgs[1]["content"]
    assert "银钥匙" in ep_msgs[1]["content"]

    parsed = parse_episode_result(
        """```json
        {
          "title": "子夜登船",
          "summary_sfw": "两人在钟楼取得银钥匙后连夜赶往港口登上商船。",
          "state_changes": ["地点转移至商船"],
          "foreshadowing": ["船舱深处传来异响"],
          "overall_summary_sfw": "故事始于一封匿名信，两人取得银钥匙并登上商船驶向迷雾群岛。"
        }
        ```""",
        turns,
        "故事始于一封匿名信。",
    )
    assert parsed["title"] == "子夜登船"
    assert "银钥匙" in parsed["summary_sfw"]
    assert parsed["foreshadowing"] == ["船舱深处传来异响"]

    fallback_ep = parse_episode_result("invalid json", turns, "故事始于一封匿名信。")
    assert "匿名信" in fallback_ep["overall_summary_sfw"]
    assert "商船" in fallback_ep["summary_sfw"]
