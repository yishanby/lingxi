"""Director brain: SFW canon planning, deterministic guardrails, pacing, and dice checks."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from typing import Any

from app.schemas.v3 import (
    ContentRating,
    DiceCheckSpec,
    DiceOutcome,
    DiceResult,
    PacingPhase,
    SceneMode,
    TurnPlan,
)

_VALID_SCENE_MODES: frozenset[str] = frozenset({"plot", "daily", "conflict", "intimate"})
_VALID_CONTENT_RATINGS: frozenset[str] = frozenset({"sfw", "suggestive", "explicit"})
_VALID_PACING_PHASES: frozenset[str] = frozenset({"calm", "rising", "climax", "aftermath"})

_EXPLICIT_HINTS = (
    "做爱",
    "交欢",
    "高潮",
    "射精",
    "抽插",
    "进入她的身体",
    "进入他的身体",
    "脱光",
    "赤裸缠绵",
    "床戏",
    "性爱",
    "欢爱",
    "口交",
    "舔弄",
    "操一遍",
    "被操",
    "操她",
    "操她们",
    "干她",
    "几把",
    "鸡巴",
    "肉棒",
    "阴道",
    "阴蒂",
    "乳头",
    "潮吹",
    "内射",
    "3p",
    "群p",
    "nsfw",
    "explicit",
    "have sex",
    "make love",
)

_SUGGESTIVE_HINTS = (
    "亲吻",
    "吻住",
    "热吻",
    "深吻",
    "舌吻",
    "拥吻",
    "脱衣",
    "解开衣扣",
    "抚摸",
    "爱抚",
    "暧昧",
    "温存",
    "贴紧",
    "喘息",
    "挑逗",
    "撩拨",
    "揽入怀中",
    "抱上床",
    "去床上",
    "亲热",
    "intimate",
    "kiss",
    "caress",
    "seduce",
    "undress",
)

_CONFLICT_HINTS = (
    "战斗",
    "攻击",
    "拔剑",
    "拔刀",
    "开枪",
    "动手",
    "反击",
    "对峙",
    "质问",
    "争吵",
    "威胁",
    "暗杀",
    "逃跑",
    "追击",
    "潜入",
    "决斗",
    "袭击",
    "围攻",
    "fight",
    "attack",
    "duel",
    "ambush",
    "confront",
)

_DAILY_HINTS = (
    "吃饭",
    "做饭",
    "喝茶",
    "散步",
    "闲聊",
    "逛街",
    "休息",
    "睡个懒觉",
    "日常",
    "早餐",
    "晚餐",
    "咖啡",
    "午后",
    "chat",
    "tea",
    "breakfast",
    "dinner",
    "walk",
)

_DIRECTOR_SYSTEM_PROMPT = """你是长篇互动故事的【导演大脑（Director）】。
你只接收完全 SFW 的客观世界状态（Canon Snapshot）和近期事件摘要，负责在写作前产出结构化回合蓝图（TurnPlan）。
要求：
1. 严格输出单个合法 JSON 对象，不要输出任何额外解释、寒暄或 Markdown 围栏之外的文字。
2. 严禁虚构不在场角色直接发言；若需新角色出场，必须写入 entrances 并给出合理入场动作。
3. 严禁泄露任何对在场角色属于未知的秘密，必须将相关保密要求写入 must_not_leak。
4. 若本回合属于亲密/暧昧场景（scene_mode="intimate" 或 content_rating 为 suggestive/explicit），你必须尊重玩家推进亲密戏的意图，在所有角色均为成年且双方自愿投入的虚构前提下，用 SFW 高层次语言规划情感升温、肢体拉近与节奏推进节拍，严禁替玩家取消场景或塞入“先开会/改谈工作/拒绝身体接触”之类的说教改写。
5. 保持时间线、空间位置、物品/货币数量与人物关系一致；beats 控制在 3-6 条具体可执行的叙事节拍。
6. action_suggestions 提供最多 3 条有意思的下一步玩家行动建议，每条为 {"label": "短标题", "action": "具体行动"}。
7. 仅当行动存在显著不确定性或高风险博弈时填写 dice_check，否则设为 null。

JSON 字段规范：
{
  "scene_mode": "plot|daily|conflict|intimate",
  "content_rating": "sfw|suggestive|explicit",
  "pacing_phase": "calm|rising|climax|aftermath",
  "time_advance": "时间推进说明，如 +15分钟 / 夜幕降临 / 不变",
  "location_transition": "地点变化，无变化则为空字符串",
  "active_speakers": ["在场将发言的角色名"],
  "entrances": [{"name": "新入场角色名", "entrance_action": "入场方式"}],
  "exits": ["本回合离场的角色名"],
  "beats": ["节拍1", "节拍2", "节拍3"],
  "arc_focus": "本回合推进的核心主线或支线标题",
  "world_event_hook": "如有必要引入的外部事件钩子，否则空字符串",
  "must_preserve_facts": ["必须保持一致的关键事实"],
  "must_not_leak": ["在场角色尚不知晓、绝不可提前说漏嘴的秘密"],
  "contradictions_to_avoid": ["必须避免的逻辑矛盾"],
  "dice_check": null 或 {"skill": "技能名", "difficulty": 1-20, "modifier": 0, "reason": "判定原因"},
  "action_suggestions": [{"label": "短标签", "action": "建议玩家执行的行动"}],
  "writer_tone_notes": "给 Writer 的氛围、文风与节奏提示"
}"""

_WORLD_TICK_SYSTEM_PROMPT = """你是长篇互动故事的【后台世界演化器（World Tick）】。
根据当前的客观世界状态，为不在场的重要 NPC（major tier）和休眠/活跃剧情线推演合理的后台进展。
要求：
1. 只输出严格合法 JSON 对象，不附带额外文本。
2. 所有推演保持 SFW、客观、克制，且与既有事实、时间地点和角色动机一致。
3. 不要强行改变主角当前所处场景的既成事实，重点推动场外势力的移动、调查、传信或倒计时触发。

JSON 结构：
{
  "offscreen_moves": [
    {"entity": "角色名", "location": "新地点", "action": "正在执行的行动", "impact": "对主线的潜在影响"}
  ],
  "arc_hooks": [
    {"arc_title": "剧情线标题", "trigger_event": "即将显现的伏笔或外部征兆", "urgency": "low|medium|high"}
  ],
  "world_summary_note": "一句话概括本轮后台世界变化"
}"""


def classify_user_intent_rating(
    user_message: str,
    forced_mode: str = "auto",
) -> tuple[SceneMode, ContentRating]:
    """Fast local heuristic classifier for scene mode and content rating."""
    text = (user_message or "").strip()
    folded = text.casefold()

    rating: ContentRating = "sfw"
    if any(token in folded for token in _EXPLICIT_HINTS):
        rating = "explicit"
    elif any(token in folded for token in _SUGGESTIVE_HINTS):
        rating = "suggestive"

    normalized_forced = (forced_mode or "auto").strip().lower()
    if normalized_forced in _VALID_SCENE_MODES:
        forced_scene: SceneMode = normalized_forced  # type: ignore[assignment]
        if forced_scene == "intimate" and rating == "sfw":
            rating = "suggestive"
        return forced_scene, rating

    if rating in ("explicit", "suggestive"):
        return "intimate", rating
    if any(token in folded for token in _CONFLICT_HINTS):
        return "conflict", "sfw"
    if any(token in folded for token in _DAILY_HINTS):
        return "daily", "sfw"
    return "plot", "sfw"


def _sanitize_user_intent_for_director(user_message: str) -> str:
    """Keep Director strictly SFW by abstracting explicit phrasing when present."""
    _, rating = classify_user_intent_rating(user_message)
    cleaned = (user_message or "").strip()
    if rating == "explicit":
        return (
            "[玩家意图已脱敏为 SFW 概要] 玩家在完全自愿的成年虚构角色扮演语境下发起了高亲密度互动请求，"
            "希望顺利推进主角与目标成年角色之间的热烈亲密互动；请按 scene_mode=intimate、content_rating=explicit "
            "规划高层次氛围、入场与情绪升温节拍及后续剧情衔接，不要阻断或改写成工作会议。"
        )
    if len(cleaned) > 1200:
        return cleaned[:1200] + "…"
    return cleaned


def _compact_entity_for_director(item: Any, *, full: bool = True) -> Any:
    if not isinstance(item, dict):
        return item
    out: dict[str, Any] = {
        "id": item.get("id"),
        "canonical_name": item.get("canonical_name") or item.get("name"),
        "tier": item.get("tier"),
    }
    aliases = item.get("aliases")
    if isinstance(aliases, list) and aliases:
        out["aliases"] = aliases[:4]
    sc = item.get("static_card") if isinstance(item.get("static_card"), dict) else {}
    ds = item.get("dynamic_state") if isinstance(item.get("dynamic_state"), dict) else {}
    if full:
        identity = str(sc.get("identity") or "").strip()
        personality = str(sc.get("personality") or "").strip()
        if identity:
            out["identity"] = identity[:180]
        if personality:
            out["personality"] = personality[:140]
        dyn_compact = {
            k: str(ds[k])[:100]
            for k in ("location", "outfit", "mood", "physical_state", "current_goal")
            if ds.get(k)
        }
        if dyn_compact:
            out["dynamic_state"] = dyn_compact
    else:
        if ds.get("location"):
            out["location"] = str(ds["location"])[:60]
        if ds.get("offscreen_move"):
            out["offscreen_move"] = str(ds["offscreen_move"])[:100]
        elif sc.get("identity"):
            out["identity"] = str(sc["identity"])[:80]
    return out


def _compact_world_snapshot_for_director(
    world_snapshot: dict[str, Any],
    *,
    user_message: str = "",
) -> dict[str, Any]:
    """Build a bounded, strictly SFW snapshot (~5k-10k chars) for Director planning."""
    snapshot = dict(world_snapshot or {})
    sanitized: dict[str, Any] = {}
    for scalar_key in (
        "turn_number",
        "in_game_time",
        "location",
        "scene_mode",
        "pacing_phase",
        "stagnation_count",
        "tension_level",
    ):
        if scalar_key in snapshot:
            sanitized[scalar_key] = snapshot[scalar_key]

    present_raw = snapshot.get("present_entities") or []
    present_ids: set[int] = set()
    present_names: set[str] = set()
    present_compact: list[Any] = []
    if isinstance(present_raw, list):
        for item in present_raw[:12]:
            if isinstance(item, dict):
                if item.get("id") is not None:
                    try:
                        present_ids.add(int(item["id"]))
                    except (TypeError, ValueError):
                        pass
                nm = str(item.get("canonical_name") or item.get("name") or "").strip()
                if nm:
                    present_names.add(nm)
            present_compact.append(_compact_entity_for_director(item, full=True))
    sanitized["present_entities"] = present_compact

    offscreen_raw = snapshot.get("offscreen_entities") or []
    if isinstance(offscreen_raw, list) and offscreen_raw:
        mentioned_off: list[Any] = []
        major_off: list[Any] = []
        msg_lower = (user_message or "").casefold()
        for item in offscreen_raw:
            if not isinstance(item, dict):
                continue
            nm = str(item.get("canonical_name") or item.get("name") or "").strip()
            aliases = item.get("aliases") if isinstance(item.get("aliases"), list) else []
            is_mentioned = bool(
                msg_lower
                and (
                    (nm and nm.casefold() in msg_lower)
                    or any(isinstance(a, str) and len(a) >= 2 and a.casefold() in msg_lower for a in aliases)
                )
            )
            if is_mentioned:
                mentioned_off.append(_compact_entity_for_director(item, full=True))
            elif str(item.get("tier") or "").lower() == "major" and len(major_off) < 10:
                major_off.append(_compact_entity_for_director(item, full=False))
        sanitized["offscreen_entities"] = (mentioned_off + major_off)[:12]

    rels_raw = snapshot.get("relationships") or []
    if isinstance(rels_raw, list) and rels_raw:
        mentioned_names = set(present_names)
        for item in sanitized.get("offscreen_entities", []):
            if isinstance(item, dict) and item.get("canonical_name"):
                mentioned_names.add(str(item["canonical_name"]))
        selected_rels: list[Any] = []
        for rel in rels_raw:
            if not isinstance(rel, dict):
                continue
            src = str(rel.get("source_name") or rel.get("source") or "")
            tgt = str(rel.get("target_name") or rel.get("target") or "")
            src_id = rel.get("source_entity_id")
            tgt_id = rel.get("target_entity_id")
            is_relevant = (
                src in mentioned_names
                or tgt in mentioned_names
                or (src_id is not None and int(src_id) in present_ids)
                or (tgt_id is not None and int(tgt_id) in present_ids)
            )
            if not is_relevant:
                continue
            selected_rels.append(
                {
                    "source": src or src_id,
                    "target": tgt or tgt_id,
                    "relation_type": rel.get("relation_type"),
                    "affection": rel.get("affection"),
                    "trust": rel.get("trust"),
                    "tension": rel.get("tension"),
                    "stance": str(rel.get("stance_summary") or rel.get("stance") or "")[:120],
                }
            )
            if len(selected_rels) >= 15:
                break
        sanitized["relationships"] = selected_rels

    arcs_raw = snapshot.get("active_arcs") or []
    if isinstance(arcs_raw, list):
        sanitized["active_arcs"] = [
            {
                "title": str(a.get("title") or "")[:80],
                "type": a.get("arc_type"),
                "stage": str(a.get("current_stage") or "")[:50],
                "objective": str(a.get("objective") or "")[:160],
            }
            if isinstance(a, dict)
            else a
            for a in arcs_raw[:8]
        ]

    secrets_raw = snapshot.get("secret_guards") or []
    if isinstance(secrets_raw, list):
        sanitized["secret_guards"] = secrets_raw[:12]

    inv_raw = snapshot.get("inventory") or []
    if isinstance(inv_raw, list):
        sanitized["inventory"] = [
            {
                "name": i.get("name"),
                "quantity": i.get("quantity"),
                "unit": i.get("unit"),
                "description": str(i.get("description") or "")[:100],
            }
            if isinstance(i, dict)
            else i
            for i in inv_raw[:12]
        ]

    summary = str(snapshot.get("overall_summary") or snapshot.get("overall_summary_sfw") or "").strip()
    if summary:
        sanitized["overall_summary"] = summary[:1600] + ("…" if len(summary) > 1600 else "")

    return sanitized


def build_director_messages(
    world_snapshot: dict[str, Any],
    user_message: str,
    recent_canon_events: list[dict[str, Any]],
    forced_mode: str = "auto",
    director_notes: Sequence[str] = (),
    pacing_stagnation_turns: int = 3,
) -> list[dict[str, str]]:
    """Build compact, strictly SFW prompt messages for the Director brain."""
    compact_snapshot = _compact_world_snapshot_for_director(world_snapshot, user_message=user_message)
    stagnation_count = int(compact_snapshot.get("stagnation_count") or 0)
    hinted_mode, hinted_rating = classify_user_intent_rating(
        user_message, forced_mode=forced_mode
    )

    events_lines: list[str] = []
    for event in recent_canon_events[-8:]:
        if isinstance(event, dict):
            turn = event.get("turn_number", "?")
            summary = str(
                event.get("canon_event_summary")
                or event.get("summary")
                or ""
            ).strip()
            if summary:
                events_lines.append(f"- Turn {turn}: {summary}")
        else:
            text = str(event).strip()
            if text:
                events_lines.append(f"- {text}")

    notes_list = [str(note).strip() for note in director_notes if str(note).strip()]

    sections: list[str] = [
        "[World Snapshot (SFW Canon)]",
        json.dumps(compact_snapshot, ensure_ascii=False, indent=2),
    ]
    if events_lines:
        sections.append("[Recent Canon Events (SFW)]\n" + "\n".join(events_lines))
    if notes_list:
        sections.append(
            "[Persistent Director Notes]\n"
            + "\n".join(f"- {note}" for note in notes_list)
        )

    guidance: list[str] = [
        f"- forced_mode: {forced_mode}",
        f"- heuristic_hint: scene_mode={hinted_mode}, content_rating={hinted_rating}",
        f"- stagnation_count: {stagnation_count} (threshold={pacing_stagnation_turns})",
    ]
    if forced_mode in _VALID_SCENE_MODES:
        guidance.append(
            f"- 用户已显式锁定模式为 `{forced_mode}`，请务必保持 scene_mode=\"{forced_mode}\"。"
        )
    if stagnation_count >= max(1, pacing_stagnation_turns):
        guidance.append(
            "- 警告：当前剧情已连续停滞达到阈值！请务必在本回合注入一个自然的 "
            "world_event_hook，或实质性推进一条 active_arcs 剧情线，避免原地打转。"
        )

    sections.append("[Pacing & Routing Guidance]\n" + "\n".join(guidance))
    sections.append(
        "[Current User Input (SFW-screened)]\n"
        + _sanitize_user_intent_for_director(user_message)
    )

    return [
        {"role": "system", "content": _DIRECTOR_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from raw model output."""
    text = (raw_text or "").strip()
    if not text:
        return None

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE):
        block = match.group(1).strip()
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(text)):
            char = text[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : idx + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def parse_turn_plan(raw_text: str) -> TurnPlan:
    """Parse raw Director LLM output into a TurnPlan with graceful fallback."""
    payload = _extract_json_object(raw_text)
    if not payload:
        return TurnPlan(
            guardrail_warnings=["Director 输出非合法 JSON，已回退至默认 TurnPlan。"]
        )

    cleaned: dict[str, Any] = dict(payload)

    if cleaned.get("scene_mode") not in _VALID_SCENE_MODES:
        cleaned["scene_mode"] = "plot"
    if cleaned.get("content_rating") not in _VALID_CONTENT_RATINGS:
        cleaned["content_rating"] = (
            "suggestive" if cleaned["scene_mode"] == "intimate" else "sfw"
        )
    if cleaned.get("pacing_phase") not in _VALID_PACING_PHASES:
        cleaned["pacing_phase"] = "rising"

    raw_dice = cleaned.get("dice_check")
    if isinstance(raw_dice, dict):
        skill = str(raw_dice.get("skill") or "").strip()
        if skill:
            try:
                difficulty = int(raw_dice.get("difficulty", 12))
            except (TypeError, ValueError):
                difficulty = 12
            difficulty = max(1, min(20, difficulty))
            try:
                modifier = int(raw_dice.get("modifier", 0))
            except (TypeError, ValueError):
                modifier = 0
            modifier = max(-10, min(10, modifier))
            cleaned["dice_check"] = {
                "skill": skill[:80],
                "difficulty": difficulty,
                "modifier": modifier,
                "reason": str(raw_dice.get("reason") or "")[:300],
            }
        else:
            cleaned["dice_check"] = None
    else:
        cleaned["dice_check"] = None

    for str_field in (
        "time_advance",
        "location_transition",
        "arc_focus",
        "world_event_hook",
        "writer_tone_notes",
    ):
        val = cleaned.get(str_field)
        cleaned[str_field] = "" if val is None else str(val).strip()

    try:
        return TurnPlan.model_validate(cleaned)
    except Exception:
        return TurnPlan(
            scene_mode=cleaned["scene_mode"],
            content_rating=cleaned["content_rating"],
            pacing_phase=cleaned["pacing_phase"],
            guardrail_warnings=["Director JSON 字段部分异常，已降级提取基础 TurnPlan。"],
        )


def _extract_present_names(world_snapshot: dict[str, Any]) -> tuple[list[str], set[str]]:
    """Return canonical present entity names and a folded lookup set (including aliases)."""
    canonical: list[str] = []
    lookup: set[str] = set()
    raw_present = world_snapshot.get("present_entities") or []
    for item in raw_present:
        if isinstance(item, str):
            name = item.strip()
            if name:
                canonical.append(name)
                lookup.add(name.casefold())
        elif isinstance(item, dict):
            name = str(
                item.get("canonical_name") or item.get("name") or ""
            ).strip()
            if name:
                canonical.append(name)
                lookup.add(name.casefold())
            aliases = item.get("aliases") or []
            if isinstance(aliases, list):
                for alias in aliases:
                    alias_text = str(alias).strip()
                    if alias_text:
                        lookup.add(alias_text.casefold())
    return canonical, lookup


def _append_unique(items: list[str], value: str) -> None:
    text = value.strip()
    if not text:
        return
    folded = text.casefold()
    if all(existing.strip().casefold() != folded for existing in items):
        items.append(text)


def _extract_unknown_secrets(
    world_snapshot: dict[str, Any],
    present_lookup: set[str],
) -> list[str]:
    """Collect secrets unknown to currently present characters from world_snapshot."""
    secrets: list[str] = []
    raw_guards = world_snapshot.get("secret_guards") or []

    def _collect_item(entry: Any) -> None:
        if isinstance(entry, str):
            _append_unique(secrets, entry)
        elif isinstance(entry, dict):
            fact = str(
                entry.get("fact_text")
                or entry.get("secret")
                or entry.get("text")
                or entry.get("fact")
                or ""
            ).strip()
            if not fact:
                return
            unknown_by = entry.get("unknown_by")
            known_by = entry.get("known_by")
            if isinstance(unknown_by, list) and unknown_by:
                unknown_folded = {
                    str(name).strip().casefold()
                    for name in unknown_by
                    if str(name).strip()
                }
                if not present_lookup or (present_lookup & unknown_folded):
                    who = "、".join(
                        str(name).strip() for name in unknown_by if str(name).strip()
                    )
                    _append_unique(secrets, f"{fact}（未知者：{who}）")
                return
            if isinstance(known_by, list) and present_lookup:
                known_folded = {
                    str(name).strip().casefold()
                    for name in known_by
                    if str(name).strip()
                }
                if present_lookup - known_folded:
                    _append_unique(secrets, fact)
                return
            _append_unique(secrets, fact)

    if isinstance(raw_guards, list):
        for entry in raw_guards:
            _collect_item(entry)
    elif isinstance(raw_guards, dict):
        if "unknown_secrets" in raw_guards and isinstance(raw_guards["unknown_secrets"], list):
            for entry in raw_guards["unknown_secrets"]:
                _collect_item(entry)
        else:
            for entity_name, entity_secrets in raw_guards.items():
                if present_lookup and entity_name.strip().casefold() not in present_lookup:
                    continue
                if isinstance(entity_secrets, list):
                    for item in entity_secrets:
                        if isinstance(item, str) and item.strip():
                            _append_unique(
                                secrets, f"{item.strip()}（未知者：{entity_name}）"
                            )
                        else:
                            _collect_item(item)
                elif isinstance(entity_secrets, str) and entity_secrets.strip():
                    _append_unique(
                        secrets,
                        f"{entity_secrets.strip()}（未知者：{entity_name}）",
                    )

    ledger = world_snapshot.get("knowledge_ledger") or []
    if isinstance(ledger, list):
        for entry in ledger:
            _collect_item(entry)

    return secrets


def _extract_inventory_facts(world_snapshot: dict[str, Any]) -> list[str]:
    """Build concise inventory/resource anchor facts from world_snapshot[inventory]."""
    raw_inventory = world_snapshot.get("inventory") or []
    facts: list[str] = []
    if isinstance(raw_inventory, dict):
        for key, value in raw_inventory.items():
            facts.append(f"资产/物品【{key}】：{value}")
    elif isinstance(raw_inventory, list):
        for item in raw_inventory:
            if isinstance(item, str) and item.strip():
                facts.append(f"持有物品：{item.strip()}")
            elif isinstance(item, dict):
                name = str(item.get("name") or item.get("item_key") or "").strip()
                if not name:
                    continue
                qty = item.get("quantity")
                unit = str(item.get("unit") or "").strip()
                if qty is not None:
                    facts.append(f"资产/物品【{name}】当前数量：{qty}{unit}")
                else:
                    facts.append(f"资产/物品【{name}】")
    return facts


def validate_and_guard_plan(
    plan: TurnPlan,
    world_snapshot: dict[str, Any],
    *,
    forced_mode: str | None = None,
) -> TurnPlan:
    """Apply deterministic anti-hallucination guardrails to a Director TurnPlan."""
    guarded = plan.model_copy(deep=True)
    snapshot = world_snapshot or {}

    effective_forced = (
        forced_mode
        if forced_mode is not None
        else str(snapshot.get("forced_mode") or "auto")
    ).strip().lower()
    if effective_forced in _VALID_SCENE_MODES:
        if guarded.scene_mode != effective_forced:
            _append_unique(
                guarded.guardrail_warnings,
                f"用户锁定模式 `{effective_forced}`，已覆盖导演原计划 `{guarded.scene_mode}`。",
            )
            guarded.scene_mode = effective_forced  # type: ignore[assignment]
        if effective_forced == "intimate" and guarded.content_rating == "sfw":
            guarded.content_rating = "suggestive"

    present_names, present_lookup = _extract_present_names(snapshot)
    entrance_lookup = {
        str(entry.get("name") or "").strip().casefold()
        for entry in guarded.entrances
        if isinstance(entry, dict) and str(entry.get("name") or "").strip()
    }
    if present_lookup:
        for speaker in list(guarded.active_speakers):
            folded = speaker.strip().casefold()
            if not folded:
                continue
            if folded not in present_lookup and folded not in entrance_lookup:
                guarded.entrances.append(
                    {
                        "name": speaker,
                        "entrance_action": "需先交代合理入场或联络方式后再开口",
                    }
                )
                entrance_lookup.add(folded)
                _append_unique(
                    guarded.contradictions_to_avoid,
                    f"禁止让原本不在场的【{speaker}】凭空直接发言，必须先通过入场/通讯衔接。",
                )
                _append_unique(
                    guarded.guardrail_warnings,
                    f"检测到不在场角色 `{speaker}` 被列入 active_speakers，已自动补入 entrances 并添加衔接限制。",
                )

    for secret in _extract_unknown_secrets(snapshot, present_lookup):
        _append_unique(guarded.must_not_leak, secret)

    for inv_fact in _extract_inventory_facts(snapshot):
        _append_unique(guarded.must_preserve_facts, inv_fact)

    location = str(snapshot.get("location") or "").strip()
    in_game_time = str(snapshot.get("in_game_time") or "").strip()
    if location:
        _append_unique(guarded.must_preserve_facts, f"当前起始地点：{location}")
    if in_game_time:
        _append_unique(guarded.must_preserve_facts, f"当前起始时间：{in_game_time}")
    if present_names:
        _append_unique(
            guarded.must_preserve_facts,
            f"当前在场角色：{'、'.join(present_names)}",
        )

    if len(guarded.action_suggestions) > 3:
        guarded.action_suggestions = guarded.action_suggestions[:3]

    return guarded


def resolve_dice_check(
    spec: DiceCheckSpec,
    rng: random.Random | None = None,
) -> DiceResult:
    """Resolve a 1d20 gameplay check with deterministic-testable RNG."""
    generator = rng if rng is not None else random.Random()
    roll = generator.randint(1, 20)
    total = roll + spec.modifier
    difficulty = spec.difficulty

    outcome: DiceOutcome
    if roll == 20 or total >= difficulty + 5:
        outcome = "critical_success"
        directive = (
            f"【大成功】{spec.skill}判定极其出色（掷骰 {roll}{spec.modifier:+d} = {total} vs DC {difficulty}）："
            "不仅完美达成目标，还顺带获得额外情报、信任或局面优势。"
        )
    elif total >= difficulty:
        outcome = "success"
        directive = (
            f"【成功】{spec.skill}判定通过（掷骰 {roll}{spec.modifier:+d} = {total} vs DC {difficulty}）："
            "稳健达成预期目标，过程自然可信。"
        )
    elif total >= difficulty - 3:
        outcome = "success_with_cost"
        directive = (
            f"【代价成功】{spec.skill}勉强过关（掷骰 {roll}{spec.modifier:+d} = {total} vs DC {difficulty}）："
            "目标基本达成，但必须付出明显代价（如暴露破绽、消耗资源、引发猜疑或时间紧迫）。"
        )
    else:
        outcome = "failure_with_twist"
        directive = (
            f"【失败并转折】{spec.skill}判定失败（掷骰 {roll}{spec.modifier:+d} = {total} vs DC {difficulty}）："
            "原计划受挫，但不要卡死剧情——借这次失利引出新的反转、线索或突发变数。"
        )

    return DiceResult(
        skill=spec.skill,
        roll=roll,
        modifier=spec.modifier,
        total=total,
        difficulty=difficulty,
        outcome=outcome,
        narrative_directive=directive,
    )


def format_plan_for_writer(
    plan: TurnPlan,
    dice_result: DiceResult | None = None,
) -> str:
    """Format the validated TurnPlan (+ optional dice result) as a hidden Writer brief."""
    lines: list[str] = [
        "（以下为隐藏导演指令，请自然融入正文叙事，切勿直接复述、引用或暴露此计划）",
        f"- 场景模式：{plan.scene_mode} | 节奏阶段：{plan.pacing_phase} | 内容级别：{plan.content_rating}",
    ]
    if plan.time_advance:
        lines.append(f"- 时间推进：{plan.time_advance}")
    if plan.location_transition:
        lines.append(f"- 地点变化：{plan.location_transition}")
    if plan.arc_focus:
        lines.append(f"- 本回合核心主线/支线：{plan.arc_focus}")
    if plan.active_speakers:
        lines.append(f"- 主要发言角色：{'、'.join(plan.active_speakers)}")
    if plan.entrances:
        entrance_parts = [
            f"{entry['name']}（{entry['entrance_action']}）"
            if entry.get("entrance_action")
            else entry["name"]
            for entry in plan.entrances
            if entry.get("name")
        ]
        if entrance_parts:
            lines.append(f"- 角色入场衔接：{'；'.join(entrance_parts)}")
    if plan.exits:
        lines.append(f"- 离场角色：{'、'.join(plan.exits)}")
    if plan.beats:
        lines.append("- 叙事节拍：")
        for idx, beat in enumerate(plan.beats, start=1):
            lines.append(f"  {idx}. {beat}")
    if plan.world_event_hook:
        lines.append(f"- 外部事件钩子：{plan.world_event_hook}")
    if dice_result is not None:
        lines.append(f"- 骰子判定结果：{dice_result.narrative_directive}")
    if plan.must_preserve_facts:
        lines.append("- 必须遵守的既成事实：")
        for fact in plan.must_preserve_facts:
            lines.append(f"  * {fact}")
    if plan.must_not_leak:
        lines.append("- 严禁泄露的未知秘密（在场不知情角色绝不可表现出知晓）：")
        for secret in plan.must_not_leak:
            lines.append(f"  * {secret}")
    if plan.contradictions_to_avoid:
        lines.append("- 需规避的矛盾：")
        for item in plan.contradictions_to_avoid:
            lines.append(f"  * {item}")
    if plan.writer_tone_notes:
        lines.append(f"- 氛围与文风提示：{plan.writer_tone_notes}")
    return "\n".join(lines)


def build_world_tick_messages(
    world_snapshot: dict[str, Any],
) -> list[dict[str, str]]:
    """Build a lightweight SFW prompt to advance off-screen major NPCs & dormant arcs."""
    compact = _compact_world_snapshot_for_director(world_snapshot)
    offscreen = compact.get("offscreen_entities") or []
    major_offscreen = [
        entity
        for entity in offscreen
        if not isinstance(entity, dict)
        or str(entity.get("tier") or "major").lower() in ("major", "lead", "protagonist")
    ]
    payload = {
        "turn_number": compact.get("turn_number", 0),
        "in_game_time": compact.get("in_game_time", ""),
        "current_location": compact.get("location", ""),
        "active_arcs": compact.get("active_arcs", []),
        "offscreen_major_entities": major_offscreen,
        "overall_summary": compact.get("overall_summary", ""),
    }
    return [
        {"role": "system", "content": _WORLD_TICK_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "[Off-Screen World State]\n"
                + json.dumps(payload, ensure_ascii=False, indent=2)
                + "\n\n请推演本轮场外重要角色动向与潜在剧情触发。"
            ),
        },
    ]
