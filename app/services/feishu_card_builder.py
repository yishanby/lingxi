"""Modular Feishu CardKit / Interactive Card builders for V3 transport layers.

Usable by both the async HTTP webhook router (`app/routers/feishu.py`) and the
synchronous WebSocket worker (`app/services/feishu_ws_worker.py`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

_SCENE_MODE_LABELS: dict[str, tuple[str, str]] = {
    "plot": ("📖 剧情推进", "violet"),
    "daily": ("☕ 日常互动", "turquoise"),
    "conflict": ("⚔️ 紧张冲突", "orange"),
    "intimate": ("🌹 亲密情感", "carmine"),
    "auto": ("✨ 自动导演", "violet"),
}

_WRITER_ROLE_LABELS: dict[str, str] = {
    "plot_writer": "剧情写手",
    "nsfw_writer": "亲密写手",
    "director": "导演模型",
}

_OUTCOME_LABELS: dict[str, str] = {
    "critical_success": "大成功",
    "crit_success": "大成功",
    "success": "成功",
    "success_with_cost": "带代价成功",
    "partial": "勉强成功",
    "failure_with_twist": "失败（转折）",
    "fail": "失败",
    "crit_fail": "大失败",
}

_PACING_LABELS: dict[str, str] = {
    "calm": "平稳",
    "rising": "升温",
    "climax": "高潮",
    "aftermath": "余波",
}


def _coerce_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        dumped = dump()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    return {}


def normalize_action_suggestions(
    suggestions: Sequence[Any] | None,
    *,
    limit: int = 3,
) -> list[dict[str, str]]:
    """Normalize up to `limit` action suggestions into `{label, action}` dicts."""
    if not suggestions:
        return []
    normalized: list[dict[str, str]] = []
    seen_actions: set[str] = set()
    for item in suggestions:
        if isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            label = text[:20] + ("…" if len(text) > 20 else "")
            action_text = text
        else:
            raw = _coerce_mapping(item)
            action_text = str(
                raw.get("action") or raw.get("text") or raw.get("label") or ""
            ).strip()
            label = str(raw.get("label") or action_text).strip()
        if not action_text or not label:
            continue
        if action_text in seen_actions:
            continue
        seen_actions.add(action_text)
        normalized.append({"label": label[:32], "action": action_text})
        if len(normalized) >= limit:
            break
    return normalized


def format_dice_banner(dice_result: Any) -> str:
    """Format a compact single-line dice check banner for Feishu markdown."""
    data = _coerce_mapping(dice_result)
    if not data:
        return ""
    skill = str(data.get("skill") or data.get("stat") or "").strip()
    action = str(data.get("action") or data.get("reason") or "").strip()
    subject = f"[{skill}] {action}".strip() if (skill and action) else (skill or action or "行动检定")
    roll = data.get("roll")
    modifier = int(data.get("modifier") or 0)
    total = data.get("total")
    dc = data.get("difficulty") if data.get("difficulty") is not None else data.get("dc")
    outcome = str(data.get("outcome") or "").strip().lower()
    outcome_cn = _OUTCOME_LABELS.get(outcome, outcome or "完成")

    mod_part = ""
    if modifier > 0:
        mod_part = f"+{modifier}"
    elif modifier < 0:
        mod_part = str(modifier)

    roll_part = ""
    if roll is not None and total is not None:
        if dc is not None:
            roll_part = f"（d20={roll}{mod_part} → {total} / DC {dc}）"
        else:
            roll_part = f"（d20={roll}{mod_part} → {total}）"
    return f"🎲 检定结果: {subject} — **{outcome_cn}**{roll_part}"


def format_scene_badge(
    *,
    scene_mode: str | None = None,
    writer_role: str | None = None,
    escalated_to_nsfw: bool = False,
    token_usage: Mapping[str, Any] | None = None,
) -> str:
    """Format a compact footer badge string for scene mode, writer role, and tokens."""
    parts: list[str] = []
    mode_key = (scene_mode or "").strip().lower()
    if mode_key:
        label, _ = _SCENE_MODE_LABELS.get(mode_key, (f"🎬 {mode_key}", "violet"))
        parts.append(label)
    role_key = (writer_role or "").strip().lower()
    if role_key:
        role_label = _WRITER_ROLE_LABELS.get(role_key, role_key)
        if escalated_to_nsfw:
            role_label = f"{role_label} (自动切换)"
        parts.append(f"✍️ {role_label}")
    if isinstance(token_usage, Mapping):
        total = int(token_usage.get("total_tokens") or 0)
        prompt = int(token_usage.get("prompt_tokens") or 0)
        completion = int(token_usage.get("completion_tokens") or 0)
        if total or prompt or completion:
            parts.append(f"💡 Token: {total:,} (输入 {prompt:,} / 输出 {completion:,})")
    return " · ".join(parts)


def build_character_selection_card(
    characters: Sequence[Mapping[str, Any]],
    *,
    title: str = "🎭 选择角色",
    prompt_text: str = "选择一个角色开始 RP 对话：",
    placeholder: str = "选择角色...",
    include_confirm_button: bool = False,
) -> dict[str, Any]:
    """Build an interactive character picker card."""
    options = [
        {"text": {"tag": "plain_text", "content": str(c["name"])}, "value": str(c["id"])}
        for c in list(characters)[:20]
    ]
    actions: list[dict[str, Any]] = [
        {
            "tag": "select_static",
            "placeholder": {"tag": "plain_text", "content": placeholder},
            "options": options,
            "value": {"action": "select_character"},
        }
    ]
    if include_confirm_button:
        actions.append(
            {
                "tag": "button",
                "text": {"tag": "plain_text", "content": "Confirm"},
                "type": "primary",
                "value": {"action": "confirm_character"},
            }
        )
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": title},
            "template": "purple",
        },
        "elements": [
            {
                "tag": "div",
                "text": {"tag": "lark_md", "content": prompt_text},
            },
            {
                "tag": "action",
                "actions": actions,
            },
        ],
    }


def build_streaming_card_json(
    char_name: str,
    *,
    template: str = "violet",
    initial_content: str = "┃",
    summary: str = "[生成中...]",
) -> dict[str, Any]:
    """Build a CardKit 2.0 streaming card payload."""
    return {
        "schema": "2.0",
        "config": {
            "streaming_mode": True,
            "summary": {"content": summary},
            "streaming_config": {
                "print_frequency_ms": {"default": 50},
                "print_step": {"default": 1},
            },
        },
        "header": {
            "title": {"tag": "plain_text", "content": char_name},
            "template": template,
        },
        "body": {
            "elements": [
                {"tag": "markdown", "content": initial_content, "element_id": "content"},
            ]
        },
    }


def build_action_buttons_element(
    action_suggestions: Sequence[Any] | None,
    *,
    limit: int = 3,
) -> dict[str, Any] | None:
    """Build a Feishu card `action` element containing up to 3 clickable suggestion buttons."""
    normalized = normalize_action_suggestions(action_suggestions, limit=limit)
    if not normalized:
        return None
    buttons = [
        {
            "tag": "button",
            "text": {"tag": "plain_text", "content": item["label"]},
            "type": "primary" if idx == 0 else "default",
            "value": {
                "action": "suggest_action",
                "text": item["action"],
                "label": item["label"],
            },
        }
        for idx, item in enumerate(normalized)
    ]
    return {"tag": "action", "actions": buttons}


def build_reply_card(
    char_name: str,
    content: str,
    *,
    action_suggestions: Sequence[Any] | None = None,
    dice_result: Any = None,
    scene_mode: str | None = None,
    writer_role: str | None = None,
    escalated_to_nsfw: bool = False,
    token_usage: Mapping[str, Any] | None = None,
    footer_note: str = "",
) -> dict[str, Any]:
    """Build a character reply interactive card with optional V3 enhancements."""
    mode_key = (scene_mode or "").strip().lower()
    _, template = _SCENE_MODE_LABELS.get(mode_key, ("", "violet"))

    elements: list[dict[str, Any]] = []
    dice_banner = format_dice_banner(dice_result)
    if dice_banner:
        elements.append(
            {
                "tag": "div",
                "text": {"tag": "lark_md", "content": dice_banner},
            }
        )
        elements.append({"tag": "hr"})

    elements.append(
        {
            "tag": "div",
            "text": {"tag": "lark_md", "content": content},
        }
    )

    action_el = build_action_buttons_element(action_suggestions)
    if action_el is not None:
        elements.append({"tag": "hr"})
        elements.append(action_el)

    badge_parts: list[str] = []
    scene_badge = format_scene_badge(
        scene_mode=scene_mode,
        writer_role=writer_role,
        escalated_to_nsfw=escalated_to_nsfw,
        token_usage=token_usage,
    )
    if scene_badge:
        badge_parts.append(scene_badge)
    if footer_note.strip():
        badge_parts.append(footer_note.strip())
    if badge_parts:
        elements.append(
            {
                "tag": "note",
                "elements": [
                    {
                        "tag": "plain_text",
                        "content": " | ".join(badge_parts),
                    }
                ],
            }
        )

    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": char_name},
            "template": template,
        },
        "elements": elements,
    }


def build_action_suggestions_card(
    action_suggestions: Sequence[Any],
    *,
    scene_mode: str | None = None,
    writer_role: str | None = None,
    escalated_to_nsfw: bool = False,
    title: str = "🎯 推荐下一步行动",
) -> dict[str, Any] | None:
    """Build a compact follow-up card with clickable action suggestion buttons."""
    action_el = build_action_buttons_element(action_suggestions)
    if action_el is None:
        return None
    mode_key = (scene_mode or "").strip().lower()
    _, template = _SCENE_MODE_LABELS.get(mode_key, ("", "indigo"))
    elements: list[dict[str, Any]] = [action_el]
    badge = format_scene_badge(
        scene_mode=scene_mode,
        writer_role=writer_role,
        escalated_to_nsfw=escalated_to_nsfw,
    )
    if badge:
        elements.append(
            {
                "tag": "note",
                "elements": [{"tag": "plain_text", "content": badge}],
            }
        )
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": title},
            "template": template,
        },
        "elements": elements,
    }


def build_hud_card(
    hud: Mapping[str, Any] | Any,
    *,
    char_name: str | None = None,
) -> dict[str, Any]:
    """Build a structured Feishu interactive card displaying the V3 world-state HUD."""
    data = _coerce_mapping(hud)
    branch = str(data.get("branch_id") or data.get("branch") or "main")
    turn_number = int(data.get("turn_number") or 0)
    in_game_time = str(data.get("in_game_time") or "未知")
    location = str(data.get("location") or "未知")
    scene_mode = str(data.get("scene_mode") or "plot").lower()
    forced_mode = str(data.get("forced_mode") or "auto").lower()
    pacing_phase = str(data.get("pacing_phase") or "calm").lower()
    stagnation_count = int(data.get("stagnation_count") or 0)
    writer_role = str(data.get("writer_role") or "plot_writer")

    mode_label, template = _SCENE_MODE_LABELS.get(scene_mode, (scene_mode, "blue"))
    pacing_cn = _PACING_LABELS.get(pacing_phase, pacing_phase)
    title_prefix = f"{char_name} · " if char_name else ""
    title = f"🧭 {title_prefix}世界状态 HUD（{branch} · 第 {turn_number} 回合）"

    summary_lines = [
        f"**⏰ 时间**：{in_game_time}　｜　**📍 地点**：{location}",
        f"**🎬 场景模式**：{mode_label}（锁定：{forced_mode}）　｜　**📈 节奏**：{pacing_cn}（停滞 {stagnation_count} 回合）",
    ]

    elements: list[dict[str, Any]] = [
        {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(summary_lines)}}
    ]

    present = [
        _coerce_mapping(entity)
        for entity in (data.get("present_entities") or [])
        if _coerce_mapping(entity)
    ]
    if present:
        entity_lines = ["**👥 在场角色**"]
        for entity in present[:8]:
            name = str(entity.get("canonical_name") or entity.get("name") or "").strip()
            if not name:
                continue
            dynamic = _coerce_mapping(entity.get("dynamic_state"))
            details = [
                f"{label}：{dynamic[key]}"
                for key, label in (
                    ("mood", "心情"),
                    ("outfit", "穿着"),
                    ("physical_state", "状态"),
                    ("current_goal", "意图"),
                )
                if dynamic.get(key)
            ]
            suffix = f"（{'；'.join(details)}）" if details else ""
            entity_lines.append(f"- {name}{suffix}")
        elements.append({"tag": "hr"})
        elements.append(
            {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(entity_lines)}}
        )

    arcs = [
        _coerce_mapping(arc)
        for arc in (data.get("active_arcs") or [])
        if _coerce_mapping(arc)
    ]
    if arcs:
        arc_lines = ["**📌 活跃剧情线**"]
        for arc in arcs[:5]:
            arc_title = str(arc.get("title") or "").strip()
            if not arc_title:
                continue
            arc_type = str(arc.get("arc_type") or "arc")
            stage = f" · {arc['current_stage']}" if arc.get("current_stage") else ""
            obj = f"：{arc['objective']}" if arc.get("objective") else ""
            arc_lines.append(f"- [{arc_type}] {arc_title}{stage}{obj}")
        elements.append({"tag": "hr"})
        elements.append(
            {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(arc_lines)}}
        )

    relationships = [
        _coerce_mapping(rel)
        for rel in (data.get("relationships") or [])
        if _coerce_mapping(rel)
    ]
    if relationships:
        rel_lines = ["**💞 核心关系**"]
        for rel in relationships[:5]:
            src = str(rel.get("source_name") or "").strip()
            dst = str(rel.get("target_name") or "").strip()
            if not src or not dst:
                continue
            rel_type = str(rel.get("relation_type") or "acquaintance")
            stance = f"｜{rel['stance_summary']}" if rel.get("stance_summary") else ""
            rel_lines.append(
                f"- {src} → {dst}（{rel_type}）：好感 {rel.get('affection', 50)} / "
                f"信任 {rel.get('trust', 50)} / 张力 {rel.get('tension', 20)}{stance}"
            )
        elements.append({"tag": "hr"})
        elements.append(
            {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(rel_lines)}}
        )

    inventory = [
        _coerce_mapping(item)
        for item in (data.get("inventory") or [])
        if _coerce_mapping(item) and float(_coerce_mapping(item).get("quantity") or 0) != 0.0
    ]
    if inventory:
        inv_lines = ["**🎒 随身物品与资产**"]
        for item in inventory[:8]:
            name = str(item.get("name") or item.get("item_key") or "").strip()
            if not name:
                continue
            qty = float(item.get("quantity") or 0)
            qty_str = str(int(qty)) if qty.is_integer() else f"{qty:.2f}".rstrip("0").rstrip(".")
            unit = str(item.get("unit") or "").strip()
            owner = f"（{item['owner_name']}）" if item.get("owner_name") else ""
            inv_lines.append(f"- {name}{owner}：{qty_str}{unit}")
        elements.append({"tag": "hr"})
        elements.append(
            {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(inv_lines)}}
        )

    director_notes = [str(note).strip() for note in (data.get("director_notes") or []) if str(note).strip()]
    if director_notes:
        note_lines = ["**🎬 导演指令**"] + [f"- {note}" for note in director_notes[:3]]
        elements.append({"tag": "hr"})
        elements.append(
            {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(note_lines)}}
        )

    dice_banner = format_dice_banner(data.get("last_dice_result"))
    if dice_banner:
        elements.append({"tag": "hr"})
        elements.append({"tag": "div", "text": {"tag": "lark_md", "content": dice_banner}})

    action_el = build_action_buttons_element(data.get("action_suggestions"))
    if action_el is not None:
        elements.append({"tag": "hr"})
        elements.append(action_el)

    badge = format_scene_badge(scene_mode=scene_mode, writer_role=writer_role)
    if badge:
        elements.append(
            {
                "tag": "note",
                "elements": [{"tag": "plain_text", "content": badge}],
            }
        )

    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": title},
            "template": template,
        },
        "elements": elements,
    }
