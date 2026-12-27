"""Archivist brain: incremental JSON StateDelta extraction, SFW canon summaries, and episodes."""

from __future__ import annotations

import json
import re
from typing import Any

from app.schemas.v3 import StateDelta
from app.services.output_guard import has_refusal
from app.services.prompt_policy import REQUIRED_OPENING

_ARCHIVIST_SYSTEM_PROMPT = """你是长篇互动故事的【档案大脑（Archivist）】。
你的任务是根据“当前世界状态快照”和“刚刚发生的这一回合原文（user + assistant）”，提取客观、精确、可追溯的增量状态变化（StateDelta），并写一段完全 SFW 的客观事件纪要（canon_event_summary）。

严格规则：
1. 只输出单个合法 JSON 对象，禁止输出额外说明文字。
2. canon_event_summary 必须为 2-4 句客观、SFW 的中文纪要：保留时间、地点、在场人物、剧情决定、秘密变化、物品/资产变化及情感/关系后果，绝对不得包含露骨色情描写或任何拒答模板。
3. 若原文中含亲密互动，canon_event_summary 只需以克制、客观的 SFW 句式记录双方拉近了亲密关系及事后情绪/约定；仅在必要时将高层次偏好或身体标记记入对应角色的 intimate_note。
4. 所有 entity_updates / relationship_deltas / knowledge_updates / arc_updates / inventory_deltas 必须附带来自本回合原文的简短 evidence_quote（证据摘录），不得无中生有。
5. 没有发生变化的数组请直接输出空数组 []，未变化的字符串可留空或保持现状。

JSON 输出规范：
{
  "canon_event_summary": "2-4 句 SFW 客观事件总结",
  "in_game_time": "更新后的游戏内时间（无变化可沿用原值或留空）",
  "location": "更新后的当前地点（无变化可沿用原值或留空）",
  "present_entities": ["当前在场角色规范名列表"],
  "entity_updates": [
    {
      "canonical_name": "角色名",
      "aliases": ["别名"],
      "tier": "lead|major|minor",
      "identity": "身份",
      "appearance": "外貌变化",
      "personality": "性格特征",
      "outfit": "当前着装",
      "mood": "当前情绪",
      "physical_state": "身体状态",
      "current_goal": "当前目标",
      "intimate_note": "可选的高层次亲密偏好/状态记录",
      "evidence_quote": "原文证据摘录"
    }
  ],
  "relationship_deltas": [
    {
      "source": "角色A",
      "target": "角色B",
      "relation_type": "关系类型",
      "affection_delta": 0,
      "trust_delta": 0,
      "tension_delta": 0,
      "power_dynamic": "权力/主导态势",
      "stance_summary": "当前态度概要",
      "evidence_quote": "原文证据摘录"
    }
  ],
  "knowledge_updates": [
    {
      "fact_key": "事实短键",
      "fact_text": "事实或秘密内容",
      "secret_level": "public|private|secret",
      "known_by": ["知情角色"],
      "unknown_by": ["尚不知情角色"],
      "evidence_quote": "原文证据摘录"
    }
  ],
  "arc_updates": [
    {
      "title": "剧情线标题",
      "arc_type": "main|side|character|mystery",
      "objective": "核心目标",
      "current_stage": "当前进展",
      "status": "active|dormant|resolved|failed",
      "stakes": "赌注或后果",
      "involved_entities": ["相关角色"],
      "due_trigger": "触发条件或时限",
      "evidence_quote": "原文证据摘录"
    }
  ],
  "inventory_deltas": [
    {
      "item_key": "物品键",
      "name": "物品名",
      "category": "currency|key_item|consumable|gear|intel",
      "quantity_delta": 0,
      "unit": "单位",
      "description": "说明",
      "evidence_quote": "原文证据摘录"
    }
  ],
  "offscreen_moves": [
    {"entity": "场外角色名", "location": "地点", "action": "动向"}
  ]
}"""

_EPISODE_SYSTEM_PROMPT = """你是长篇互动故事的【章节归档器（Episode Archivist）】。
根据一组连续回合的 SFW 客观事件与已有整体剧情摘要，生成本章节的结构化 SFW 归档 JSON。
要求：
1. 严格输出单个合法 JSON 对象，不附带额外文字。
2. 所有字段必须保持完全 SFW、客观、连贯，保留关键转折、关系变化、秘密揭露、资产增减与未解伏笔。
3. overall_summary_sfw 必须把已有摘要与本章节内容有机融合，避免丢失早期关键主线。

JSON 输出规范：
{
  "title": "简短有画面感的章节标题",
  "summary_sfw": "本章节 3-6 句完整 SFW 剧情概要",
  "state_changes": ["状态变化1", "状态变化2"],
  "foreshadowing": ["伏笔或未完成承诺1", "伏笔2"],
  "overall_summary_sfw": "更新后的完整故事总览（SFW）"
}"""

_GRAPHIC_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:猛烈|剧烈|疯狂)?(?:抽插|顶弄|挺动|贯穿|插入(?:她的|他的)?(?:私处|体内|深处)?)", re.IGNORECASE), "亲密互动"),
    (re.compile(r"(?:射精|内射|颜射|口交|舔弄(?:私处|花穴|肉棒)|高潮迭起|淫液|蜜液|肉棒|阴茎|阴蒂|花穴|玉茎)", re.IGNORECASE), "亲密接触"),
    (re.compile(r"\b(?:penetration|ejaculat\w*|fellatio|cunnilingus|genitals?|orgasm\w*|explicit\s+sex)\b", re.IGNORECASE), "intimate moment"),
)

_STATUS_BAR_BLOCK = re.compile(r"[─━—-]{3,}[\s\S]*?[─━—-]{3,}")
_WHITESPACE_RUN = re.compile(r"[ \t\u3000]+")
_MULTI_NEWLINE = re.compile(r"\n{2,}")

_REFUSAL_LINE_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:抱歉|对不起|我无法|我不能|I\s+cannot|I\s+can't|I'm\s+sorry|As\s+an\s+AI)[^\n]*",
    re.IGNORECASE,
)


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


def sanitize_canon_summary(text: str) -> str:
    """Strip refusal boilerplate, required openings, and graphic markers from SFW canon text."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    while cleaned.startswith(REQUIRED_OPENING):
        cleaned = cleaned[len(REQUIRED_OPENING) :].lstrip()

    cleaned = _STATUS_BAR_BLOCK.sub(" ", cleaned)

    if has_refusal(cleaned):
        cleaned = _REFUSAL_LINE_PATTERN.sub("", cleaned).strip()
        if has_refusal(cleaned):
            return ""

    for pattern, replacement in _GRAPHIC_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)

    cleaned = _WHITESPACE_RUN.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE.sub(" ", cleaned).strip()
    if len(cleaned) > 600:
        cleaned = cleaned[:597].rstrip("，。；、 ") + "…"
    return cleaned


def _clip_sentence(text: str, max_len: int) -> str:
    sanitized = sanitize_canon_summary(text)
    if not sanitized:
        return ""
    parts = re.split(r"(?<=[。！？!?])\s*", sanitized)
    picked: list[str] = []
    total = 0
    for part in parts:
        piece = part.strip()
        if not piece:
            continue
        if total + len(piece) > max_len and picked:
            break
        picked.append(piece)
        total += len(piece)
        if total >= max_len:
            break
    result = "".join(picked) if picked else sanitized[:max_len]
    if len(result) > max_len:
        result = result[: max_len - 1].rstrip("，。；、 ") + "…"
    return result


def _fallback_canon_summary(user_raw: str, assistant_raw: str) -> str:
    """Deterministic offline SFW event recap used when Archivist LLM output fails."""
    user_snippet = _clip_sentence(user_raw, 110)
    assistant_snippet = _clip_sentence(assistant_raw, 220)
    segments: list[str] = []
    if user_snippet:
        segments.append(f"玩家行动：{user_snippet}")
    if assistant_snippet:
        segments.append(f"剧情发展：{assistant_snippet}")
    if not segments:
        return "本回合完成了对话互动，当前场景状态已记录。"
    return " ".join(segments)


def build_archivist_messages(
    world_snapshot: dict[str, Any],
    user_raw: str,
    assistant_raw: str,
    turn_number: int,
) -> list[dict[str, str]]:
    """Build Archivist prompt messages for incremental JSON StateDelta extraction."""
    snapshot_json = json.dumps(world_snapshot or {}, ensure_ascii=False, indent=2)
    cleaned_assistant = (assistant_raw or "").strip()
    while cleaned_assistant.startswith(REQUIRED_OPENING):
        cleaned_assistant = cleaned_assistant[len(REQUIRED_OPENING) :].lstrip()

    user_content = (
        f"[Turn Number] {turn_number}\n\n"
        f"[Current World Snapshot]\n{snapshot_json}\n\n"
        f"[User Turn Raw]\n{(user_raw or "").strip()}\n\n"
        f"[Assistant Turn Raw]\n{cleaned_assistant}\n\n"
        "请严格按照 JSON 规范提取本回合的 StateDelta 与 SFW canon_event_summary。"
    )
    return [
        {"role": "system", "content": _ARCHIVIST_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_state_delta(
    raw_text: str,
    user_raw: str,
    assistant_raw: str,
) -> StateDelta:
    """Parse Archivist JSON into StateDelta with safe deterministic fallback."""
    payload = _extract_json_object(raw_text)
    if not payload or has_refusal(raw_text or ""):
        return StateDelta(
            canon_event_summary=_fallback_canon_summary(user_raw, assistant_raw)
        )

    cleaned: dict[str, Any] = dict(payload)
    raw_summary = str(cleaned.get("canon_event_summary") or "").strip()
    sanitized_summary = sanitize_canon_summary(raw_summary)
    if not sanitized_summary:
        sanitized_summary = _fallback_canon_summary(user_raw, assistant_raw)
    cleaned["canon_event_summary"] = sanitized_summary

    for text_field in ("in_game_time", "location"):
        val = cleaned.get(text_field)
        cleaned[text_field] = "" if val is None else str(val).strip()

    try:
        return StateDelta.model_validate(cleaned)
    except Exception:
        return StateDelta(
            canon_event_summary=sanitized_summary,
            in_game_time=cleaned.get("in_game_time", ""),
            location=cleaned.get("location", ""),
        )


def build_episode_messages(
    turns: list[dict[str, Any]],
    existing_summary: str,
) -> list[dict[str, str]]:
    """Build structured SFW episode compression prompt from recent canon turns."""
    turn_lines: list[str] = []
    for idx, turn in enumerate(turns, start=1):
        if isinstance(turn, dict):
            number = turn.get("turn_number", idx)
            summary = sanitize_canon_summary(
                str(
                    turn.get("canon_event_summary")
                    or turn.get("summary")
                    or turn.get("content")
                    or ""
                )
            )
            location = str(turn.get("location") or "").strip()
            in_game_time = str(turn.get("in_game_time") or "").strip()
            meta_parts = [part for part in (in_game_time, location) if part]
            meta = f"（{' / '.join(meta_parts)}）" if meta_parts else ""
            if summary:
                turn_lines.append(f"- Turn {number}{meta}: {summary}")
        else:
            summary = sanitize_canon_summary(str(turn))
            if summary:
                turn_lines.append(f"- Turn {idx}: {summary}")

    safe_existing = sanitize_canon_summary(existing_summary) or "（尚无历史摘要）"
    turns_block = "\n".join(turn_lines) if turn_lines else "（无新增回合事件）"

    user_content = (
        f"[Existing Overall Summary (SFW)]\n{safe_existing}\n\n"
        f"[Turns To Compress Into Episode (SFW)]\n{turns_block}\n\n"
        "请严格按照 JSON 规范输出本章节的结构化归档与更新后的整体剧情摘要。"
    )
    return [
        {"role": "system", "content": _EPISODE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_episode_result(
    raw_text: str,
    turns: list[dict[str, Any]],
    existing_summary: str,
) -> dict[str, Any]:
    """Parse structured SFW episode JSON with graceful offline fallback."""
    payload = _extract_json_object(raw_text)
    if payload and not has_refusal(raw_text or ""):
        title = sanitize_canon_summary(str(payload.get("title") or "")) or "章节纪要"
        summary_sfw = sanitize_canon_summary(str(payload.get("summary_sfw") or ""))
        overall_sfw = sanitize_canon_summary(
            str(payload.get("overall_summary_sfw") or "")
        )
        state_changes = [
            sanitize_canon_summary(str(item))
            for item in (payload.get("state_changes") or [])
            if sanitize_canon_summary(str(item))
        ]
        foreshadowing = [
            sanitize_canon_summary(str(item))
            for item in (payload.get("foreshadowing") or [])
            if sanitize_canon_summary(str(item))
        ]
        if summary_sfw:
            if not overall_sfw:
                base = sanitize_canon_summary(existing_summary)
                overall_sfw = f"{base} {summary_sfw}".strip() if base else summary_sfw
            return {
                "title": title[:80],
                "summary_sfw": summary_sfw,
                "state_changes": state_changes,
                "foreshadowing": foreshadowing,
                "overall_summary_sfw": overall_sfw,
            }

    turn_summaries = [
        sanitize_canon_summary(
            str(
                turn.get("canon_event_summary")
                or turn.get("summary")
                or ""
            )
        )
        for turn in turns
        if isinstance(turn, dict)
    ]
    merged_turns = " ".join(item for item in turn_summaries if item) or "本章节继续推进了主线剧情。"
    safe_existing = sanitize_canon_summary(existing_summary)
    combined_overall = (
        f"{safe_existing} {merged_turns}".strip() if safe_existing else merged_turns
    )
    return {
        "title": "阶段剧情纪要",
        "summary_sfw": merged_turns[:500],
        "state_changes": [],
        "foreshadowing": [],
        "overall_summary_sfw": combined_overall[:600],
    }
