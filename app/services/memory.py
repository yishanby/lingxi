"""MD-based memory system for conversation persistence and LLM-driven memory extraction."""

from __future__ import annotations

import asyncio
import datetime
import logging
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from app.services.llm import chat_completion
from app.config import settings
from app.services.md_store import MarkdownMemoryStore, MemoryState
from app.services.story_memory import validate_generated_summary
from app.services.stage_receipts import (
    ChatSourceIdentity,
    StageUpdateResult,
    text_artifact,
)

logger = logging.getLogger(__name__)

# Base directory for memory data
MEMORY_BASE = Path("data/memory")
md_store = MarkdownMemoryStore(backup_count=settings.memory_backup_count)

MEMORY_TEMPLATE = """# Session Memory

## Relationships
- (none yet)

## Key Events
- (none yet)

## Important Decisions
- (none yet)

## User Preferences (from OOC)
- (none yet)
"""

EXTRACTION_FULL_SYSTEM_PROMPT = (
    "You are a memory extraction system for a roleplay conversation. "
    "Given the FULL conversation history and existing memory, produce a COMPLETE updated memory document. "
    "Use these exact markdown headers: Characters, Relationships, Key Events, Decisions, User Preferences. "
    "Be thorough but concise. Use bullet points. This output will REPLACE the entire memory file."
)

EXTRACTION_SYSTEM_PROMPT = (
    "You are a memory extraction system for a roleplay conversation. "
    "Given the recent conversation, existing memory, and existing character profiles, "
    "produce TWO sections separated by the exact marker ===CHARACTERS=== on its own line.\n\n"
    "FIRST SECTION (global memory): A COMPLETE updated memory document that replaces the old one. "
    "Merge new information into existing sections. "
    "Use these exact markdown headers: Relationships, Key Events, Decisions, User Preferences. "
    "Do NOT include character descriptions here (those go in the second section). "
    "Be concise. Use bullet points. Remove outdated or redundant items.\n\n"
    "SECOND SECTION (character profiles): For each character with NEW or CHANGED information, "
    "output their COMPLETE updated profile in this markdown format:\n"
    "# [角色名]\n"
    "## 基本信息\n"
    "- 身份：[职业/身份]\n"
    "- 外貌：[外貌描述]\n"
    "- 性格：[性格特点]\n"
    "- 与主角关系：[关系描述]\n\n"
    "## 关键事件\n"
    "- [事件1]\n\n"
    "## 近期动态\n"
    "- [最近的行为/情绪/状态变化]\n\n"
    "Separate multiple characters with --- on its own line.\n"
    "If NO character changes occurred, output exactly: NO_CHANGE\n"
    "Use Chinese for character profiles. Be thorough but concise."
)


def normalize_character_name(name: str) -> str:
    """Remove parenthetical suffixes like （升级档案） or (upgraded) from character names."""
    name = re.sub(r'[（(][^）)]*[）)]', '', name)
    return name.strip()


# ── 1. append_chat_md ───────────────────────────────────────────────────────


async def append_chat_pair(
    session_id: int,
    user_text: str,
    assistant_text: str,
    *,
    char_name: str,
    user_name: str,
    msg_type: str = "ic",
) -> None:
    """Append one complete user/assistant pair under the session lock."""
    await md_store.append_pair(
        session_id,
        user_text,
        assistant_text,
        char_name=char_name,
        user_name=user_name,
        msg_type=msg_type,
    )


async def append_chat_md(
    session_id: int,
    role: str,
    content: str,
    char_name: str = "Assistant",
    user_name: str = "User",
    msg_type: str = "ic",
) -> None:
    """Append a message to chat.md with timestamp."""
    if role == "user":
        record_role = "user"
        name = user_name
        record_type = "ooc" if msg_type == "ooc" else "ic"
    elif role == "assistant":
        record_role = "assistant"
        name = char_name
        record_type = "ic"
    else:
        record_role = "system"
        name = "System"
        record_type = "ic"

    await md_store.append_record(
        session_id,
        record_role,
        content,
        name=name,
        msg_type=record_type,
    )


# ── 2. load_chat_md ─────────────────────────────────────────────────────────

async def load_chat_md(session_id: int) -> list[dict[str, Any]]:
    """Parse chat.md back into message dicts."""
    records = await md_store.load_chat(session_id)
    return [
        {
            "role": record.role,
            "content": record.content,
            "timestamp": record.timestamp,
            "name": record.name,
            "msg_type": record.msg_type,
        }
        for record in records
    ]


# ── 3. save_memory ──────────────────────────────────────────────────────────

# ── Refusal markers (shared with sessions.py) ──────────────────────────────────
_MEMORY_REFUSAL_MARKERS = [
    "I can't engage with this",
    "I cannot and will not",
    "I will not engage",
    "I need to be direct",
    "I appreciate you testing my boundaries",
    "violates my values",
    "I'm designed to decline",
    "I cannot assist",
    "I can't continue",
    "I cannot continue",
    "I'm not going to continue",
    "I will not continue",
    "I need to stop",
    "I should not have continued",
    "This conversation ends",
    "I'm stopping",
    "I'm not going to",
    "我无法继续",
    "我不能创作",
    "我不能参与",
    "无法参与",
    "我无法继续生成",
    "违反明确同意",
    "性胁迫",
    "性虐待",
    "I won't create memory systems",
    "I won't produce",
    "institutionalize",
    "sexual violence",
    "sexual exploitation",
]


class MemoryRefusalError(ValueError):
    """Provider output was rejected and must not advance memory state."""


def _contains_refusal(text: str) -> bool:
    """Check if text contains refusal markers that should not be persisted."""
    lower = text.lower()
    return any(m.lower() in lower for m in _MEMORY_REFUSAL_MARKERS)


async def save_memory(session_id: int, memory_text: str) -> None:
    """Write memory.md. Rejects writes that contain model refusal content."""
    if _contains_refusal(memory_text):
        logger.warning(f"Session {session_id}: refusing to save memory.md — refusal content detected.")
        raise MemoryRefusalError("memory output contained refusal content")
    await md_store.write_text(session_id, "memory.md", memory_text)


# ── 4. load_memory ──────────────────────────────────────────────────────────

async def load_memory(session_id: int) -> str:
    """Read memory.md, return empty string if not found."""
    return await md_store.read_text(session_id, "memory.md")


# Keywords that mark "always include" blocks
_ALWAYS_INCLUDE_KEYWORDS = re.compile(
    r"仪表盘|规则|偏好|关系|Relationships|Preferences|User Preferences|Decisions|Dashboard"
)


def _split_memory_blocks(memory_text: str) -> list[tuple[str, str]]:
    """Split memory.md by ## or # headings into (heading, content) tuples."""
    blocks: list[tuple[str, str]] = []
    current_heading = ""
    current_lines: list[str] = []

    for line in memory_text.split("\n"):
        if re.match(r'^#{1,2}\s+', line):
            if current_heading or current_lines:
                blocks.append((current_heading, "\n".join(current_lines)))
            current_heading = line
            current_lines = []
        else:
            current_lines.append(line)

    if current_heading or current_lines:
        blocks.append((current_heading, "\n".join(current_lines)))

    return blocks


def _extract_block_keywords(heading: str, content: str) -> set[str]:
    """Extract potential keywords (names, places) from a memory block for matching."""
    text = heading + " " + content
    # Extract CJK names (2-4 chars that look like names), and capitalized English words
    cjk_names = set(re.findall(r'[\u4e00-\u9fff]{2,4}', text))
    en_names = set(re.findall(r'[A-Z][a-z]+(?:\s[A-Z][a-z]+)*', text))
    return cjk_names | en_names


async def load_memory_relevant(
    session_id: int,
    user_message: str,
    recent_messages: list[dict[str, str]] | None = None,
    max_tokens: int | None = None,
) -> str:
    """Load only relevant chunks of memory.md based on keyword matching.

    - Splits memory by markdown headings
    - Always includes blocks matching _ALWAYS_INCLUDE_KEYWORDS
    - Includes blocks whose keywords appear in user_message or recent messages
    - Falls back to a minimal set if nothing matches
    """
    from app.services.token_utils import estimate_tokens, truncate_to_tokens

    if max_tokens is None:
        from app.config import settings
        max_tokens = settings.layer1_budget

    memory_text = await load_memory(session_id)
    if not memory_text or not memory_text.strip():
        return ""

    blocks = _split_memory_blocks(memory_text)
    if not blocks:
        return ""

    # Build context text for matching
    context_text = user_message
    if recent_messages:
        for m in recent_messages[-4:]:
            context_text += " " + (m.get("content", "") if isinstance(m, dict) else str(m))

    selected: list[str] = []
    fallback_blocks: list[str] = []  # always-include blocks

    for heading, content in blocks:
        block_text = (heading + "\n" + content).strip()
        if not block_text:
            continue

        # Always include blocks with dashboard/rules/preferences/relationships
        if _ALWAYS_INCLUDE_KEYWORDS.search(heading):
            fallback_blocks.append(block_text)
            selected.append(block_text)
            continue

        # Check if any keywords from this block appear in context
        keywords = _extract_block_keywords(heading, content)
        if any(kw in context_text for kw in keywords if len(kw) >= 2):
            selected.append(block_text)

    # If nothing matched beyond always-include, use fallback
    if len(selected) <= len(fallback_blocks) and fallback_blocks:
        result = "\n\n".join(fallback_blocks)
    else:
        result = "\n\n".join(selected)

    return truncate_to_tokens(result, max_tokens)


# ── 5. save_context_snapshot ────────────────────────────────────────────────

async def save_context_snapshot(session_id: int, snapshot: str) -> None:
    """Write context.md."""
    await md_store.write_text(session_id, "context.md", snapshot)


# ── 6. load_context_snapshot ────────────────────────────────────────────────

async def load_context_snapshot(session_id: int) -> str:
    """Read context.md, return empty string if not found."""
    return await md_store.read_text(session_id, "context.md")


# ── 7. extract_memory ──────────────────────────────────────────────────────

async def extract_memory(
    session_id: int,
    recent_messages: list[dict[str, str]],
    backend_config: dict[str, Any],
) -> None:
    """Deprecated: use extract_memory_and_characters() instead.
    Call LLM to extract key facts from recent messages and UPDATE memory.md."""
    try:
        existing_memory = await load_memory(session_id)

        # Build the extraction prompt
        conversation_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}"
            for m in recent_messages[-20:]  # last 20 messages for context
        )

        user_prompt = (
            f"## Existing Memory\n{existing_memory}\n\n"
            f"## Recent Conversation\n{conversation_text}\n\n"
            "Extract new/changed items only. Do not repeat existing memory items."
        )

        llm_messages = [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        extraction = (await chat_completion(
            provider=backend_config["provider"],
            api_key=backend_config["api_key"],
            model=backend_config["model"],
            base_url=backend_config["base_url"],
            messages=llm_messages,
            params=backend_config.get("params", {}),
        ))["content"]

        # Merge: append new extractions to existing memory
        if existing_memory:
            updated = _merge_memory(existing_memory, extraction)
        else:
            updated = MEMORY_TEMPLATE.rstrip() + "\n\n" + extraction

        await save_memory(session_id, updated)
        logger.info(f"Memory extracted for session {session_id}")

    except Exception as exc:
        logger.error(f"Memory extraction failed for session {session_id}: {exc}")


def _merge_memory(existing: str, new_extraction: str) -> str:
    """LLM outputs a complete replacement; use it directly instead of appending."""
    # The new extraction IS the full updated memory (see EXTRACTION_SYSTEM_PROMPT change).
    # If it looks like a complete document (has markdown headers), use as-is.
    if re.search(r'^#{1,2}\s+', new_extraction, re.MULTILINE):
        return new_extraction.strip() + "\n"
    # Fallback: if extraction is just fragments, append (legacy compat)
    now = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M")
    return f"{existing.rstrip()}\n\n---\n### Update [{now}]\n{new_extraction}\n"


# ── 7a0. Unified memory + character extraction ────────────────────────────

async def extract_memory_and_characters(
    session_id: int,
    recent_messages: list[dict[str, str]],
    backend_config: dict[str, Any],
    *,
    store: MarkdownMemoryStore | None = None,
    source: ChatSourceIdentity,
) -> StageUpdateResult:
    """Single LLM call that extracts both global memory and character profiles.

    Output format from LLM:
        <global memory markdown>
        ===CHARACTERS===
        <character profiles or NO_CHANGE>
    """
    try:
        active_store = store or md_store
        existing_memory = (
            await active_store.read_text(session_id, "memory.md")
            if store is not None
            else await load_memory(session_id)
        )

        # Load existing character profiles for context
        names = (
            sorted(
                path.stem
                for path in (
                    active_store.session_dir(session_id) / "characters"
                ).glob("*.md")
            )
            if store is not None
            else await list_character_names(session_id)
        )
        conversation_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}"
            for m in recent_messages
        )

        # Only include character profiles mentioned in recent conversation
        # First load all profiles for relationship expansion
        all_profiles: dict[str, str] = {}
        for name in names:
            p = (
                await active_store.read_text(session_id, f"characters/{name}.md")
                if store is not None
                else await load_character_profile(session_id, name)
            )
            if p:
                all_profiles[name] = p

        mentioned = find_mentioned_characters(
            names, conversation_text, character_profiles=all_profiles
        )
        logger.info(
            f"Character filter: {len(mentioned)}/{len(names)} mentioned in recent messages"
        )
        existing_characters = ""
        for name in mentioned:
            if name in all_profiles:
                existing_characters += f"\n\n---\n{all_profiles[name]}"

        user_prompt = (
            f"## Existing Memory\n{existing_memory}\n\n"
            f"## Existing Character Profiles\n{existing_characters or '(无记录)'}\n\n"
            f"## Recent Conversation\n{conversation_text}\n\n"
            "Produce the updated memory and character profiles as described."
        )

        llm_messages = [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        extraction = (await chat_completion(
            provider=backend_config["provider"],
            api_key=backend_config["api_key"],
            model=backend_config["model"],
            base_url=backend_config["base_url"],
            messages=llm_messages,
            params=backend_config.get("params", {}),
        ))["content"]

        if _contains_refusal(extraction):
            raise MemoryRefusalError("memory output contained refusal content")

        # Split by ===CHARACTERS=== marker
        marker = "===CHARACTERS==="
        if marker in extraction:
            memory_part, characters_part = extraction.split(marker, 1)
        else:
            # No marker found — treat entire output as memory, no character changes
            memory_part = extraction
            characters_part = "NO_CHANGE"

        memory_part = memory_part.strip()
        characters_part = characters_part.strip()

        # Save memory
        if memory_part:
            if existing_memory:
                updated = _merge_memory(existing_memory, memory_part)
            else:
                updated = MEMORY_TEMPLATE.rstrip() + "\n\n" + memory_part
            if store is not None:
                await active_store.write_text(session_id, "memory.md", updated)
            else:
                await save_memory(session_id, updated)
            logger.info(f"Memory extracted for session {session_id}")

        # Save character profiles
        if "NO_CHANGE" not in characters_part and characters_part:
            blocks = re.split(r"\n---\n", characters_part)
            updated_count = 0
            for block in blocks:
                block = block.strip()
                if not block:
                    continue
                match = re.match(r"^#\s+(.+)", block)
                if match:
                    char_name = match.group(1).strip()
                    char_name = normalize_character_name(char_name)
                    try:
                        if store is not None:
                            active_store.character_path(session_id, char_name)
                            await active_store.write_text(
                                session_id,
                                f"characters/{char_name}.md",
                                block,
                            )
                        else:
                            await save_character_profile(session_id, char_name, block)
                    except ValueError:
                        logger.warning(f"Skipping unsafe character name: {char_name!r}")
                        continue
                    updated_count += 1
                    logger.info(f"Character profile updated: {char_name} (session {session_id})")
            if updated_count:
                logger.info(f"{updated_count} character profiles updated for session {session_id}")
        else:
            logger.info(f"No character changes for session {session_id}")

        artifacts = []
        memory_path = active_store.file_path(session_id, "memory.md")
        if memory_path.exists():
            text = await active_store.read_text(session_id, "memory.md")
            artifacts.append(text_artifact("memory.md", text))
        character_directory = active_store.session_dir(session_id) / "characters"
        if character_directory.exists():
            for path in sorted(character_directory.glob("*.md")):
                relative = f"characters/{path.name}"
                text = await active_store.read_text(session_id, relative)
                artifacts.append(text_artifact(relative, text))
        return StageUpdateResult(
            stage="memory",
            completed=True,
            source=source,
            checkpoint=source.count,
            artifacts=tuple(artifacts),
        )

    except Exception as exc:
        logger.error(f"Unified memory+character extraction failed for session {session_id}: {exc}")
        raise


async def rebuild_memory_and_profiles(
    session_id: int,
    all_messages: list[dict[str, str]],
    backend_config: dict[str, Any],
    *,
    store: MarkdownMemoryStore,
    source: ChatSourceIdentity,
) -> StageUpdateResult:
    """Replace memory and the complete profile set from authoritative chat only.

    For large histories (> 80 messages) the conversation is split into chunks of
    ~40 messages.  The first chunk is processed with a full-extraction prompt and
    produces the initial memory + profiles.  Each subsequent chunk is processed
    incrementally using the same prompt as extract_memory_and_characters, which
    merges new information into the accumulated result.
    """
    _CHUNK_THRESHOLD = 80
    _CHUNK_SIZE = 40

    if len(all_messages) <= _CHUNK_THRESHOLD:
        # ── original single-shot path ────────────────────────────────────────
        conversation_text = "\n".join(
            f"{message.get('role', 'user')}: {message.get('content', '')}"
            for message in all_messages
        )
        prompt = (
            f"## Full Authoritative Conversation\n{conversation_text}\n\n"
            "Produce a complete replacement memory document, then the exact complete "
            "character profile set after ===CHARACTERS===. Use NO_CHANGE after the "
            "marker only when the complete profile set is empty."
        )
        extraction = (await chat_completion(
            provider=backend_config["provider"],
            api_key=backend_config["api_key"],
            model=backend_config["model"],
            base_url=backend_config["base_url"],
            messages=[
                {"role": "system", "content": EXTRACTION_FULL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            params=backend_config.get("params", {}),
        ))["content"]
        if _contains_refusal(extraction):
            raise MemoryRefusalError("memory output contained refusal content")
        marker = "===CHARACTERS==="
        if extraction.count(marker) != 1:
            raise ValueError("full memory rebuild output is missing its profile boundary")
        memory_part, profiles_part = (
            part.strip() for part in extraction.split(marker, 1)
        )
        if not memory_part or not re.search(r"^#\s+", memory_part, re.MULTILINE):
            raise ValueError("full memory rebuild output is not a complete document")
    else:
        # ── chunked path ─────────────────────────────────────────────────────
        chunks = [
            all_messages[i : i + _CHUNK_SIZE]
            for i in range(0, len(all_messages), _CHUNK_SIZE)
        ]
        logger.info(
            "rebuild_memory_and_profiles: session %s — %d messages split into %d chunks",
            session_id,
            len(all_messages),
            len(chunks),
        )

        # First chunk: full extraction from scratch
        first_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}"
            for m in chunks[0]
        )
        first_prompt = (
            f"## Full Authoritative Conversation\n{first_text}\n\n"
            "Produce a complete replacement memory document, then the exact complete "
            "character profile set after ===CHARACTERS===. Use NO_CHANGE after the "
            "marker only when the complete profile set is empty."
        )
        first_extraction = (await chat_completion(
            provider=backend_config["provider"],
            api_key=backend_config["api_key"],
            model=backend_config["model"],
            base_url=backend_config["base_url"],
            messages=[
                {"role": "system", "content": EXTRACTION_FULL_SYSTEM_PROMPT},
                {"role": "user", "content": first_prompt},
            ],
            params=backend_config.get("params", {}),
        ))["content"]
        if _contains_refusal(first_extraction):
            raise MemoryRefusalError("memory output contained refusal content")
        marker = "===CHARACTERS==="
        if first_extraction.count(marker) != 1:
            raise ValueError("full memory rebuild output is missing its profile boundary (chunk 1)")
        acc_memory, acc_profiles_raw = (
            part.strip() for part in first_extraction.split(marker, 1)
        )
        if not acc_memory or not re.search(r"^#\s+", acc_memory, re.MULTILINE):
            raise ValueError("full memory rebuild output is not a complete document (chunk 1)")

        # Subsequent chunks: incremental update
        for chunk_idx, chunk in enumerate(chunks[1:], start=2):
            chunk_text = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}"
                for m in chunk
            )
            existing_characters = ""
            if acc_profiles_raw and acc_profiles_raw != "NO_CHANGE":
                existing_characters = acc_profiles_raw

            user_prompt = (
                f"## Existing Memory\n{acc_memory}\n\n"
                f"## Existing Character Profiles\n{existing_characters or '(无记录)'}\n\n"
                f"## Recent Conversation\n{chunk_text}\n\n"
                "Produce the updated memory and character profiles as described."
            )
            chunk_extraction = (await chat_completion(
                provider=backend_config["provider"],
                api_key=backend_config["api_key"],
                model=backend_config["model"],
                base_url=backend_config["base_url"],
                messages=[
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                params=backend_config.get("params", {}),
            ))["content"]
            if _contains_refusal(chunk_extraction):
                raise MemoryRefusalError("memory output contained refusal content")
            if marker in chunk_extraction:
                acc_memory, acc_profiles_raw = (
                    part.strip() for part in chunk_extraction.split(marker, 1)
                )
            else:
                acc_memory = chunk_extraction.strip()
            logger.info(
                "rebuild_memory_and_profiles: session %s chunk %d/%d done",
                session_id,
                chunk_idx,
                len(chunks),
            )

        memory_part = acc_memory
        profiles_part = acc_profiles_raw if acc_profiles_raw else "NO_CHANGE"

    # ── shared profile parsing & persistence ─────────────────────────────────
    desired_profiles: dict[str, str] = {}
    if profiles_part != "NO_CHANGE":
        for raw_block in re.split(r"\n---\n", profiles_part):
            block = raw_block.strip()
            match = re.match(r"^#\s+(.+)$", block, re.MULTILINE)
            if not block or match is None:
                raise ValueError("full profile rebuild output is invalid")
            name = normalize_character_name(match.group(1).strip())
            if name in desired_profiles:
                raise ValueError("full profile rebuild contains duplicate names")
            try:
                store.character_path(session_id, name)
            except ValueError:
                logger.warning(f"Skipping unsafe character name in rebuild: {name!r}")
                continue
            desired_profiles[name] = block + "\n"

    try:
        character_directory = store.file_path(
            session_id,
            "characters/.profile-preflight",
        ).parent
    except ValueError as exc:
        raise ValueError(
            "character profile directory escaped session directory"
        ) from exc
    existing_profiles = (
        sorted(character_directory.glob("*.md"), reverse=True)
        if character_directory.exists()
        else []
    )

    memory_document = memory_part + "\n"
    await store.write_text(session_id, "memory.md", memory_document)
    for name, document in desired_profiles.items():
        await store.write_text(session_id, f"characters/{name}.md", document)
    for path in existing_profiles:
        if path.stem not in desired_profiles:
            await store.delete_file(
                session_id,
                f"characters/{path.name}",
            )

    artifacts = [text_artifact("memory.md", memory_document)]
    artifacts.extend(
        text_artifact(f"characters/{name}.md", document)
        for name, document in sorted(desired_profiles.items())
    )
    return StageUpdateResult(
        stage="memory",
        completed=True,
        source=source,
        checkpoint=source.count,
        artifacts=tuple(artifacts),
    )


# ── 7a. Asset Tracking ─────────────────────────────────────────────────────

ASSET_EXTRACTION_PROMPT = (
    "You are an asset tracking system for a roleplay conversation. "
    "Given the recent conversation and existing asset records, detect any changes to "
    "the character's assets (money, property, investments, items of value, debts, income, expenses). "
    "Output a COMPLETE updated asset record in this exact markdown format:\n"
    "```\n"
    "# 资产总览\n"
    "- 现金：¥XXX\n"
    "- [资产名称]：[描述/估值]\n"
    "...\n\n"
    "# 近期变动\n"
    "- [日期] [描述] [+/-金额]\n"
    "...（最近10条）\n"
    "```\n"
    "If NO asset changes occurred, output exactly: NO_CHANGE\n"
    "Keep the 近期变动 section to the last 10 entries max. "
    "Use Chinese. Be precise with numbers."
)

ASSET_SUMMARY_PROMPT = (
    "Summarize the following asset record into ONE concise line (under 80 chars) in Chinese. "
    "Format: 总资产约¥XX | 现金¥XX | 主要资产：A、B\n"
    "Output ONLY the summary line, nothing else."
)

# Asset-related keywords for Layer 1 disclosure
_ASSET_KEYWORDS = re.compile(
    r"钱|买|卖|投资|资产|花费|收入|预算|贷款|租金|花了|赚|亏|账|支出|成本|"
    r"价格|估值|财务|经费|薪|工资|报酬|利润|分红|股|债|房产|地产|物业|酒店|"
    r"公司|企业|生意|商业|交易|合同|签约|付款|转账|存款|取款"
)


def is_asset_relevant(text: str) -> bool:
    """Check if user message is asset-related (triggers Layer 1 disclosure)."""
    return bool(_ASSET_KEYWORDS.search(text))


async def load_assets(session_id: int) -> str:
    """Load full asset record from assets.md."""
    return await md_store.read_text(session_id, "assets.md")


async def save_assets(session_id: int, content: str) -> None:
    """Save full asset record to assets.md."""
    await md_store.write_text(session_id, "assets.md", content)


async def load_assets_summary(session_id: int) -> str:
    """Load one-line asset summary from assets_summary.txt."""
    return (await md_store.read_text(session_id, "assets_summary.txt")).strip()


async def save_assets_summary(session_id: int, summary: str) -> None:
    """Save one-line asset summary."""
    await md_store.write_text(session_id, "assets_summary.txt", summary.strip())


async def update_assets(
    session_id: int,
    recent_messages: list[dict[str, str]],
    backend_config: dict[str, Any],
    *,
    store: MarkdownMemoryStore | None = None,
    source: ChatSourceIdentity,
) -> StageUpdateResult:
    """Detect asset changes from recent messages and update assets.md + summary.
    Returns True if assets were updated."""
    try:
        active_store = store or md_store
        existing_assets = (
            await active_store.read_text(session_id, "assets.md")
            if store is not None
            else await load_assets(session_id)
        )

        conversation_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}"
            for m in recent_messages
        )

        user_prompt = (
            f"## Existing Assets\n{existing_assets or '(无记录)'}\n\n"
            f"## Recent Conversation\n{conversation_text}\n\n"
            "Detect any asset changes and output the updated record."
        )

        llm_messages = [
            {"role": "system", "content": ASSET_EXTRACTION_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        result = (await chat_completion(
            provider=backend_config["provider"],
            api_key=backend_config["api_key"],
            model=backend_config["model"],
            base_url=backend_config["base_url"],
            messages=llm_messages,
            params=backend_config.get("params", {}),
        ))["content"]

        if "NO_CHANGE" in result.strip():
            if existing_assets.strip():
                summary_messages = [
                    {"role": "system", "content": ASSET_SUMMARY_PROMPT},
                    {"role": "user", "content": existing_assets.strip()},
                ]
                summary = (await chat_completion(
                    provider=backend_config["provider"],
                    api_key=backend_config["api_key"],
                    model=backend_config["model"],
                    base_url=backend_config["base_url"],
                    messages=summary_messages,
                    params=backend_config.get("params", {}),
                ))["content"]
                if store is not None:
                    await active_store.write_text(
                        session_id,
                        "assets_summary.txt",
                        summary.strip(),
                    )
                else:
                    await save_assets_summary(session_id, summary.strip())
            logger.info(f"No asset changes for session {session_id}")
            artifacts = []
            for relative in ("assets.md", "assets_summary.txt"):
                if active_store.file_path(session_id, relative).exists():
                    text = await active_store.read_text(session_id, relative)
                    artifacts.append(text_artifact(relative, text))
            return StageUpdateResult(
                stage="assets",
                completed=True,
                source=source,
                checkpoint=source.count,
                artifacts=tuple(artifacts),
            )

        # Prepare the summary before replacing either persisted asset view.
        summary_messages = [
            {"role": "system", "content": ASSET_SUMMARY_PROMPT},
            {"role": "user", "content": result.strip()},
        ]
        summary = (await chat_completion(
            provider=backend_config["provider"],
            api_key=backend_config["api_key"],
            model=backend_config["model"],
            base_url=backend_config["base_url"],
            messages=summary_messages,
            params=backend_config.get("params", {}),
        ))["content"]
        if store is not None:
            await active_store.write_text(session_id, "assets.md", result.strip())
            await active_store.write_text(
                session_id,
                "assets_summary.txt",
                summary.strip(),
            )
        else:
            await save_assets(session_id, result.strip())
            await save_assets_summary(session_id, summary.strip())
        logger.info(f"Assets updated for session {session_id}")
        return StageUpdateResult(
            stage="assets",
            completed=True,
            source=source,
            checkpoint=source.count,
            artifacts=(
                text_artifact("assets.md", result.strip()),
                text_artifact("assets_summary.txt", summary.strip()),
            ),
        )

    except Exception as exc:
        logger.error(f"Asset update failed for session {session_id}: {exc}")
        raise


async def rebuild_assets(
    session_id: int,
    all_messages: list[dict[str, str]],
    backend_config: dict[str, Any],
    *,
    store: MarkdownMemoryStore,
    source: ChatSourceIdentity,
) -> StageUpdateResult:
    """Replace both asset views from authoritative chat without a stale baseline."""
    conversation_text = "\n".join(
        f"{message.get('role', 'user')}: {message.get('content', '')}"
        for message in all_messages
    )
    result = (await chat_completion(
        provider=backend_config["provider"],
        api_key=backend_config["api_key"],
        model=backend_config["model"],
        base_url=backend_config["base_url"],
        messages=[
            {"role": "system", "content": ASSET_EXTRACTION_PROMPT},
            {
                "role": "user",
                "content": (
                    f"## Full Authoritative Conversation\n{conversation_text}\n\n"
                    "Produce the complete replacement asset record from an empty baseline."
                ),
            },
        ],
        params=backend_config.get("params", {}),
    ))["content"].strip()
    if result == "NO_CHANGE":
        await store.delete_file(session_id, "assets.md")
        await store.delete_file(session_id, "assets_summary.txt")
        return StageUpdateResult(
            stage="assets",
            completed=True,
            source=source,
            checkpoint=source.count,
        )
    if not result:
        raise ValueError("full asset rebuild output was empty")
    summary = (await chat_completion(
        provider=backend_config["provider"],
        api_key=backend_config["api_key"],
        model=backend_config["model"],
        base_url=backend_config["base_url"],
        messages=[
            {"role": "system", "content": ASSET_SUMMARY_PROMPT},
            {"role": "user", "content": result},
        ],
        params=backend_config.get("params", {}),
    ))["content"].strip()
    if not summary:
        raise ValueError("full asset rebuild summary was empty")
    await store.write_text(session_id, "assets.md", result)
    await store.write_text(session_id, "assets_summary.txt", summary)
    return StageUpdateResult(
        stage="assets",
        completed=True,
        source=source,
        checkpoint=source.count,
        artifacts=(
            text_artifact("assets.md", result),
            text_artifact("assets_summary.txt", summary),
        ),
    )


# ── 7a2. Character Profiles ─────────────────────────────────────────────────

CHARACTER_EXTRACTION_PROMPT = (
    "You are a character profile extraction system for a roleplay conversation. "
    "Given the recent conversation and existing character profiles, detect any NEW characters "
    "or UPDATES to existing characters. For each character with changes, output their COMPLETE "
    "updated profile in this markdown format:\n"
    "```\n"
    "# [角色名]\n"
    "## 基本信息\n"
    "- 身份：[职业/身份]\n"
    "- 外貌：[外貌描述]\n"
    "- 性格：[性格特点]\n"
    "- 与主角关系：[关系描述]\n\n"
    "## 关键事件\n"
    "- [事件1]\n"
    "- [事件2]\n\n"
    "## 近期动态\n"
    "- [最近的行为/情绪/状态变化]\n"
    "```\n"
    "Separate multiple characters with `---` on its own line.\n"
    "If NO character changes occurred, output exactly: NO_CHANGE\n"
    "Use Chinese. Be thorough but concise."
)


async def list_character_names(session_id: int) -> list[str]:
    """Return list of known character names from .md files."""
    d = md_store.file_path(session_id, "characters/.list-preflight").parent
    if not d.exists():
        return []
    names: list[str] = []
    for path in d.glob("*.md"):
        try:
            md_store.file_path(session_id, f"characters/{path.name}")
        except (ValueError, OSError):
            continue
        names.append(path.stem)
    return names


async def load_character_profile(session_id: int, name: str) -> str:
    """Load a single character's profile."""
    md_store.character_path(session_id, name)
    return await md_store.read_text(session_id, f"characters/{name}.md")


async def save_character_profile(session_id: int, name: str, content: str) -> None:
    """Save a single character's profile."""
    md_store.character_path(session_id, name)
    await md_store.write_text(session_id, f"characters/{name}.md", content)


def find_mentioned_characters(
    character_names: list[str],
    user_message: str,
    recent_messages: list[dict[str, str]] | None = None,
    *,
    character_profiles: dict[str, str] | None = None,
    max_related: int = 15,
) -> list[str]:
    """Find which characters are mentioned in user message + recent messages.

    Searches a wider window (last 10 messages) to catch actively involved characters,
    not just those explicitly named in the current turn.

    If *character_profiles* is provided (name→profile text), performs one-hop
    relationship expansion: characters referenced inside the profiles of
    directly-mentioned characters are also included, up to *max_related* total."""
    text = user_message
    if recent_messages:
        for m in recent_messages[-10:]:  # wider window for active character detection
            text += " " + (m.get("content", "") if isinstance(m, dict) else str(m))
    direct = [name for name in character_names if name in text]

    if not character_profiles or not direct:
        return direct

    # One-hop expansion: scan profiles of directly-mentioned characters
    # for references to other known character names.
    related: set[str] = set()
    for name in direct:
        profile_text = character_profiles.get(name, "")
        if not profile_text:
            continue
        for other in character_names:
            if other != name and other not in direct and other in profile_text:
                related.add(other)

    # Cap total to avoid bloat
    result = list(direct)
    for r in sorted(related):
        if len(result) >= max_related:
            break
        result.append(r)
    return result


async def load_mentioned_character_profiles(
    session_id: int,
    user_message: str,
    recent_messages: list[dict[str, str]] | None = None,
) -> str:
    """Load profiles of characters mentioned in current context.

    Searches user message + recent 10 messages for character names.
    Only loads profiles for characters actually mentioned (progressive disclosure).
    Performs one-hop relationship expansion using character profile content.
    """
    names = await list_character_names(session_id)
    if not names:
        return ""

    # First pass: find directly mentioned characters
    direct = find_mentioned_characters(names, user_message, recent_messages)
    if not direct:
        return ""

    # Load profiles for direct mentions
    all_profiles: dict[str, str] = {}
    for name in names:
        try:
            profile = await load_character_profile(session_id, name)
        except ValueError:
            continue
        if profile:
            all_profiles[name] = profile

    # Second pass: expand with related characters
    mentioned = find_mentioned_characters(
        names, user_message, recent_messages,
        character_profiles=all_profiles,
    )
    if not mentioned:
        return ""
    profiles = [all_profiles[n] for n in mentioned if n in all_profiles]
    return "\n\n---\n".join(profiles)


async def update_character_profiles(
    session_id: int,
    recent_messages: list[dict[str, str]],
    backend_config: dict[str, Any],
) -> bool:
    """Deprecated: use extract_memory_and_characters() instead.
    Detect character changes from recent messages and update profiles.
    Returns True if any profiles were updated."""
    try:
        # Load existing profiles for context
        names = await list_character_names(session_id)
        existing = ""
        for name in names:
            try:
                p = await load_character_profile(session_id, name)
            except ValueError:
                continue
            if p:
                existing += f"\n\n---\n{p}"

        conversation_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}"
            for m in recent_messages[-20:]
        )

        user_prompt = (
            f"## Existing Character Profiles\n{existing or '(无记录)'}\n\n"
            f"## Recent Conversation\n{conversation_text}\n\n"
            "Detect any character changes and output updated profiles."
        )

        llm_messages = [
            {"role": "system", "content": CHARACTER_EXTRACTION_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        result = (await chat_completion(
            provider=backend_config["provider"],
            api_key=backend_config["api_key"],
            model=backend_config["model"],
            base_url=backend_config["base_url"],
            messages=llm_messages,
            params=backend_config.get("params", {}),
        ))["content"]

        if "NO_CHANGE" in result.strip():
            logger.info(f"No character changes for session {session_id}")
            return False

        # Parse output: split by --- and extract character name from # header
        blocks = re.split(r"\n---\n", result.strip())
        updated = 0
        for block in blocks:
            block = block.strip()
            if not block:
                continue
            # Extract name from first # header
            match = re.match(r"^#\s+(.+)", block)
            if match:
                char_name = match.group(1).strip()
                char_name = normalize_character_name(char_name)
                await save_character_profile(session_id, char_name, block)
                updated += 1
                logger.info(f"Character profile updated: {char_name} (session {session_id})")

        if updated:
            logger.info(f"{updated} character profiles updated for session {session_id}")
            return True
        return False

    except Exception as exc:
        logger.error(f"Character profile update failed for session {session_id}: {exc}")
        return False


# ── 7b. extract_memory_full (synchronous, replaces memory) ─────────────────

async def extract_memory_full(
    session_id: int,
    all_messages: list[dict[str, str]],
    backend_config: dict[str, Any],
    custom_instruction: str | None = None,
) -> str:
    """Extract memory from FULL conversation. Replaces memory.md entirely. Returns the new memory text."""
    existing_memory = await load_memory(session_id)

    conversation_text = "\n".join(
        f"{m.get('role', 'user')}: {m.get('content', '')}"
        for m in all_messages
    )

    # Truncate to avoid exceeding API request size limits
    max_chars = 80000
    if len(conversation_text) > max_chars:
        conversation_text = conversation_text[-max_chars:]
        # Find first complete line
        nl = conversation_text.find("\n")
        if nl > 0:
            conversation_text = conversation_text[nl + 1:]

    system_prompt = EXTRACTION_FULL_SYSTEM_PROMPT
    if custom_instruction:
        system_prompt += f"\n\nAdditional instruction from user: {custom_instruction}"

    user_prompt = (
        f"## Existing Memory\n{existing_memory}\n\n"
        f"## Full Conversation ({len(all_messages)} messages)\n{conversation_text}\n\n"
        "Produce the complete updated memory document."
    )

    llm_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    result = (await chat_completion(
        provider=backend_config["provider"],
        api_key=backend_config["api_key"],
        model=backend_config["model"],
        base_url=backend_config["base_url"],
        messages=llm_messages,
        params=backend_config.get("params", {}),
    ))["content"]

    # Don't save — return only. User decides via /memory edit.
    logger.info(f"Full memory extraction for session {session_id} (preview only)")
    return result


# ── 7c. extract_memory_rebuild (chunked, processes entire chat.md) ─────────

async def extract_memory_rebuild(
    session_id: int,
    all_messages: list[dict[str, str]],
    backend_config: dict[str, Any],
    custom_instruction: str | None = None,
) -> str:
    """Process entire conversation in chunks and rebuild memory from scratch.
    
    Splits the conversation into ~60K char chunks, processes each sequentially,
    accumulating memory as it goes. Finally produces a clean consolidated memory.
    """
    CHUNK_CHARS = 60000

    # Build all conversation lines
    lines = [
        f"{m.get('role', 'user')}: {m.get('content', '')}"
        for m in all_messages
    ]

    # Split into chunks by character count
    chunks: list[str] = []
    current_chunk: list[str] = []
    current_size = 0
    for line in lines:
        line_len = len(line) + 1  # +1 for newline
        if current_size + line_len > CHUNK_CHARS and current_chunk:
            chunks.append("\n".join(current_chunk))
            current_chunk = []
            current_size = 0
        current_chunk.append(line)
        current_size += line_len
    if current_chunk:
        chunks.append("\n".join(current_chunk))

    logger.info(f"Memory rebuild for session {session_id}: {len(all_messages)} messages, {len(chunks)} chunks")

    accumulated_memory = ""

    system_prompt = EXTRACTION_FULL_SYSTEM_PROMPT
    if custom_instruction:
        system_prompt += f"\n\nAdditional instruction from user: {custom_instruction}"

    for i, chunk in enumerate(chunks):
        user_prompt = (
            f"## Current Memory\n{accumulated_memory}\n\n"
            f"## Conversation (part {i+1}/{len(chunks)})\n{chunk}\n\n"
            "Update the memory document with any new important information from this conversation segment. "
            "Keep existing important items. Remove outdated info. Output the complete updated memory."
        )

        llm_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        accumulated_memory = (await chat_completion(
            provider=backend_config["provider"],
            api_key=backend_config["api_key"],
            model=backend_config["model"],
            base_url=backend_config["base_url"],
            messages=llm_messages,
            params=backend_config.get("params", {}),
        ))["content"]
        logger.info(f"Memory rebuild chunk {i+1}/{len(chunks)} done, memory size: {len(accumulated_memory)}")

        # Persist after each chunk so progress is not lost
        await md_store.write_text(
            session_id,
            "memory_rebuild_preview.md",
            accumulated_memory,
        )

    logger.info(f"Memory rebuild complete for session {session_id}, saved to preview")
    return accumulated_memory


# ── 7d. compact_memory ─────────────────────────────────────────────────────

COMPACT_SYSTEM_PROMPT = (
    "你是一个记忆压缩系统。给定一份角色扮演对话的记忆文档，请将其压缩精炼，保留最重要的信息。\n\n"
    "规则：\n"
    "1. 保留核心人物关系、性格特点、重要情节转折点\n"
    "2. 合并重复或相似的条目\n"
    "3. 删除已过时/不再相关的细节\n"
    "4. 保持原有的markdown标题结构（Characters, Relationships, Key Events等）\n"
    "5. 压缩后的内容应该是原来的 1/3 到 1/2 左右\n"
    "6. 用简洁的语言，每个要点一行\n"
    "7. 直接输出压缩后的完整记忆文档"
)


async def compact_memory(
    session_id: int,
    backend_config: dict[str, Any],
) -> str:
    """压缩memory.md，备份旧文件后用LLM精练。"""
    memory = await load_memory(session_id)
    if not memory or not memory.strip():
        raise ValueError("记忆为空，无需压缩")

    # Backup with timestamp
    now = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    backup_name = f"memory_backup_{now}.md"
    await md_store.write_text(session_id, backup_name, memory)
    backup_path = md_store.file_path(session_id, backup_name)
    logger.info(f"Memory backed up to {backup_path}")

    llm_messages = [
        {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
        {"role": "user", "content": f"以下是需要压缩的记忆文档（{len(memory)}字）：\n\n{memory}"},
    ]

    compacted = (await chat_completion(
        provider=backend_config["provider"],
        api_key=backend_config["api_key"],
        model=backend_config["model"],
        base_url=backend_config["base_url"],
        messages=llm_messages,
        params=backend_config.get("params", {}),
    ))["content"]

    # Save to preview file, not overwriting memory.md
    await md_store.write_text(session_id, "memory_compact_preview.md", compacted)
    logger.info(f"Memory compacted for session {session_id}: {len(memory)} -> {len(compacted)} chars (preview)")
    return compacted, len(memory), len(compacted), backup_path.name


# ── 8. should_extract_memory ───────────────────────────────────────────────

async def migrate_legacy_extract_checkpoint(
    store: MarkdownMemoryStore,
    session_id: int,
    total_messages: int,
) -> MemoryState:
    """Seed V2 extraction checkpoints once from the legacy counter."""
    async with store.transaction(session_id) as transaction:
        state_text = await transaction.read_text("memory_state.md")
        state = await transaction.load_state()
        if state_text.strip():
            return state

        legacy_text = await transaction.read_text(".last_extract_count")
        if not legacy_text.strip():
            return state
        try:
            legacy_count = int(legacy_text.strip())
        except ValueError:
            logger.warning(
                "Ignoring invalid legacy extract checkpoint for session %s",
                session_id,
            )
            return state
        if legacy_count < 0:
            logger.warning(
                "Ignoring negative legacy extract checkpoint for session %s",
                session_id,
            )
            return state

        checkpoint = min(legacy_count, total_messages)
        state = replace(
            state,
            last_memory_message=checkpoint,
            last_character_message=checkpoint,
        )
        await transaction.save_state(state)
        return state


async def should_extract_memory(session_id: int, message_count: int) -> bool:
    """Compatibility predicate backed by V2 state without advancing it."""
    if message_count <= 0:
        return False
    state = await migrate_legacy_extract_checkpoint(
        md_store,
        session_id,
        message_count,
    )
    return (
        message_count - state.last_memory_message
        >= settings.memory_extract_interval_messages
    )


# ── 9. inject_memory_into_prompt ───────────────────────────────────────────

async def inject_memory_into_prompt(session_id: int, system_parts: list[str]) -> None:
    """Load memory.md and prepend relevant memories into the system prompt parts list."""
    memory = await load_memory(session_id)
    if memory and memory.strip():
        system_parts.append(f"[Long-term Memory]\n{memory}")


# ── Helpers for /undo and /retry ───────────────────────────────────────────

async def remove_last_chat_md_entries(session_id: int, count: int = 2) -> None:
    """Remove the last `count` entries from chat.md."""
    async with md_store.transaction(session_id) as transaction:
        text = await transaction.read_text("chat.md")
        if not text:
            return

        # Split on message headers
        pattern = re.compile(r"(?=\n## \[)")
        parts = pattern.split(text)

        if len(parts) <= count:
            # Remove everything
            await transaction.write_text("chat.md", "")
            return

        # Keep all but the last `count` parts
        trimmed = "".join(parts[:-count])
        await transaction.write_text("chat.md", trimmed)


# ── Rolling Summary ────────────────────────────────────────────────────────

SUMMARY_SYSTEM_PROMPT = (
    "你是一个故事回顾助手。根据已有的故事摘要和新的对话内容，生成可独立阅读的完整整体剧情回顾。\n\n"
    "要求：\n"
    "- 以故事回顾的方式书写，不要写成干巴巴的列表\n"
    "- 保持故事连贯性：记录角色、关系、情节发展、情感状态\n"
    "- 关注对角色扮演续写最重要的信息\n"
    "- 不判断剧情线或伏笔是否完成，不输出 [open]、[closed] 或 [done] 标记\n"
    "- 不输出任何真实 Markdown 标题，不输出代码之外的原始 HTML\n"
    "- 使用与对话相同的语言\n"
    "- 直接输出回顾内容，不要加任何前缀说明"
)


async def load_summary(session_id: int) -> str:
    """Read summary.md, return empty string if not found."""
    return await md_store.read_text(session_id, "summary.md")


async def save_summary(session_id: int, text: str) -> None:
    """Write summary.md (overwrite)."""
    await md_store.write_text(session_id, "summary.md", text)


def should_update_summary(
    messages: list[dict[str, Any]],
    max_history_chars: int,
) -> bool:
    """Return True when total message chars exceed max_history_chars."""
    total = sum(len(m.get("content", "")) for m in messages)
    return total > max_history_chars


async def update_rolling_summary(
    session_id: int,
    messages: list[dict[str, Any]],
    backend_config: dict[str, Any],
    max_history_chars: int,
) -> None:
    """Generate one validated overall-plot summary from legacy command input."""
    existing_summary = await load_summary(session_id)

    # Figure out which messages will be kept (from the end)
    kept_chars = 0
    cut_index = len(messages)
    for i in range(len(messages) - 1, -1, -1):
        msg_len = len(messages[i].get("content", ""))
        if kept_chars + msg_len > max_history_chars:
            cut_index = i + 1
            break
        kept_chars += msg_len

    truncated_messages = messages[:cut_index]
    if not truncated_messages:
        return

    # Build text of truncated messages
    truncated_text = "\n".join(
        f"{m.get('role', 'user')}: {m.get('content', '')}"
        for m in truncated_messages
    )

    # Truncate to avoid exceeding API request size limits
    max_text_chars = 80000
    if len(truncated_text) > max_text_chars:
        truncated_text = truncated_text[-max_text_chars:]
        nl = truncated_text.find("\n")
        if nl > 0:
            truncated_text = truncated_text[nl + 1:]

    user_prompt_parts = []
    if existing_summary:
        user_prompt_parts.append(f"已有故事摘要：\n{existing_summary}")
    user_prompt_parts.append(f"需要总结的新对话：\n{truncated_text}")
    user_prompt_parts.append("请生成更新后的完整整体剧情回顾。")

    llm_messages = [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(user_prompt_parts)},
    ]

    result = await chat_completion(
        provider=backend_config["provider"],
        api_key=backend_config["api_key"],
        model=backend_config["model"],
        base_url=backend_config["base_url"],
        messages=llm_messages,
        params=backend_config.get("params", {}),
    )
    document = validate_generated_summary(
        result.get("content"),
        max_tokens=settings.summary_max_tokens,
    )
    await save_summary(session_id, document)
    logger.info("Rolling summary updated for session %s", session_id)


async def append_manual_memory(session_id: int, text: str) -> None:
    """Append a manual memory entry to memory.md."""
    path = md_store.file_path(session_id, "memory.md")
    now = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M")
    entry = f"\n\n### Manual Note [{now}]\n- {text}\n"

    async with md_store.transaction(session_id) as transaction:
        existing = await transaction.read_text("memory.md")
        if not path.exists():
            updated = MEMORY_TEMPLATE + entry
        else:
            updated = existing + entry
        await transaction.write_text("memory.md", updated)
