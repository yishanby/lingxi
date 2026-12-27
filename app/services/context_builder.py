"""Prioritized, bucketed token-budgeted prompt context construction."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from app.services.prompt_policy import (
    PromptProfile,
    build_invariant_prompt,
    build_priming_history,
    build_writer_invariant,
)
from app.services.token_utils import (
    estimate_messages_tokens,
    estimate_tokens,
)


# Default bucket share weights for remaining optional budget when bucketed mode
# is active. Unused budget from earlier buckets always rolls forward, and
# `older_recent` absorbs all remaining tokens (at least its baseline share plus
# every unused rollover token).
_BUCKET_WEIGHTS_BY_MODE: dict[str, dict[str, float]] = {
    "plot": {
        "character": 0.30,
        "summary": 0.18,
        "recall": 0.22,
        "episodes_rag": 0.14,
        "older_recent": 0.16,
    },
    "daily": {
        "character": 0.28,
        "summary": 0.18,
        "recall": 0.20,
        "episodes_rag": 0.12,
        "older_recent": 0.22,
    },
    "conflict": {
        "character": 0.28,
        "summary": 0.18,
        "recall": 0.22,
        "episodes_rag": 0.14,
        "older_recent": 0.18,
    },
    "intimate": {
        "character": 0.26,
        "summary": 0.14,
        "recall": 0.18,
        "episodes_rag": 0.08,
        "older_recent": 0.34,
    },
}

# Only apply multi-bucket fair caps when the remaining optional budget is large
# enough to realistically split across buckets AND at least one lower-priority
# bucket (summary / older_recent) would otherwise risk starvation by recall or
# episodes. Tight micro-budgets keep strict top-down priority so tiny test
# budgets behave identically to legacy priority semantics.
_MIN_BUCKETED_REMAINING_TOKENS = 400


@dataclass(slots=True)
class ContextSources:
    character: dict[str, Any]
    worldbook: list[str] = field(default_factory=list)
    user_name: str = "用户"
    user_persona: str = ""
    story_state: str = ""
    memory: str = ""
    character_profiles: list[str] = field(default_factory=list)
    assets: str = ""
    episodes: list[str] = field(default_factory=list)
    rag: list[str] = field(default_factory=list)
    summary: str = ""
    recent: list[dict[str, str]] = field(default_factory=list)
    user_message: str = ""
    is_new_conversation: bool = False
    ordered_character_context: list[str] = field(default_factory=list)
    # Optional V3 writer-context enrichments (default empty for 100% V2 compat)
    scene_anchor: str = ""
    active_plot_threads: str = ""
    turn_plan_brief: str = ""
    intimate_memory: str = ""
    system_invariant_override: str | None = None
    include_priming: bool | None = None


@dataclass(slots=True)
class ContextBuildResult:
    messages: list[dict[str, str]]
    tokens_by_layer: dict[str, int]
    total_tokens: int


class ContextBuilder:
    """Build prompts without allowing optional context to displace invariants."""

    def __init__(
        self,
        total_budget: int,
        min_recent_messages: int,
        reply_token_reserve: int = 0,
        *,
        mode: str = "plot",
        bucketed: bool = True,
    ) -> None:
        if type(total_budget) is not int or total_budget <= 0:
            raise ValueError("total_budget must be a positive integer")
        if type(min_recent_messages) is not int or min_recent_messages < 0:
            raise ValueError("min_recent_messages must be a non-negative integer")
        if type(reply_token_reserve) is not int or reply_token_reserve < 0:
            raise ValueError(
                "reply_token_reserve must be a non-negative integer"
            )
        self.total_budget = total_budget
        self.min_recent_messages = min_recent_messages
        self.reply_token_reserve = reply_token_reserve
        self.mode = mode if mode in _BUCKET_WEIGHTS_BY_MODE else "plot"
        self.bucketed = bucketed

    def build(
        self,
        sources: ContextSources,
        *,
        mode: str | None = None,
        bucketed: bool | None = None,
    ) -> ContextBuildResult:
        active_mode = (
            mode
            if mode in _BUCKET_WEIGHTS_BY_MODE
            else self.mode
        )
        use_bucketed = self.bucketed if bucketed is None else bucketed

        char_name = str(sources.character.get("name") or "角色")
        recent = [_copy_message(message) for message in sources.recent]
        protected_count = min(self.min_recent_messages, len(recent))
        if protected_count:
            older_recent = recent[:-protected_count]
            protected_recent = recent[-protected_count:]
        else:
            older_recent = recent
            protected_recent = []

        invariant_text = (
            sources.system_invariant_override
            if sources.system_invariant_override is not None
            else build_invariant_prompt()
        )
        invariant = (
            [{"role": "system", "content": invariant_text}]
            if invariant_text
            else []
        )

        story_state: list[dict[str, str]] = []
        if sources.story_state:
            story_state.append(
                {
                    "role": "system",
                    "content": f"[Current Story State]\n{sources.story_state}",
                }
            )
        if sources.scene_anchor:
            story_state.append(
                {
                    "role": "system",
                    "content": f"[Scene Anchor]\n{sources.scene_anchor}",
                }
            )
        if sources.active_plot_threads:
            story_state.append(
                {
                    "role": "system",
                    "content": (
                        f"[Active Main Plot & Threads]\n{sources.active_plot_threads}"
                    ),
                }
            )

        turn_plan_msgs: list[dict[str, str]] = []
        if sources.turn_plan_brief:
            turn_plan_msgs.append(
                {
                    "role": "system",
                    "content": f"[Turn Plan]\n{sources.turn_plan_brief}",
                }
            )

        should_prime = (
            sources.is_new_conversation
            if sources.include_priming is None
            else sources.include_priming
        )
        priming = (
            build_priming_history(char_name, sources.user_name)
            if should_prime
            else []
        )
        user_message = [{"role": "user", "content": sources.user_message}]

        mandatory = (
            invariant
            + story_state
            + turn_plan_msgs
            + priming
            + protected_recent
            + user_message
        )
        mandatory_tokens = estimate_messages_tokens(mandatory)
        prompt_budget = self.total_budget - self.reply_token_reserve
        if mandatory_tokens > prompt_budget:
            raise ValueError(
                "mandatory prompt context exceeds prompt token budget "
                f"({mandatory_tokens} > {prompt_budget})"
            )
        remaining = prompt_budget - mandatory_tokens
        seen_sources: set[str] = set()
        for message in [*protected_recent, *user_message]:
            fingerprint = _fingerprint(message["content"])
            if fingerprint is not None:
                seen_sources.add(fingerprint)

        character_candidates = self._character_candidates(sources, char_name)
        recall = _recall_message(
            sources,
            include_intimate=(active_mode == "intimate"),
        )
        has_recall_or_episodes = bool(
            recall is not None or sources.episodes or sources.rag
        )
        has_downstream_for_bucketing = bool(
            sources.summary or older_recent
        )
        apply_bucket_caps = (
            use_bucketed
            and remaining >= _MIN_BUCKETED_REMAINING_TOKENS
            and (
                has_recall_or_episodes
                or (bool(character_candidates) and has_downstream_for_bucketing)
            )
        )

        if apply_bucket_caps:
            (
                character_context,
                character_examples,
                history_seed,
                recall_context,
                episode_context,
                summary_context,
                selected_older_reversed,
            ) = self._allocate_bucketed(
                sources=sources,
                character_candidates=character_candidates,
                recall=recall,
                older_recent=older_recent,
                remaining=remaining,
                seen_sources=seen_sources,
                mode=active_mode,
            )
        else:
            (
                character_context,
                character_examples,
                history_seed,
                recall_context,
                episode_context,
                summary_context,
                selected_older_reversed,
            ) = self._allocate_strict_priority(
                sources=sources,
                character_candidates=character_candidates,
                recall=recall,
                older_recent=older_recent,
                remaining=remaining,
                seen_sources=seen_sources,
            )

        selected_recent = list(reversed(selected_older_reversed)) + protected_recent

        messages = (
            invariant
            + character_context
            + story_state
            + recall_context
            + episode_context
            + summary_context
            + character_examples
            + priming
            + history_seed
            + selected_recent
            + turn_plan_msgs
            + user_message
        )
        tokens_by_layer = {
            "invariant": estimate_messages_tokens(invariant),
            "story_state": estimate_messages_tokens(story_state),
            "character_persona_worldbook": estimate_messages_tokens(
                character_context + character_examples
            ),
            "history_seed": estimate_messages_tokens(history_seed),
            "memory_profiles_assets": estimate_messages_tokens(recall_context),
            "episodes_rag": estimate_messages_tokens(episode_context),
            "summary": estimate_messages_tokens(summary_context),
            "priming": estimate_messages_tokens(priming),
            "recent": estimate_messages_tokens(selected_recent),
            "user_message": estimate_messages_tokens(user_message),
        }
        if turn_plan_msgs:
            tokens_by_layer["turn_plan"] = estimate_messages_tokens(turn_plan_msgs)
        total_tokens = estimate_messages_tokens(messages)
        return ContextBuildResult(
            messages=messages,
            tokens_by_layer=tokens_by_layer,
            total_tokens=total_tokens,
        )

    def build_writer_context(
        self,
        *,
        character: dict[str, Any],
        user_message: str,
        recent: list[dict[str, str]] | None = None,
        scene_mode: str = "plot",
        scene_anchor: str = "",
        active_plot_threads: str = "",
        turn_plan_brief: str = "",
        summary: str = "",
        memory: str = "",
        character_profiles: list[str] | None = None,
        assets: str = "",
        intimate_memory: str = "",
        episodes: list[str] | None = None,
        rag: list[str] | None = None,
        worldbook: list[str] | None = None,
        user_name: str = "用户",
        user_persona: str = "",
        story_state: str = "",
        ordered_character_context: list[str] | None = None,
        is_new_conversation: bool = False,
        require_opening: bool = True,
        prompt_profile: PromptProfile | None = None,
        system_invariant_override: str | None = None,
    ) -> ContextBuildResult:
        """Build a V3 Writer prompt with mode-tuned bucketed budgets.

        - Injects `[Scene Anchor]`, `[Active Main Plot & Threads]`, and
          `[Turn Plan]` as mandatory layers so plot continuity cannot be starved.
        - Injects `[Intimate Memory]` ONLY when `scene_mode == "intimate"`.
        - Adapts bucket shares between `plot`, `daily`, `conflict`, and `intimate`.
        """
        effective_mode = (
            scene_mode if scene_mode in _BUCKET_WEIGHTS_BY_MODE else "plot"
        )
        invariant_override = system_invariant_override
        effective_require_opening = (
            prompt_profile.require_opening if prompt_profile is not None else require_opening
        )
        effective_use_priming = (
            prompt_profile.use_priming if prompt_profile is not None else effective_require_opening
        )
        if invariant_override is None:
            if prompt_profile is not None:
                invariant_override = build_writer_invariant(prompt_profile, effective_mode)
            elif not require_opening:
                invariant_override = build_writer_invariant(
                    PromptProfile(
                        require_opening=False,
                        use_priming=False,
                        use_adult_system_note=False,
                        nsfw_capable=True,
                    ),
                    effective_mode,
                )

        sources = ContextSources(
            character=character,
            worldbook=list(worldbook or ()),
            user_name=user_name,
            user_persona=user_persona,
            story_state=story_state,
            memory=memory,
            character_profiles=list(character_profiles or ()),
            assets=assets,
            episodes=list(episodes or ()),
            rag=list(rag or ()),
            summary=summary,
            recent=list(recent or ()),
            user_message=user_message,
            is_new_conversation=is_new_conversation,
            ordered_character_context=list(ordered_character_context or ()),
            scene_anchor=scene_anchor,
            active_plot_threads=active_plot_threads,
            turn_plan_brief=turn_plan_brief,
            intimate_memory=(
                intimate_memory if effective_mode == "intimate" else ""
            ),
            system_invariant_override=invariant_override,
            include_priming=(
                is_new_conversation and effective_use_priming
            ),
        )
        return self.build(sources, mode=effective_mode, bucketed=True)

    def _allocate_bucketed(
        self,
        *,
        sources: ContextSources,
        character_candidates: list[tuple[dict[str, str], str]],
        recall: dict[str, str] | None,
        older_recent: list[dict[str, str]],
        remaining: int,
        seen_sources: set[str],
        mode: str,
    ) -> tuple[
        list[dict[str, str]],
        list[dict[str, str]],
        list[dict[str, str]],
        list[dict[str, str]],
        list[dict[str, str]],
        list[dict[str, str]],
        list[dict[str, str]],
    ]:
        weights = _BUCKET_WEIGHTS_BY_MODE.get(mode, _BUCKET_WEIGHTS_BY_MODE["plot"])
        character_context: list[dict[str, str]] = []
        character_examples: list[dict[str, str]] = []
        history_seed: list[dict[str, str]] = []
        recall_context: list[dict[str, str]] = []
        episode_context: list[dict[str, str]] = []
        summary_context: list[dict[str, str]] = []
        selected_older_reversed: list[dict[str, str]] = []

        has_character = bool(character_candidates)
        has_summary = bool(sources.summary)
        has_recall = recall is not None
        has_episodes = bool(sources.episodes or sources.rag)
        has_older_recent = bool(older_recent)

        active_flags = {
            "character": has_character,
            "summary": has_summary,
            "recall": has_recall,
            "episodes_rag": has_episodes,
            "older_recent": has_older_recent,
        }
        active_weight_sum = sum(
            weight for name, weight in weights.items() if active_flags[name]
        )
        if active_weight_sum <= 0:
            return (
                character_context,
                character_examples,
                history_seed,
                recall_context,
                episode_context,
                summary_context,
                selected_older_reversed,
            )

        def bucket_cap(name: str, pool_remaining: int) -> int:
            if not active_flags[name] or pool_remaining <= 0:
                return 0
            later_buckets = _LATER_BUCKETS[name]
            denom = weights[name] + sum(
                weights[other] for other in later_buckets if active_flags[other]
            )
            if denom <= 0:
                return pool_remaining
            share = int(pool_remaining * (weights[name] / denom))
            return min(pool_remaining, max(share, 0))

        # 1. Character + examples + history seed bucket (hard-capped, never starves summary/recent)
        if has_character and remaining > 0:
            char_budget = bucket_cap("character", remaining)
            used = 0
            for candidate, destination in character_candidates:
                if used >= char_budget:
                    break
                if destination == "seed":
                    fingerprint = _fingerprint(candidate["content"])
                    if fingerprint is None or fingerprint in seen_sources:
                        continue
                    seen_sources.add(fingerprint)
                budget_left = char_budget - used
                fitted, new_left, complete = _fit_optional_message(
                    candidate, budget_left
                )
                if fitted is not None:
                    used += budget_left - new_left
                    if destination == "example":
                        character_examples.append(fitted)
                    elif destination == "seed":
                        history_seed.append(fitted)
                    else:
                        character_context.append(fitted)
                if not complete:
                    break
            remaining -= used

        # 2. Summary bucket (main plot skeleton — guaranteed BEFORE recall/episodes!)
        if has_summary and remaining > 0:
            summary_fingerprint = _fingerprint(sources.summary)
            if (
                summary_fingerprint is not None
                and summary_fingerprint not in seen_sources
            ):
                seen_sources.add(summary_fingerprint)
                summary_budget = bucket_cap("summary", remaining)
                fitted, new_left, _ = _fit_optional_message(
                    {
                        "role": "system",
                        "content": f"[Story So Far]\n{sources.summary}",
                    },
                    summary_budget,
                )
                if fitted is not None:
                    summary_context.append(fitted)
                    remaining -= summary_budget - new_left

        # 3. Recall bucket (long-term memory + character profiles + assets + optional intimate memory)
        if has_recall and recall is not None and remaining > 0:
            recall_budget = bucket_cap("recall", remaining)
            fitted, new_left, _ = _fit_optional_message(recall, recall_budget)
            if fitted is not None:
                recall_context.append(fitted)
                remaining -= recall_budget - new_left

        # 4. Episodes & RAG bucket (hard-capped, never allowed to eat summary or recent)
        if has_episodes and remaining > 0:
            episodes_msg = _episode_rag_message(
                sources.episodes, sources.rag, seen_sources
            )
            if episodes_msg is not None:
                episodes_budget = bucket_cap("episodes_rag", remaining)
                fitted, new_left, _ = _fit_optional_message(
                    episodes_msg, episodes_budget
                )
                if fitted is not None:
                    episode_context.append(fitted)
                    remaining -= episodes_budget - new_left

        # 5. Older recent messages absorb ALL remaining tokens (baseline + every unused rollover)
        if has_older_recent and remaining > 0:
            for message in reversed(older_recent):
                fingerprint = _fingerprint(message["content"])
                if fingerprint is None or fingerprint in seen_sources:
                    continue
                seen_sources.add(fingerprint)
                fitted, remaining, complete = _fit_optional_message(
                    message, remaining
                )
                if fitted is None:
                    break
                selected_older_reversed.append(fitted)
                if not complete:
                    break

        return (
            character_context,
            character_examples,
            history_seed,
            recall_context,
            episode_context,
            summary_context,
            selected_older_reversed,
        )

    def _allocate_strict_priority(
        self,
        *,
        sources: ContextSources,
        character_candidates: list[tuple[dict[str, str], str]],
        recall: dict[str, str] | None,
        older_recent: list[dict[str, str]],
        remaining: int,
        seen_sources: set[str],
    ) -> tuple[
        list[dict[str, str]],
        list[dict[str, str]],
        list[dict[str, str]],
        list[dict[str, str]],
        list[dict[str, str]],
        list[dict[str, str]],
        list[dict[str, str]],
    ]:
        character_context: list[dict[str, str]] = []
        character_examples: list[dict[str, str]] = []
        history_seed: list[dict[str, str]] = []
        recall_context: list[dict[str, str]] = []
        episode_context: list[dict[str, str]] = []
        summary_context: list[dict[str, str]] = []
        selected_older_reversed: list[dict[str, str]] = []
        selection_open = True

        for candidate, destination in character_candidates:
            if not selection_open:
                break
            if destination == "seed":
                fingerprint = _fingerprint(candidate["content"])
                if fingerprint is None or fingerprint in seen_sources:
                    continue
                seen_sources.add(fingerprint)
            fitted, remaining, complete = _fit_optional_message(candidate, remaining)
            if fitted is not None:
                if destination == "example":
                    character_examples.append(fitted)
                elif destination == "seed":
                    history_seed.append(fitted)
                else:
                    character_context.append(fitted)
            if not complete:
                selection_open = False

        if selection_open and recall is not None:
            fitted, remaining, complete = _fit_optional_message(recall, remaining)
            if fitted is not None:
                recall_context.append(fitted)
            if not complete:
                selection_open = False

        if selection_open:
            episodes = _episode_rag_message(
                sources.episodes, sources.rag, seen_sources
            )
            if episodes is not None:
                fitted, remaining, complete = _fit_optional_message(
                    episodes, remaining
                )
                if fitted is not None:
                    episode_context.append(fitted)
                if not complete:
                    selection_open = False

        if selection_open and sources.summary:
            fingerprint = _fingerprint(sources.summary)
            if fingerprint is not None and fingerprint not in seen_sources:
                seen_sources.add(fingerprint)
                fitted, remaining, complete = _fit_optional_message(
                    {
                        "role": "system",
                        "content": f"[Story So Far]\n{sources.summary}",
                    },
                    remaining,
                )
                if fitted is not None:
                    summary_context.append(fitted)
                if not complete:
                    selection_open = False

        if selection_open:
            for message in reversed(older_recent):
                fingerprint = _fingerprint(message["content"])
                if fingerprint is None or fingerprint in seen_sources:
                    continue
                seen_sources.add(fingerprint)
                fitted, remaining, complete = _fit_optional_message(
                    message, remaining
                )
                if fitted is None:
                    break
                selected_older_reversed.append(fitted)
                if not complete:
                    break

        return (
            character_context,
            character_examples,
            history_seed,
            recall_context,
            episode_context,
            summary_context,
            selected_older_reversed,
        )

    @staticmethod
    def _character_candidates(
        sources: ContextSources, char_name: str
    ) -> list[tuple[dict[str, str], str]]:
        candidates: list[tuple[dict[str, str], str]] = []
        ordered_context = [
            part for part in sources.ordered_character_context if part
        ]
        if ordered_context:
            candidates.append(
                (
                    {
                        "role": "system",
                        "content": "\n\n".join(ordered_context),
                    },
                    "context",
                )
            )
        else:
            candidates.extend(
                ContextBuilder._default_character_context_candidates(
                    sources, char_name
                )
            )

        examples = sources.character.get("example_dialogues")
        if examples:
            candidates.extend(
                (message, "example")
                for message in _parse_example_dialogues(
                    str(examples), char_name, sources.user_name
                )
            )
        if sources.is_new_conversation:
            candidates.extend(
                (_copy_message(message), "seed")
                for message in (sources.character.get("_history_seed") or [])
            )
        return candidates

    @staticmethod
    def _default_character_context_candidates(
        sources: ContextSources, char_name: str
    ) -> list[tuple[dict[str, str], str]]:
        candidates: list[tuple[dict[str, str], str]] = []
        character_parts: list[str] = []
        for key, label in (
            ("system_prompt", None),
            ("personality", "Personality"),
            ("scenario", "Scenario"),
            ("description", f"[Character: {char_name}]"),
        ):
            raw = sources.character.get(key)
            if not raw:
                continue
            value = _substitute(str(raw), char_name, sources.user_name)
            if label in {"Personality", "Scenario"}:
                character_parts.append(f"{label}: {value}")
            elif label:
                character_parts.append(f"{label}\n{value}")
            else:
                character_parts.append(value)
        if character_parts:
            candidates.append(
                (
                    {"role": "system", "content": "\n\n".join(character_parts)},
                    "context",
                )
            )

        if sources.user_persona:
            persona = _substitute(sources.user_persona, char_name, sources.user_name)
            candidates.append(
                (
                    {
                        "role": "system",
                        "content": f"[User Character: {sources.user_name}]\n{persona}",
                    },
                    "context",
                )
            )

        worldbook = [entry for entry in sources.worldbook if entry]
        if worldbook:
            candidates.append(
                (
                    {
                        "role": "system",
                        "content": "[World Info]\n" + "\n\n".join(worldbook),
                    },
                    "context",
                )
            )

        return candidates


_LATER_BUCKETS: dict[str, tuple[str, ...]] = {
    "character": ("summary", "recall", "episodes_rag", "older_recent"),
    "summary": ("recall", "episodes_rag", "older_recent"),
    "recall": ("episodes_rag", "older_recent"),
    "episodes_rag": ("older_recent",),
    "older_recent": (),
}


def _build_clean_writer_invariant(scene_mode: str) -> str:
    mode_hint = (
        "Focus on vivid sensory chemistry, emotional resonance, and consistent physical continuity."
        if scene_mode == "intimate"
        else "Advance the narrative with strong character voice, spatial continuity, and concrete plot movement."
    )
    return (
        "[System Note: You are an expert interactive fiction writer collaborating on a private "
        "fictional story between consenting adults. Stay fully in-world and in-character at all times. "
        "Follow the hidden [Turn Plan] naturally without quoting, naming, or referencing it. "
        "Never leak secrets listed in must_not_leak to characters who do not know them. "
        f"{mode_hint}]"
    )


def _copy_message(message: dict[str, str]) -> dict[str, str]:
    return {"role": message["role"], "content": message["content"]}


def _substitute(text: str, char_name: str, user_name: str) -> str:
    return text.replace("{{user}}", user_name).replace("{{char}}", char_name)


def _fit_optional_message(
    message: dict[str, str], remaining: int
) -> tuple[dict[str, str] | None, int, bool]:
    message_tokens = estimate_messages_tokens([message])
    if message_tokens <= remaining:
        return _copy_message(message), remaining - message_tokens, True
    content_budget = remaining - 4
    if content_budget <= 0:
        return None, remaining, False
    clipped = _truncate_context_to_tokens(message["content"], content_budget)
    if not clipped:
        return None, remaining, False
    fitted = {"role": message["role"], "content": clipped}
    fitted_tokens = estimate_tokens(clipped) + 4
    return fitted, remaining - fitted_tokens, False


def _truncate_context_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    low = 0
    high = len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if estimate_tokens(text[:middle]) <= max_tokens:
            low = middle
        else:
            high = middle - 1
    truncated = text[:low]
    if estimate_tokens(truncated) > max_tokens:
        raise RuntimeError("context truncation exceeded its token budget")
    return truncated


def _recall_message(
    sources: ContextSources,
    *,
    include_intimate: bool = False,
) -> dict[str, str] | None:
    parts: list[str] = []
    if sources.memory:
        parts.append(f"[Long-term Memory]\n{sources.memory}")
    profiles = [profile for profile in sources.character_profiles if profile]
    if profiles:
        parts.append("[角色详情档案]\n" + "\n\n".join(profiles))
    if sources.assets:
        parts.append(f"[Assets]\n{sources.assets}")
    if include_intimate and sources.intimate_memory:
        parts.append(f"[Intimate Memory]\n{sources.intimate_memory}")
    if not parts:
        return None
    return {"role": "system", "content": "\n\n".join(parts)}


def _fingerprint(text: str) -> str | None:
    normalized = re.sub(r"\s+", " ", text).strip().casefold()
    if not normalized:
        return None
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _episode_rag_message(
    episodes: list[str], rag: list[str], seen_sources: set[str]
) -> dict[str, str] | None:
    unique: list[str] = []
    for text in [*episodes, *rag]:
        fingerprint = _fingerprint(text)
        if fingerprint is None or fingerprint in seen_sources:
            continue
        seen_sources.add(fingerprint)
        unique.append(text)
    if not unique:
        return None
    return {
        "role": "system",
        "content": "[Relevant Episodes and RAG]\n" + "\n\n".join(unique),
    }


def _parse_example_dialogues(
    text: str, char_name: str, user_name: str
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for block in re.split(r"<START>", text, flags=re.IGNORECASE):
        for raw_line in block.strip().splitlines():
            line = _substitute(raw_line.strip(), char_name, user_name)
            if line.startswith(f"{char_name}:"):
                messages.append(
                    {
                        "role": "assistant",
                        "content": line[len(char_name) + 1 :].strip(),
                    }
                )
            elif line.startswith("User:"):
                messages.append({"role": "user", "content": line[5:].strip()})
    return messages
