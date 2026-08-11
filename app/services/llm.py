"""LLM backend abstraction â€“ calls OpenAI-compatible and Anthropic APIs."""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncGenerator

import httpx

logger = logging.getLogger(__name__)


class LLMError(Exception):
    pass


def _empty_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


async def chat_completion(
    *,
    provider: str,
    api_key: str,
    model: str,
    base_url: str,
    messages: list[dict[str, str]],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send a chat-completion request and return a dict with 'content' and 'usage'.

    Supports:
    - ``openai`` / ``custom`` â€“ OpenAI-compatible ``/chat/completions``
    - ``anthropic`` â€“ Anthropic Messages API ``/v1/messages``
    """
    params = params or {}
    timeout = httpx.Timeout(300.0, connect=15.0)

    if provider in ("openai", "custom"):
        return await _openai_compatible(
            api_key=api_key,
            model=model,
            base_url=base_url.rstrip("/"),
            messages=messages,
            params=params,
            timeout=timeout,
        )
    elif provider == "anthropic":
        return await _anthropic(
            api_key=api_key,
            model=model,
            base_url=base_url.rstrip("/") if base_url else "https://api.anthropic.com",
            messages=messages,
            params=params,
            timeout=timeout,
        )
    else:
        raise LLMError(f"Unknown provider: {provider}")


# â”€â”€ OpenAI-compatible â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

async def _openai_compatible(
    *,
    api_key: str,
    model: str,
    base_url: str,
    messages: list[dict[str, str]],
    params: dict[str, Any],
    timeout: httpx.Timeout,
) -> dict[str, Any]:
    url = f"{base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body: dict[str, Any] = {"model": model, "messages": messages, **params}

    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(url, headers=headers, json=body)
        if resp.status_code != 200:
            raise LLMError(f"OpenAI API error {resp.status_code}: {resp.text}")
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return {
            "content": content,
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
        }


# â”€â”€ Anthropic Messages API â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

async def _anthropic(
    *,
    api_key: str,
    model: str,
    base_url: str,
    messages: list[dict[str, str]],
    params: dict[str, Any],
    timeout: httpx.Timeout,
) -> dict[str, Any]:
    url = f"{base_url}/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }

    # Anthropic requires system as a top-level param, not in messages
    system_text = ""
    api_messages: list[dict[str, str]] = []
    for m in messages:
        if m["role"] == "system":
            system_text += ("\n\n" if system_text else "") + m["content"]
        else:
            api_messages.append(m)

    # Ensure messages alternate user/assistant; merge consecutive same-role
    api_messages = _merge_consecutive_roles(api_messages)

    body: dict[str, Any] = {
        "model": model,
        "messages": api_messages,
        "max_tokens": params.pop("max_tokens", 4096),
        **params,
    }
    if system_text:
        body["system"] = system_text

    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(url, headers=headers, json=body)
        if resp.status_code != 200:
            raise LLMError(f"Anthropic API error {resp.status_code}: {resp.text}")
        data = resp.json()
        content = data["content"][0]["text"]
        usage = data.get("usage", {})
        return {
            "content": content,
            "usage": {
                "prompt_tokens": usage.get("input_tokens", 0),
                "completion_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            },
        }


# â”€â”€ Streaming variants â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

async def chat_completion_stream(
    *,
    provider: str,
    api_key: str,
    model: str,
    base_url: str,
    messages: list[dict[str, str]],
    params: dict[str, Any] | None = None,
) -> AsyncGenerator[str | dict, None]:
    """Yield text chunks as they stream from the LLM.

    The final yielded item is a dict with 'usage' info (if available).
    All other items are text strings (content deltas).
    """
    params = params or {}
    timeout = httpx.Timeout(300.0, connect=15.0)

    if provider in ("openai", "custom"):
        async for chunk in _openai_compatible_stream(
            api_key=api_key,
            model=model,
            base_url=base_url.rstrip("/"),
            messages=messages,
            params=params,
            timeout=timeout,
        ):
            yield chunk
    elif provider == "anthropic":
        async for chunk in _anthropic_stream(
            api_key=api_key,
            model=model,
            base_url=base_url.rstrip("/") if base_url else "https://api.anthropic.com",
            messages=messages,
            params=params,
            timeout=timeout,
        ):
            yield chunk
    else:
        raise LLMError(f"Unknown provider: {provider}")


async def _openai_compatible_stream(
    *,
    api_key: str,
    model: str,
    base_url: str,
    messages: list[dict[str, str]],
    params: dict[str, Any],
    timeout: httpx.Timeout,
) -> AsyncGenerator[str | dict, None]:
    url = f"{base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body: dict[str, Any] = {
        "model": model, "messages": messages, "stream": True,
        "stream_options": {"include_usage": True},
        **params,
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", url, headers=headers, json=body) as resp:
            if resp.status_code != 200:
                text = await resp.aread()
                raise LLMError(f"OpenAI API error {resp.status_code}: {text.decode()}")
            usage = _empty_usage()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    # Check for usage in the final chunk
                    if data.get("usage"):
                        u = data["usage"]
                        usage = {
                            "prompt_tokens": u.get("prompt_tokens", 0),
                            "completion_tokens": u.get("completion_tokens", 0),
                            "total_tokens": u.get("total_tokens", 0),
                        }
                    delta = data["choices"][0].get("delta", {}) if data.get("choices") else {}
                    content = delta.get("content")
                    if content:
                        yield content
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
            yield {"usage": usage}


async def _anthropic_stream(
    *,
    api_key: str,
    model: str,
    base_url: str,
    messages: list[dict[str, str]],
    params: dict[str, Any],
    timeout: httpx.Timeout,
) -> AsyncGenerator[str | dict, None]:
    url = f"{base_url}/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }

    system_text = ""
    api_messages: list[dict[str, str]] = []
    for m in messages:
        if m["role"] == "system":
            system_text += ("\n\n" if system_text else "") + m["content"]
        else:
            api_messages.append(m)

    api_messages = _merge_consecutive_roles(api_messages)

    body: dict[str, Any] = {
        "model": model,
        "messages": api_messages,
        "max_tokens": params.pop("max_tokens", 4096),
        "stream": True,
        **params,
    }
    if system_text:
        body["system"] = system_text

    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", url, headers=headers, json=body) as resp:
            if resp.status_code != 200:
                text = await resp.aread()
                raise LLMError(f"Anthropic API error {resp.status_code}: {text.decode()}")
            usage = _empty_usage()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                try:
                    data = json.loads(data_str)
                    if data.get("type") == "message_start":
                        u = data.get("message", {}).get("usage", {})
                        usage["prompt_tokens"] = u.get("input_tokens", 0)
                    elif data.get("type") == "content_block_delta":
                        delta = data.get("delta", {})
                        text = delta.get("text")
                        if text:
                            yield text
                    elif data.get("type") == "message_delta":
                        u = data.get("usage", {})
                        usage["completion_tokens"] = u.get("output_tokens", 0)
                        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
                except (json.JSONDecodeError, KeyError):
                    continue
            yield {"usage": usage}


# â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _merge_consecutive_roles(
    messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Merge consecutive messages of the same role (required by Anthropic)."""
    if not messages:
        return messages
    merged: list[dict[str, str]] = [messages[0].copy()]
    for m in messages[1:]:
        if m["role"] == merged[-1]["role"]:
            merged[-1]["content"] += "\n\n" + m["content"]
        else:
            merged.append(m.copy())
    # Anthropic requires the first message to be from user
    if merged and merged[0]["role"] != "user":
        merged.insert(0, {"role": "user", "content": "[Start]"})
    return merged
