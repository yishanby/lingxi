"""LLM backend abstraction – calls OpenAI-compatible, Responses API, and Anthropic APIs."""

from __future__ import annotations

import json
import re
import logging
from typing import Any, AsyncGenerator

import httpx

logger = logging.getLogger(__name__)


class LLMError(Exception):
    pass



_UNSUPPORTED_PARAM_RE = re.compile(
    r"Unsupported parameter:\s*['\"]([A-Za-z0-9_]+)['\"]",
    re.IGNORECASE,
)


def _strip_unsupported_param(body: dict[str, Any], error_text: str) -> str | None:
    """If an OpenAI-compatible gateway rejects an unsupported sampling param, drop it for one retry."""
    m = _UNSUPPORTED_PARAM_RE.search(error_text or "")
    if not m:
        return None
    bad_key = m.group(1)
    if bad_key in body and bad_key not in ("model", "messages", "stream"):
        body.pop(bad_key, None)
        return bad_key
    return None


def _empty_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _is_responses_api(provider: str, base_url: str, params: dict[str, Any]) -> bool:
    """Determine if a request should use the OpenAI Responses API (/responses)."""
    if provider in ("responses", "openai_responses"):
        return True
    if params.get("api_type") == "responses" or params.get("endpoint") == "responses":
        return True
    clean_base = base_url.rstrip("/").lower()
    if clean_base.endswith("/responses"):
        return True
    return False


def _extract_text_from_responses_data(data: dict[str, Any]) -> str:
    """Extract plain text from an OpenAI Responses API response object."""
    # Direct output_text convenience field
    if "output_text" in data and isinstance(data["output_text"], str):
        return data["output_text"]

    output = data.get("output")
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                # Check item type
                item_type = item.get("type")
                if item_type == "message":
                    content = item.get("content")
                    if isinstance(content, str):
                        parts.append(content)
                    elif isinstance(content, list):
                        for block in content:
                            if isinstance(block, str):
                                parts.append(block)
                            elif isinstance(block, dict):
                                if block.get("type") == "text" or "text" in block:
                                    parts.append(block.get("text", ""))
                elif item_type == "text" or "text" in item:
                    parts.append(item.get("text", ""))
                elif "content" in item:
                    content = item["content"]
                    if isinstance(content, str):
                        parts.append(content)
                    elif isinstance(content, list):
                        for block in content:
                            if isinstance(block, str):
                                parts.append(block)
                            elif isinstance(block, dict):
                                parts.append(block.get("text", "") or block.get("content", ""))
        return "".join(parts)

    # Fallback: choices (if response was wrapped or structured like chat/completions)
    if "choices" in data and isinstance(data["choices"], list) and data["choices"]:
        choice = data["choices"][0]
        if isinstance(choice, dict):
            if "message" in choice and isinstance(choice["message"], dict):
                return choice["message"].get("content") or ""
            if "text" in choice:
                return choice.get("text") or ""

    return ""


def _extract_usage_from_responses_data(data: dict[str, Any]) -> dict[str, int]:
    """Map usage fields from Responses API response."""
    u = data.get("usage", {})
    if not isinstance(u, dict):
        return _empty_usage()
    prompt_tokens = u.get("input_tokens", u.get("prompt_tokens", 0))
    completion_tokens = u.get("output_tokens", u.get("completion_tokens", 0))
    total_tokens = u.get("total_tokens", prompt_tokens + completion_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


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
    - ``openai`` / ``custom`` – OpenAI-compatible ``/chat/completions`` or ``/responses``
    - ``responses`` / ``openai_responses`` – OpenAI Responses API ``/responses``
    - ``anthropic`` – Anthropic Messages API ``/v1/messages``
    """
    params = params or {}
    timeout = httpx.Timeout(300.0, connect=15.0)

    if provider in ("responses", "openai_responses") or _is_responses_api(provider, base_url, params):
        return await _openai_responses(
            api_key=api_key,
            model=model,
            base_url=base_url.rstrip("/"),
            messages=messages,
            params=params,
            timeout=timeout,
        )
    elif provider in ("openai", "custom"):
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


# ── OpenAI Responses API ──────────────────────────────────────────────────

async def _openai_responses(
    *,
    api_key: str,
    model: str,
    base_url: str,
    messages: list[dict[str, str]],
    params: dict[str, Any],
    timeout: httpx.Timeout,
) -> dict[str, Any]:
    clean_base = base_url.rstrip("/")
    if clean_base.endswith("/responses"):
        url = clean_base
    else:
        url = f"{clean_base}/responses"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Filter internal meta-params
    call_params = {k: v for k, v in params.items() if k not in ("api_type", "endpoint")}

    body: dict[str, Any] = {
        "model": model,
        "input": messages,
        **call_params,
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(url, headers=headers, json=body)
        if resp.status_code != 200:
            raise LLMError(f"OpenAI Responses API error {resp.status_code}: {resp.text}")
        data = resp.json()
        content = _extract_text_from_responses_data(data)
        usage = _extract_usage_from_responses_data(data)
        return {
            "content": content,
            "usage": usage,
        }


# ── OpenAI-compatible ───────────────────────────────────────────────────────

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
        for _ in range(3):
            resp = await client.post(url, headers=headers, json=body)
            if resp.status_code == 200:
                break
            if resp.status_code == 400 and _strip_unsupported_param(body, resp.text):
                continue
            raise LLMError(f"OpenAI API error {resp.status_code}: {resp.text}")
        else:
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


# ── Anthropic Messages API ──────────────────────────────────────────────────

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


# ── Streaming variants ──────────────────────────────────────────────────────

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

    if provider in ("responses", "openai_responses") or _is_responses_api(provider, base_url, params):
        async for chunk in _openai_responses_stream(
            api_key=api_key,
            model=model,
            base_url=base_url.rstrip("/"),
            messages=messages,
            params=params,
            timeout=timeout,
        ):
            yield chunk
    elif provider in ("openai", "custom"):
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


async def _openai_responses_stream(
    *,
    api_key: str,
    model: str,
    base_url: str,
    messages: list[dict[str, str]],
    params: dict[str, Any],
    timeout: httpx.Timeout,
) -> AsyncGenerator[str | dict, None]:
    clean_base = base_url.rstrip("/")
    if clean_base.endswith("/responses"):
        url = clean_base
    else:
        url = f"{clean_base}/responses"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    call_params = {k: v for k, v in params.items() if k not in ("api_type", "endpoint")}

    body: dict[str, Any] = {
        "model": model,
        "input": messages,
        "stream": True,
        **call_params,
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", url, headers=headers, json=body) as resp:
            if resp.status_code != 200:
                text = await resp.aread()
                raise LLMError(f"OpenAI Responses API error {resp.status_code}: {text.decode()}")
            usage = _empty_usage()
            current_event_type: str | None = None
            async for line in resp.aiter_lines():
                if line.startswith("event: "):
                    current_event_type = line[7:].strip()
                    continue
                if not line.startswith("data: "):
                    if not line.strip():
                        current_event_type = None
                    continue
                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    event_type = data.get("type", current_event_type)

                    # 1. Delta text chunk in response.output_text.delta
                    if event_type == "response.output_text.delta":
                        delta = data.get("delta")
                        if isinstance(delta, str) and delta:
                            yield delta
                        elif isinstance(delta, dict) and delta.get("text"):
                            yield delta["text"]
                    # 2. Text delta in content_part.delta or message.delta (confirmed output text only, never reasoning)
                    elif event_type in (
                        "response.content_part.delta",
                        "response.output_item.delta",
                        "response.text.delta",
                    ):
                        delta = data.get("delta", {})
                        if isinstance(delta, dict):
                            # Ensure this is not a reasoning summary part/delta
                            delta_type = delta.get("type", "")
                            if "reasoning" not in delta_type:
                                text = delta.get("text") or delta.get("content")
                                if text:
                                    yield text
                    # 3. Usage or completion done events
                    if "usage" in data and isinstance(data["usage"], dict):
                        u = data["usage"]
                        prompt_tokens = u.get("input_tokens", u.get("prompt_tokens", usage["prompt_tokens"]))
                        completion_tokens = u.get("output_tokens", u.get("completion_tokens", usage["completion_tokens"]))
                        total_tokens = u.get("total_tokens", prompt_tokens + completion_tokens)
                        usage = {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": total_tokens,
                        }
                    elif data.get("response", {}).get("usage"):
                        u = data["response"]["usage"]
                        prompt_tokens = u.get("input_tokens", u.get("prompt_tokens", usage["prompt_tokens"]))
                        completion_tokens = u.get("output_tokens", u.get("completion_tokens", usage["completion_tokens"]))
                        total_tokens = u.get("total_tokens", prompt_tokens + completion_tokens)
                        usage = {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": total_tokens,
                        }

                    # Fallback for delta in standard chunk schema
                    if not event_type and "choices" in data:
                        delta = data["choices"][0].get("delta", {}) if data.get("choices") else {}
                        content = delta.get("content")
                        if content:
                            yield content
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
            yield {"usage": usage}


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
        for _ in range(3):
            async with client.stream("POST", url, headers=headers, json=body) as resp:
                if resp.status_code != 200:
                    err_text = (await resp.aread()).decode("utf-8", errors="replace")
                    if resp.status_code == 400 and _strip_unsupported_param(body, err_text):
                        continue
                    raise LLMError(f"OpenAI API error {resp.status_code}: {err_text}")
                usage = _empty_usage()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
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
                return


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


# ── Helpers ─────────────────────────────────────────────────────────────────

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
