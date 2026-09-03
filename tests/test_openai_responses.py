"""Focused unit tests for OpenAI Responses API support in app.services.llm."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.services import llm
from app.services.llm import LLMError


@pytest.fixture
def base_messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Reply exactly OK"},
    ]


@pytest.mark.asyncio
async def test_openai_responses_non_streaming_output_text(monkeypatch, base_messages):
    """Test non-streaming response with output_text and input_tokens/output_tokens usage."""
    captured_request = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_request["url"] = str(request.url)
        captured_request["headers"] = dict(request.headers)
        captured_request["body"] = json.loads(request.content.decode("utf-8"))
        payload = {
            "id": "resp_123",
            "model": "grok-4.6",
            "output_text": "OK",
            "usage": {
                "input_tokens": 15,
                "output_tokens": 2,
                "total_tokens": 17,
            },
        }
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)

    # Monkeypatch AsyncClient in llm module to use mock transport
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=transport, **kwargs),
    )

    result = await llm.chat_completion(
        provider="responses",
        api_key="test-secret-key",
        model="grok-4.6",
        base_url="http://127.0.0.1:28341",
        messages=base_messages,
        params={"temperature": 0.7},
    )

    assert result["content"] == "OK"
    assert result["usage"] == {
        "prompt_tokens": 15,
        "completion_tokens": 2,
        "total_tokens": 17,
    }
    assert captured_request["url"] == "http://127.0.0.1:28341/responses"
    assert captured_request["headers"]["authorization"] == "Bearer test-secret-key"
    assert captured_request["body"]["model"] == "grok-4.6"
    assert captured_request["body"]["input"] == base_messages
    assert captured_request["body"]["temperature"] == 0.7


@pytest.mark.asyncio
async def test_openai_responses_nested_output_structure_and_url_normalization(monkeypatch, base_messages):
    """Test Responses API when base_url already ends with /responses, and output is structured items."""
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://127.0.0.1:28341/responses"
        payload = {
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "text", "text": "Hello, "},
                        {"type": "text", "text": "World!"},
                    ],
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
            },
        }
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=transport, **kwargs),
    )

    result = await llm.chat_completion(
        provider="custom",
        api_key="",
        model="grok-4.6",
        base_url="http://127.0.0.1:28341/responses",
        messages=base_messages,
    )

    assert result["content"] == "Hello, World!"
    assert result["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }


@pytest.mark.asyncio
async def test_openai_responses_param_api_type_routing(monkeypatch, base_messages):
    """Test that setting api_type='responses' routes to /responses even under provider='openai'."""
    captured_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        payload = {"output_text": "Routed via params", "usage": {}}
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=transport, **kwargs),
    )

    result = await llm.chat_completion(
        provider="openai",
        api_key="key",
        model="grok-4.6",
        base_url="http://127.0.0.1:28341",
        messages=base_messages,
        params={"api_type": "responses"},
    )

    assert captured_urls == ["http://127.0.0.1:28341/responses"]
    assert result["content"] == "Routed via params"


@pytest.mark.asyncio
async def test_openai_responses_error_handling(monkeypatch, base_messages):
    """Test non-200 error code raises LLMError with status and response body."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="Invalid model grok-4.6")

    transport = httpx.MockTransport(handler)
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=transport, **kwargs),
    )

    with pytest.raises(LLMError) as exc_info:
        await llm.chat_completion(
            provider="responses",
            api_key="key",
            model="grok-4.6",
            base_url="http://127.0.0.1:28341",
            messages=base_messages,
        )

    assert "OpenAI Responses API error 400" in str(exc_info.value)
    assert "Invalid model grok-4.6" in str(exc_info.value)


@pytest.mark.asyncio
async def test_openai_responses_sse_streaming_events(monkeypatch, base_messages):
    """Test SSE streaming with response.output_text.delta events and final usage."""
    sse_body = (
        "event: response.output_text.delta\n"
        'data: {"type": "response.output_text.delta", "delta": "Hello"}\n\n'
        "event: response.output_text.delta\n"
        'data: {"type": "response.output_text.delta", "delta": " there!"}\n\n'
        "event: response.completed\n"
        'data: {"type": "response.completed", "response": {"usage": {"input_tokens": 8, "output_tokens": 4}}}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://127.0.0.1:28341/responses"
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    transport = httpx.MockTransport(handler)
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=transport, **kwargs),
    )

    chunks: list[str | dict] = []
    async for item in llm.chat_completion_stream(
        provider="responses",
        api_key="test-key",
        model="grok-4.6",
        base_url="http://127.0.0.1:28341",
        messages=base_messages,
    ):
        chunks.append(item)

    assert chunks == [
        "Hello",
        " there!",
        {
            "usage": {
                "prompt_tokens": 8,
                "completion_tokens": 4,
                "total_tokens": 12,
            }
        },
    ]


@pytest.mark.asyncio
async def test_openai_responses_streaming_error(monkeypatch, base_messages):
    """Test error status on streaming endpoint raises LLMError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal server error")

    transport = httpx.MockTransport(handler)
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=transport, **kwargs),
    )

    with pytest.raises(LLMError) as exc_info:
        async for _ in llm.chat_completion_stream(
            provider="responses",
            api_key="key",
            model="grok-4.6",
            base_url="http://127.0.0.1:28341",
            messages=base_messages,
        ):
            pass

    assert "OpenAI Responses API error 500" in str(exc_info.value)
    assert "Internal server error" in str(exc_info.value)


@pytest.mark.asyncio
async def test_existing_chat_completions_preserved(monkeypatch, base_messages):
    """Verify standard OpenAI chat.completions behavior is completely preserved."""
    captured_request = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_request["url"] = str(request.url)
        captured_request["body"] = json.loads(request.content.decode("utf-8"))
        payload = {
            "choices": [{"message": {"content": "Standard completion"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
        }
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=transport, **kwargs),
    )

    result = await llm.chat_completion(
        provider="openai",
        api_key="key",
        model="gpt-4o",
        base_url="https://api.openai.com/v1",
        messages=base_messages,
    )

    assert result["content"] == "Standard completion"
    assert captured_request["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured_request["body"]["messages"] == base_messages


@pytest.mark.asyncio
async def test_openai_responses_sse_streaming_filters_reasoning_summary(monkeypatch, base_messages):
    """Test SSE streaming skips response.reasoning_summary_text.delta and yields only output_text.delta."""
    sse_body = (
        "event: response.reasoning_summary_text.delta\n"
        'data: {"type": "response.reasoning_summary_text.delta", "delta": "Thinking step 1..."}\n\n'
        "event: response.reasoning_summary_text.delta\n"
        'data: {"type": "response.reasoning_summary_text.delta", "delta": {"text": "Thinking step 2..."}}\n\n'
        "event: response.output_text.delta\n"
        'data: {"type": "response.output_text.delta", "delta": "Actual assistant"}\n\n'
        "event: response.output_text.delta\n"
        'data: {"type": "response.output_text.delta", "delta": " reply."}\n\n'
        "event: response.completed\n"
        'data: {"type": "response.completed", "response": {"usage": {"input_tokens": 10, "output_tokens": 6}}}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://127.0.0.1:28341/responses"
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    transport = httpx.MockTransport(handler)
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=transport, **kwargs),
    )

    chunks: list[str | dict] = []
    async for item in llm.chat_completion_stream(
        provider="responses",
        api_key="test-key",
        model="grok-4.6",
        base_url="http://127.0.0.1:28341",
        messages=base_messages,
    ):
        chunks.append(item)

    assert chunks == [
        "Actual assistant",
        " reply.",
        {
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 6,
                "total_tokens": 16,
            }
        },
    ]
