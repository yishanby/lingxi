from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any

import pytest

from app.services import feishu_ws_worker


class _FakeStreamResponse:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def iter_lines(self):
        for line in self._lines:
            yield line

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeHttpClient:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    @contextmanager
    def stream(self, method: str, url: str, **kwargs):
        yield _FakeStreamResponse(self._lines)


def test_stream_llm_to_card_handles_error_with_no_text(monkeypatch):
    """When SSE receives an error before any text, finalize card with error message and return empty string."""
    error_msg = "生成失败，请重试。"
    sse_lines = [
        f"data: {json.dumps({'error': error_msg}, ensure_ascii=False)}",
    ]

    monkeypatch.setattr(feishu_ws_worker.httpx, "Client", lambda **kw: _FakeHttpClient(sse_lines))

    final_updates = []

    def fake_async_card_updater(card_id: str):
        class _DummyThread:
            def join(self, timeout=None):
                pass

        def enqueue_update(text: str):
            pass

        def enqueue_final(text: str):
            final_updates.append(text)

        return enqueue_update, enqueue_final, _DummyThread()

    monkeypatch.setattr(feishu_ws_worker, "_async_card_updater", fake_async_card_updater)

    result = feishu_ws_worker._stream_llm_to_card(1, "hello", "card_123", chat_id="oc_123")

    assert result == ""
    assert final_updates == [f"⚠️ {error_msg}"]


def test_stream_llm_to_card_preserves_partial_text_on_error(monkeypatch):
    """When SSE receives deltas followed by an error, finalize card with partial text and return empty string."""
    error_msg = "生成中断"
    sse_lines = [
        f"data: {json.dumps({'delta': 'Hello '}, ensure_ascii=False)}",
        f"data: {json.dumps({'delta': 'world'}, ensure_ascii=False)}",
        f"data: {json.dumps({'error': error_msg}, ensure_ascii=False)}",
    ]

    monkeypatch.setattr(feishu_ws_worker.httpx, "Client", lambda **kw: _FakeHttpClient(sse_lines))

    final_updates = []

    def fake_async_card_updater(card_id: str):
        class _DummyThread:
            def join(self, timeout=None):
                pass

        def enqueue_update(text: str):
            pass

        def enqueue_final(text: str):
            final_updates.append(text)

        return enqueue_update, enqueue_final, _DummyThread()

    monkeypatch.setattr(feishu_ws_worker, "_async_card_updater", fake_async_card_updater)
    monkeypatch.setattr("app.services.avatar.is_enabled", lambda chat_id: False)

    result = feishu_ws_worker._stream_llm_to_card(1, "hello", "card_123", chat_id="oc_123")

    assert result == ""
    assert final_updates == ["Hello world"]


def test_stream_llm_to_card_success(monkeypatch):
    """Normal stream with deltas and [DONE] completes successfully."""
    sse_lines = [
        f"data: {json.dumps({'delta': '正常'}, ensure_ascii=False)}",
        f"data: {json.dumps({'delta': '回复'}, ensure_ascii=False)}",
        "data: [DONE]",
    ]

    monkeypatch.setattr(feishu_ws_worker.httpx, "Client", lambda **kw: _FakeHttpClient(sse_lines))

    final_updates = []

    def fake_async_card_updater(card_id: str):
        class _DummyThread:
            def join(self, timeout=None):
                pass

        def enqueue_update(text: str):
            pass

        def enqueue_final(text: str):
            final_updates.append(text)

        return enqueue_update, enqueue_final, _DummyThread()

    monkeypatch.setattr(feishu_ws_worker, "_async_card_updater", fake_async_card_updater)
    monkeypatch.setattr("app.services.avatar.is_enabled", lambda chat_id: False)

    result = feishu_ws_worker._stream_llm_to_card(1, "hello", "card_123", chat_id="oc_123")

    assert result == "正常回复"
    assert final_updates == ["正常回复"]


def test_handle_message_fallback_mode_error(monkeypatch):
    """In non-streaming fallback mode, when stream returns an error and full_reply is empty, send error text."""
    chat_id = "oc_test_fallback"
    error_msg = "生成失败，请重试。"
    sse_lines = [
        f"data: {json.dumps({'error': error_msg}, ensure_ascii=False)}",
    ]

    def fake_api_get(path: str):
        if path == "/api/sessions?lite=true":
            return [{"id": 1, "feishu_chat_id": chat_id, "status": "active", "character_id": 10}]
        if path == "/api/characters":
            return [{"id": 10, "name": "测试角色"}]
        return []

    monkeypatch.setattr(feishu_ws_worker, "api_get", fake_api_get)
    monkeypatch.setattr(feishu_ws_worker, "create_streaming_card", lambda c_id, name: None)
    monkeypatch.setattr(feishu_ws_worker.httpx, "Client", lambda **kw: _FakeHttpClient(sse_lines))

    sent_texts = []
    sent_cards = []
    monkeypatch.setattr(feishu_ws_worker, "send_text", lambda c_id, text: sent_texts.append((c_id, text)))
    monkeypatch.setattr(feishu_ws_worker, "send_card", lambda c_id, card: sent_cards.append((c_id, card)))

    hint_checked = []
    monkeypatch.setattr(feishu_ws_worker, "_check_memory_size_hint", lambda c_id, s_id: hint_checked.append((c_id, s_id)))

    feishu_ws_worker._handle_message(chat_id, "ou_123", "测试消息")

    assert sent_texts == [(chat_id, f"⚠️ {error_msg}")]
    assert sent_cards == []
    assert hint_checked == []


def test_stream_llm_to_card_read_timeout_with_partial_text(monkeypatch):
    """When stream read times out after partial text, preserve/finalize text without error prefix, but return empty string."""
    class _TimeoutStreamResponse:
        def iter_lines(self):
            yield f"data: {json.dumps({'delta': 'Partial '}, ensure_ascii=False)}"
            yield f"data: {json.dumps({'delta': 'output'}, ensure_ascii=False)}"
            raise feishu_ws_worker.httpx.ReadTimeout("Stream read timed out")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _TimeoutHttpClient:
        def __init__(self, **kwargs):
            self.timeout = kwargs.get("timeout")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        @contextmanager
        def stream(self, method: str, url: str, **kwargs):
            yield _TimeoutStreamResponse()

    captured_client_kwargs = []

    def fake_client(**kwargs):
        captured_client_kwargs.append(kwargs)
        return _TimeoutHttpClient(**kwargs)

    monkeypatch.setattr(feishu_ws_worker.httpx, "Client", fake_client)

    final_updates = []

    def fake_async_card_updater(card_id: str):
        class _DummyThread:
            def join(self, timeout=None):
                pass

        def enqueue_update(text: str):
            pass

        def enqueue_final(text: str):
            final_updates.append(text)

        return enqueue_update, enqueue_final, _DummyThread()

    monkeypatch.setattr(feishu_ws_worker, "_async_card_updater", fake_async_card_updater)
    monkeypatch.setattr("app.services.avatar.is_enabled", lambda chat_id: False)

    result = feishu_ws_worker._stream_llm_to_card(1, "hello", "card_123", chat_id="oc_123")

    # result is empty string so success-only follow-ups don't run
    assert result == ""
    # card receives the partial text without error prefix
    assert final_updates == ["Partial output"]

    # Verify timeout configuration passed to httpx.Client: connect 10s, read/total 300s
    client_timeout = captured_client_kwargs[0]["timeout"]
    assert client_timeout.connect == 10.0
    assert client_timeout.read == 300.0 or client_timeout.pool == 300.0


def test_handle_message_read_timeout_with_partial_text_skips_success_followup(monkeypatch):
    """When stream times out after non-empty text, message handler does not run memory size hint."""
    chat_id = "oc_test_timeout"

    def fake_api_get(path: str):
        if path == "/api/sessions?lite=true":
            return [{"id": 1, "feishu_chat_id": chat_id, "status": "active", "character_id": 10}]
        if path == "/api/characters":
            return [{"id": 10, "name": "测试角色"}]
        return []

    monkeypatch.setattr(feishu_ws_worker, "api_get", fake_api_get)
    monkeypatch.setattr(feishu_ws_worker, "create_streaming_card", lambda c_id, name: ("card_123", "msg_123"))

    # Mock _stream_llm_to_card returning empty string as it does on timeout/error
    monkeypatch.setattr(feishu_ws_worker, "_stream_llm_to_card", lambda session_id, text, card_id, chat_id: "")

    hint_checked = []
    monkeypatch.setattr(feishu_ws_worker, "_check_memory_size_hint", lambda c_id, s_id: hint_checked.append((c_id, s_id)))

    feishu_ws_worker._handle_message(chat_id, "ou_123", "测试消息")

    assert hint_checked == []


def test_api_get_timeout_is_120s(monkeypatch):
    """api_get uses timeout=120."""
    captured_timeout = []

    class _FakeGetClient:
        def __init__(self, **kwargs):
            captured_timeout.append(kwargs.get("timeout"))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            class _Resp:
                def raise_for_status(self):
                    pass
                def json(self):
                    return {"ok": True}
            return _Resp()

    monkeypatch.setattr(feishu_ws_worker.httpx, "Client", _FakeGetClient)

    res = feishu_ws_worker.api_get("/test")
    assert res == {"ok": True}
    assert captured_timeout == [120]
