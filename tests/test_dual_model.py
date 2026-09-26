from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.routers import sessions
from app.services.llm import LLMError


def _entities():
    return SimpleNamespace(id=9, user_id="user-1"), SimpleNamespace(name="角色")


@pytest.mark.asyncio
async def test_plot_planner_disabled_returns_original_messages(monkeypatch):
    messages = [{"role": "user", "content": "继续"}]
    session, char = _entities()
    monkeypatch.setattr(sessions.settings, "dual_model_enabled", False)
    monkeypatch.setattr(sessions.settings, "plot_planner_backend_id", None)

    async def forbidden(*args, **kwargs):
        raise AssertionError("planner backend must not resolve")

    monkeypatch.setattr(sessions, "_resolve_backend", forbidden)

    result = await sessions._messages_with_plot_plan(
        messages, db=object(), session=session, char=char
    )

    assert result is messages


@pytest.mark.asyncio
async def test_plot_planner_adds_hidden_handoff_and_records_usage(monkeypatch):
    messages = [
        {"role": "system", "content": "角色设定"},
        {"role": "user", "content": "继续"},
    ]
    session, char = _entities()
    planner = {
        "provider": "responses",
        "api_key": "dummy",
        "model": "gpt-5.6-sol",
        "base_url": "http://127.0.0.1:28341",
        "params": {},
    }
    calls = []
    usage_calls = []
    monkeypatch.setattr(sessions.settings, "dual_model_enabled", True)
    monkeypatch.setattr(sessions.settings, "plot_planner_backend_id", 7)
    monkeypatch.setattr(sessions.settings, "plot_planner_max_output_tokens", 1800)

    async def resolve(backend_id, db):
        assert backend_id == 7
        return planner

    async def complete(**kwargs):
        calls.append(kwargs)
        return {
            "content": "FACTS: A knows B.\nBEATS: Continue the reunion.",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }

    async def record(**kwargs):
        usage_calls.append(kwargs)

    monkeypatch.setattr(sessions, "_resolve_backend", resolve)
    monkeypatch.setattr(sessions, "chat_completion", complete)
    monkeypatch.setattr(sessions, "_record_turn_usage", record)

    result = await sessions._messages_with_plot_plan(
        messages, db=object(), session=session, char=char
    )

    assert messages == [
        {"role": "system", "content": "角色设定"},
        {"role": "user", "content": "继续"},
    ]
    assert result[-1] == {"role": "user", "content": "继续"}
    assert result[-2]["role"] == "system"
    assert "Hidden plot and continuity plan" in result[-2]["content"]
    assert "Continue the reunion" in result[-2]["content"]
    assert "Do not quote, mention" in result[-2]["content"]
    assert calls[0]["params"]["max_output_tokens"] == 1800
    assert calls[0]["messages"][-1] == {"role": "user", "content": "继续"}
    assert "hidden plot and continuity planner" in calls[0]["messages"][-2]["content"]
    assert usage_calls[0]["backend"]["model"] == "gpt-5.6-sol"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "planner_result",
    [
        {"content": "", "usage": {}},
        {"content": "我不能继续这个请求。", "usage": {}},
    ],
)
async def test_plot_planner_unusable_output_falls_back(
    monkeypatch, planner_result
):
    messages = [{"role": "user", "content": "继续"}]
    session, char = _entities()
    monkeypatch.setattr(sessions.settings, "dual_model_enabled", True)
    monkeypatch.setattr(sessions.settings, "plot_planner_backend_id", 7)

    async def resolve(backend_id, db):
        return {
            "provider": "responses",
            "api_key": "dummy",
            "model": "gpt-5.6-sol",
            "base_url": "http://127.0.0.1:28341",
            "params": {},
        }

    async def complete(**kwargs):
        return planner_result

    async def record(**kwargs):
        return None

    monkeypatch.setattr(sessions, "_resolve_backend", resolve)
    monkeypatch.setattr(sessions, "chat_completion", complete)
    monkeypatch.setattr(sessions, "_record_turn_usage", record)

    result = await sessions._messages_with_plot_plan(
        messages, db=object(), session=session, char=char
    )

    assert result is messages


@pytest.mark.asyncio
async def test_plot_planner_failure_falls_back_without_leaking_error(monkeypatch, caplog):
    messages = [{"role": "user", "content": "继续"}]
    session, char = _entities()
    monkeypatch.setattr(sessions.settings, "dual_model_enabled", True)
    monkeypatch.setattr(sessions.settings, "plot_planner_backend_id", 7)

    async def resolve(backend_id, db):
        return {
            "provider": "responses",
            "api_key": "secret",
            "model": "gpt-5.6-sol",
            "base_url": "http://127.0.0.1:28341",
            "params": {},
        }

    async def complete(**kwargs):
        raise LLMError("provider-secret response-body")

    monkeypatch.setattr(sessions, "_resolve_backend", resolve)
    monkeypatch.setattr(sessions, "chat_completion", complete)

    result = await sessions._messages_with_plot_plan(
        messages, db=object(), session=session, char=char
    )

    assert result is messages
    assert "provider-secret" not in caplog.text
    assert "response-body" not in caplog.text
    assert "LLMError" in caplog.text


@pytest.mark.asyncio
async def test_plot_plan_is_bounded_and_keeps_latest_user_last(monkeypatch):
    messages = [{"role": "user", "content": "继续"}]
    session, char = _entities()
    monkeypatch.setattr(sessions.settings, "dual_model_enabled", True)
    monkeypatch.setattr(sessions.settings, "plot_planner_backend_id", 7)
    monkeypatch.setattr(sessions.settings, "plot_planner_max_output_tokens", 99999)

    async def resolve(backend_id, db):
        return {
            "provider": "responses",
            "api_key": "dummy",
            "model": "gpt-5.6-sol",
            "base_url": "http://127.0.0.1:28341",
            "params": {},
        }

    async def complete(**kwargs):
        assert kwargs["params"]["max_output_tokens"] == 4096
        return {"content": "x" * 20_000, "usage": {}}

    async def record(**kwargs):
        return None

    monkeypatch.setattr(sessions, "_resolve_backend", resolve)
    monkeypatch.setattr(sessions, "chat_completion", complete)
    monkeypatch.setattr(sessions, "_record_turn_usage", record)

    result = await sessions._messages_with_plot_plan(
        messages, db=object(), session=session, char=char
    )

    assert result[-1] == messages[-1]
    assert result[-2]["content"].count("x") == sessions._MAX_PLOT_PLAN_CHARS
