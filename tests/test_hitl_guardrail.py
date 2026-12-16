"""Unit tests for HITL guardrail, LangGraph tool wrapping, and MCP manager."""

from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolCall
from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from assistant.agent.graph import (
    HITL_SYSTEM_ADDON,
    MCPServerConfig,
    MultiServerMCPManager,
    _find_google_credential_paths,
    build_agent_graph,
    build_chat_groq,
    default_mcp_server_configs,
    strip_think_tags,
)
from assistant.agent.hitl import (
    HITLGuardrail,
    is_cancel_phrase,
    is_confirm_phrase,
    wrap_tools_with_hitl,
)
from assistant.config import Settings
from assistant.telemetry import TelemetryTracker


class _SendMessageArgs(BaseModel):
    recipient: str
    message: str


class _CreateEventArgs(BaseModel):
    summary: str
    start_iso: str
    end_iso: str


class _ReadEmailsArgs(BaseModel):
    query: str


class _BoundFakeChatModel(FakeMessagesListChatModel):
    """Fake chat model supporting bind_tools for deterministic LangGraph tests."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> _BoundFakeChatModel:
        return self


@pytest.mark.parametrize(
    "phrase",
    [
        "Yes, confirm",
        "yes confirm",
        "YES, CONFIRM!",
        "  Yes. Confirm. ",
        "yes, confirm?",
        "Yes confirm please",
    ],
)
def test_is_confirm_phrase_matches_valid_variants(phrase: str) -> None:
    assert is_confirm_phrase(phrase) is True


@pytest.mark.parametrize(
    "phrase",
    [
        "",
        "yes",
        "confirm",
        "yeah sure",
        "no, cancel",
        "do not confirm",
        "I did not say yes confirm",
        "maybe later",
    ],
)
def test_is_confirm_phrase_rejects_ambiguous_or_negative(phrase: str) -> None:
    assert is_confirm_phrase(phrase) is False


@pytest.mark.parametrize(
    "phrase",
    [
        "no",
        "No.",
        "cancel",
        "Cancel that!",
        "never mind",
        "Nevermind.",
        "don't",
        "do not confirm",
        "stop",
        "abort",
        "no thanks",
    ],
)
def test_is_cancel_phrase_matches_cancellations(phrase: str) -> None:
    assert is_cancel_phrase(phrase) is True


@pytest.mark.parametrize(
    "phrase",
    [
        "",
        "Yes, confirm",
        "Can you cancel my 3pm meeting?",
        "Tell me about my schedule",
    ],
)
def test_is_cancel_phrase_ignores_non_cancellations(phrase: str) -> None:
    assert is_cancel_phrase(phrase) is False


@pytest.mark.asyncio
async def test_guardrail_intercept_confirm_and_cancel_lifecycle() -> None:
    tracker = TelemetryTracker()
    events: list[dict[str, Any]] = []

    async def capture(ev: dict[str, Any]) -> None:
        events.append(ev)

    tracker.subscribe(capture)
    guardrail = HITLGuardrail(telemetry=tracker)
    calls: list[dict[str, Any]] = []

    async def create_event_exec(args: dict[str, Any]) -> str:
        calls.append(args)
        return f"Created event {args['summary']}"

    intercepted, instruction = await guardrail.intercept(
        "create_event",
        {
            "summary": "Design Sync",
            "start_iso": "2026-12-16T10:00:00+05:30",
            "end_iso": "2026-12-16T10:30:00+05:30",
        },
        executor=create_event_exec,
        server="google_workspace",
    )
    assert intercepted is True
    assert "Yes, confirm" in instruction
    assert calls == []
    assert guardrail.has_pending is True
    assert tracker.get_snapshot()["pending_hitl"]["active"] is True
    assert tracker.get_snapshot()["tool_calls"][0]["status"] == "AWAITING_CONFIRM"

    # Unrelated utterance does not confirm or cancel.
    handled, _ = await guardrail.handle_user_utterance("yes")
    assert handled is False
    assert calls == []
    assert guardrail.has_pending is True

    # Confirm executes exactly once.
    handled, reply = await guardrail.handle_user_utterance("Yes, confirm!")
    assert handled is True
    assert "Created event Design Sync" in reply
    assert len(calls) == 1
    assert guardrail.has_pending is False
    assert tracker.get_snapshot()["pending_hitl"] is None
    assert tracker.get_snapshot()["tool_calls"][0]["status"] == "DONE"

    # Now test cancellation path.
    await guardrail.intercept(
        "send_message",
        {"recipient": "Mom", "message": "On my way"},
        executor=create_event_exec,
        server="whatsapp",
    )
    assert guardrail.has_pending is True

    handled_cancel, cancel_reply = await guardrail.handle_user_utterance("Cancel that.")
    assert handled_cancel is True
    assert "cancel" in cancel_reply.lower()
    assert len(calls) == 1  # Never executed the cancelled message
    assert guardrail.has_pending is False
    assert tracker.get_snapshot()["pending_hitl"] is None
    assert tracker.get_snapshot()["tool_calls"][1]["status"] == "ERROR"


@pytest.mark.asyncio
async def test_guardrail_ttl_expiration_and_executor_error() -> None:
    guardrail = HITLGuardrail(ttl_seconds=0.05)

    async def noop(_args: dict[str, Any]) -> str:
        return "ok"

    await guardrail.intercept("send_message", {"recipient": "A", "message": "Hi"}, executor=noop)
    assert guardrail.has_pending is True
    await asyncio.sleep(0.08)
    assert guardrail.has_pending is False
    res = await guardrail.confirm_action()
    assert res.status == "NONE"

    # Executor failure path
    tracker = TelemetryTracker()
    guardrail2 = HITLGuardrail(telemetry=tracker)

    async def failing_exec(_args: dict[str, Any]) -> str:
        raise RuntimeError("bridge offline")

    await guardrail2.intercept(
        "send_message",
        {"recipient": "Bob", "message": "Hello"},
        executor=failing_exec,
    )
    decision = await guardrail2.confirm_action()
    assert decision.status == "FAILED"
    assert "bridge offline" in (decision.error or "")
    assert tracker.get_snapshot()["pending_hitl"] is None
    assert tracker.get_snapshot()["tool_calls"][0]["status"] == "ERROR"


@pytest.mark.asyncio
async def test_langgraph_agent_wraps_write_tools_with_hitl_and_runs_read_tools() -> None:
    tracker = TelemetryTracker()
    guardrail = HITLGuardrail(telemetry=tracker)
    read_calls: list[str] = []
    write_calls: list[dict[str, Any]] = []

    async def search_emails(query: str) -> str:
        read_calls.append(query)
        return f"Found 1 email matching '{query}'."

    async def send_message(recipient: str, message: str) -> str:
        write_calls.append({"recipient": recipient, "message": message})
        return f"Sent '{message}' to {recipient}."

    read_tool = StructuredTool.from_function(
        coroutine=search_emails,
        name="search_emails",
        description="Search emails",
        args_schema=_ReadEmailsArgs,
    )
    write_tool = StructuredTool.from_function(
        coroutine=send_message,
        name="send_message",
        description="Send WhatsApp message",
        args_schema=_SendMessageArgs,
    )

    fake_model = _BoundFakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    ToolCall(name="search_emails", args={"query": "invoice"}, id="tc-1"),
                    ToolCall(
                        name="send_message",
                        args={"recipient": "Sam", "message": "Paid the invoice"},
                        id="tc-2",
                    ),
                ],
            ),
            AIMessage(
                content=(
                    "<think>I must ask for confirmation.</think>"
                    "I found one invoice email. Would you like me to send that WhatsApp "
                    "message to Sam? Please say Yes, confirm."
                )
            ),
        ]
    )

    wrapped = wrap_tools_with_hitl(
        [read_tool, write_tool],
        guardrail,
        telemetry=tracker,
        server_lookup={"search_emails": "google_workspace", "send_message": "whatsapp"},
    )
    graph = build_agent_graph(
        model=fake_model,
        tools=wrapped,
        guardrail=guardrail,
        telemetry=tracker,
    )

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Check invoice email and text Sam")]}
    )
    final_msg = result["messages"][-1]
    assert isinstance(final_msg, AIMessage)
    assert "<think>" not in final_msg.content
    assert "Yes, confirm" in final_msg.content

    # Read tool ran immediately; write tool was blocked pending confirmation!
    assert read_calls == ["invoice"]
    assert write_calls == []
    assert guardrail.has_pending is True

    # Confirming executes the intercepted write tool cleanly.
    handled, spoken = await guardrail.handle_user_utterance("Yes, confirm")
    assert handled is True
    assert write_calls == [{"recipient": "Sam", "message": "Paid the invoice"}]
    assert "Sent 'Paid the invoice' to Sam." in spoken


def test_strip_think_tags_and_build_chat_groq() -> None:
    assert strip_think_tags("<think>secret</think> Hello  world") == "Hello world"
    assert strip_think_tags("Answer<think>unclosed") == "Answer"

    settings = Settings(
        _env_file=None,
        groq_api_key="gsk-test-key",
        groq_model="openai/gpt-oss-120b",
    )
    llm = build_chat_groq(settings)
    assert llm.model_name == "openai/gpt-oss-120b"
    assert llm.reasoning_format == "hidden"
    assert llm.reasoning_effort == "low"


@pytest.mark.asyncio
async def test_mcp_manager_skips_unready_servers_and_connects_os_browser() -> None:
    configs = default_mcp_server_configs()
    # Ensure google_workspace & whatsapp are reported unready in isolated test env.
    with (
        patch("assistant.agent.graph._google_credentials_ready", return_value=(False, "no creds")),
        patch("assistant.agent.graph._whatsapp_bridge_ready", return_value=(False, "no bridge")),
    ):
        async with MultiServerMCPManager(configs) as manager:
            assert "os_browser" in manager.sessions
            assert "google_workspace" in manager.skipped_servers
            assert "whatsapp" in manager.skipped_servers
            tool_names = {t.name for t in manager.tools}
            assert {"open_url", "search_web", "launch_app"}.issubset(tool_names)

    # Also verify a broken server command fails gracefully without raising.
    bad_cfg = MCPServerConfig(
        name="broken",
        command="nonexistent_mcp_binary_xyz",
        args=[],
    )
    async with MultiServerMCPManager([bad_cfg]) as bad_manager:
        assert bad_manager.tools == []
        assert "broken" in bad_manager.failed_servers

    # Verify enable_os_tools=False skips os_browser safely.
    with (
        patch("assistant.agent.graph._google_credentials_ready", return_value=(False, "no creds")),
        patch("assistant.agent.graph._whatsapp_bridge_ready", return_value=(False, "no bridge")),
    ):
        async with MultiServerMCPManager(enable_os_tools=False) as no_os_mgr:
            assert "os_browser" not in no_os_mgr.sessions
            assert "os_browser" in no_os_mgr.skipped_servers
            assert "Disabled" in no_os_mgr.skipped_servers["os_browser"]
            assert no_os_mgr.tools == []


@pytest.mark.asyncio
async def test_build_agent_graph_merges_hitl_and_safety_rules_with_existing_system_message() -> None:
    seen_system_prompts: list[str] = []

    class _CapturingFakeModel(FakeMessagesListChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> _CapturingFakeModel:
            return self

        async def ainvoke(self, input_msgs: Any, **kwargs: Any) -> AIMessage:
            for msg in input_msgs:
                if getattr(msg, "type", "") == "system":
                    seen_system_prompts.append(str(msg.content))
            return AIMessage(content="Google Workspace is not connected right now.")

    graph = build_agent_graph(
        model=_CapturingFakeModel(responses=[]),
        tools=[],
    )
    await graph.ainvoke(
        {
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Check my calendar"},
            ]
        }
    )
    assert len(seen_system_prompts) == 1
    assert "Be concise." in seen_system_prompts[0]
    assert HITL_SYSTEM_ADDON in seen_system_prompts[0]
    assert "Available tools: none." in seen_system_prompts[0]


def test_find_google_credential_paths_supports_credintials_typo_fallback(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GOOGLE_CREDENTIALS_PATH", raising=False)
    monkeypatch.delenv("GOOGLE_TOKEN_PATH", raising=False)
    monkeypatch.chdir(tmp_path)

    typo_dir = tmp_path / "config" / "credintials"
    typo_dir.mkdir(parents=True)
    typo_cred = typo_dir / "credentials.json"
    typo_cred.write_text("{}", encoding="utf-8")

    cred, token = _find_google_credential_paths(tmp_path)
    assert cred == typo_cred
    assert token is None


@pytest.mark.asyncio
async def test_build_agent_graph_injects_user_memory_preferences_and_history(tmp_path: Any) -> None:
    from assistant.memory.user_memory import UserMemoryManager
    from assistant.storage.auth import AuthService
    from assistant.storage.database import AssistantDatabase

    db = AssistantDatabase(tmp_path / "memory_test.db")
    db.initialize()
    try:
        auth = AuthService(db)
        user = auth.register_user("alice@gmail.com", "StrongPass123!", "Alice")
        mem = UserMemoryManager(db)
        mem.set_preference(user.id, "favorite_drink", "oat latte")
        mem.remember_fact(user.id, "Alice lives in Bengaluru", category="profile")
        mem.record_turn(user.id, "I am preparing for a system design interview.", "Good luck!")

        seen_system_prompts: list[str] = []
        bound_tool_names: list[str] = []

        class _MemoryCapturingModel(FakeMessagesListChatModel):
            def bind_tools(self, tools: Any, **kwargs: Any) -> _MemoryCapturingModel:
                bound_tool_names.extend(t.name for t in tools)
                return self

            async def ainvoke(self, input_msgs: Any, **kwargs: Any) -> AIMessage:
                for msg in input_msgs:
                    if getattr(msg, "type", "") == "system":
                        seen_system_prompts.append(str(msg.content))
                return AIMessage(content="You live in Bengaluru and like oat latte.")

        graph = build_agent_graph(
            model=_MemoryCapturingModel(responses=[]),
            tools=[],
            memory_manager=mem,
            user_id_getter=lambda: user.id,
        )
        res = await graph.ainvoke(
            {"messages": [HumanMessage(content="What do you remember about my preferences and past chats?")]}
        )
        assert isinstance(res["messages"][-1], AIMessage)
        assert {"remember_user_preference", "recall_user_data", "get_recent_history"}.issubset(
            set(bound_tool_names)
        )
        assert len(seen_system_prompts) == 1
        sys_prompt = seen_system_prompts[0]
        assert "oat latte" in sys_prompt
        assert "Bengaluru" in sys_prompt
        assert "system design interview" in sys_prompt
    finally:
        db.close()


