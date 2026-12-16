"""Unit tests for the WhatsApp FastMCP server (mocked HTTP bridge and optional SQLite)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest

from assistant.mcp_servers import whatsapp

_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _patch_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
    *,
    bridge_url: str = "http://127.0.0.1:8787",
) -> list[httpx.Request]:
    """Patch httpx.AsyncClient in whatsapp module to use an in-memory MockTransport."""
    recorded: list[httpx.Request] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        recorded.append(request)
        return handler(request)

    transport = httpx.MockTransport(_mock_handler)

    def _client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setenv("WHATSAPP_BRIDGE_URL", bridge_url)
    monkeypatch.delenv("WHATSAPP_SQLITE_DB", raising=False)
    monkeypatch.delenv("WHATSAPP_DB_PATH", raising=False)
    monkeypatch.setattr(whatsapp.httpx, "AsyncClient", _client_factory)
    return recorded


@pytest.mark.asyncio
async def test_mcp_registers_expected_tools() -> None:
    tools = await whatsapp.mcp.list_tools()
    tool_names = {tool.name for tool in tools}
    assert tool_names == {
        "list_chats",
        "list_messages",
        "search_contacts",
        "send_message",
    }


@pytest.mark.asyncio
async def test_list_chats_calls_bridge_and_respects_custom_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/chats"
        assert request.url.params["limit"] == "15"
        return httpx.Response(
            200,
            json={
                "chats": [
                    {
                        "jid": "15551234567@s.whatsapp.net",
                        "name": "Alice",
                        "last_message_time": "2026-12-15T10:00:00.000Z",
                        "last_message_preview": "Hey!",
                    }
                ]
            },
        )

    recorded = _patch_mock_transport(
        monkeypatch,
        handler,
        bridge_url="http://127.0.0.1:9999/",
    )

    result = json.loads(await whatsapp.list_chats(limit=15))
    assert len(recorded) == 1
    assert str(recorded[0].url).startswith("http://127.0.0.1:9999/chats")
    assert result["chats"][0]["name"] == "Alice"


@pytest.mark.asyncio
async def test_list_messages_with_and_without_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/messages"
        return httpx.Response(
            200,
            json={
                "messages": [
                    {
                        "id": "m1",
                        "chat_jid": "15551234567@s.whatsapp.net",
                        "sender_name": "Alice",
                        "text": "Lunch at 1pm?",
                    }
                ]
            },
        )

    recorded = _patch_mock_transport(monkeypatch, handler)

    res_default = json.loads(await whatsapp.list_messages())
    assert res_default["messages"][0]["id"] == "m1"
    assert dict(recorded[0].url.params) == {"limit": "5"}

    res_filtered = json.loads(
        await whatsapp.list_messages(
            chat_jid="15551234567@s.whatsapp.net",
            limit=12,
            query="Lunch",
        )
    )
    assert res_filtered["messages"][0]["text"] == "Lunch at 1pm?"
    assert dict(recorded[1].url.params) == {
        "limit": "12",
        "chat_jid": "15551234567@s.whatsapp.net",
        "query": "Lunch",
    }


@pytest.mark.asyncio
async def test_search_contacts_queries_bridge_and_validates_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/contacts"
        assert request.url.params["query"] == "Bob"
        return httpx.Response(
            200,
            json={
                "contacts": [
                    {
                        "jid": "15559876543@s.whatsapp.net",
                        "name": "Bob",
                        "phone": "15559876543",
                    }
                ]
            },
        )

    _patch_mock_transport(monkeypatch, handler)

    err = await whatsapp.search_contacts("   ")
    assert err.startswith("Error:")

    res = json.loads(await whatsapp.search_contacts("Bob"))
    assert res["contacts"][0]["phone"] == "15559876543"


@pytest.mark.asyncio
async def test_send_message_posts_to_bridge_and_validates_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/send"
        payload = json.loads(request.content.decode("utf-8"))
        assert payload == {
            "recipient": "15551234567@s.whatsapp.net",
            "message": "On my way!",
        }
        return httpx.Response(
            200,
            json={
                "success": True,
                "message_id": "BAE51234",
                "recipient_jid": "15551234567@s.whatsapp.net",
                "status": "sent",
            },
        )

    _patch_mock_transport(monkeypatch, handler)

    assert (await whatsapp.send_message("", "hi")).startswith("Error:")
    assert (await whatsapp.send_message("Alice", "   ")).startswith("Error:")

    res = json.loads(
        await whatsapp.send_message(" 15551234567@s.whatsapp.net ", "On my way!")
    )
    assert res["success"] is True
    assert res["message_id"] == "BAE51234"


@pytest.mark.asyncio
async def test_bridge_connection_error_and_http_503_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def connect_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    _patch_mock_transport(monkeypatch, connect_fail)
    err_connect = await whatsapp.list_chats()
    assert "not reachable" in err_connect
    assert "127.0.0.1:8787" in err_connect

    def not_ready(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"error": "WhatsApp client is not connected yet."},
        )

    _patch_mock_transport(monkeypatch, not_ready)
    err_503 = await whatsapp.send_message("Alice", "Hello")
    assert "HTTP 503" in err_503
    assert "not connected yet" in err_503


@pytest.mark.asyncio
async def test_limit_validation_rejects_non_positive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_mock_transport(monkeypatch, lambda req: httpx.Response(200, json={}))
    assert (await whatsapp.list_chats(limit=0)).startswith("Error:")
    assert (await whatsapp.list_messages(limit=-3)).startswith("Error:")


@pytest.mark.asyncio
async def test_optional_lharries_sqlite_db_read_support(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "messages.db"
    conn = sqlite3.connect(db_file)
    conn.execute(
        "CREATE TABLE chats (jid TEXT PRIMARY KEY, name TEXT, last_message_time TEXT)"
    )
    conn.execute(
        """
        CREATE TABLE messages (
            id TEXT,
            chat_jid TEXT,
            sender TEXT,
            content TEXT,
            timestamp TEXT,
            is_from_me INTEGER,
            media_type TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO chats (jid, name, last_message_time) VALUES (?, ?, ?)",
        ("15550001111@s.whatsapp.net", "Carol", "2026-12-15T09:30:00Z"),
    )
    conn.execute(
        """
        INSERT INTO messages (id, chat_jid, sender, content, timestamp, is_from_me, media_type)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "msg-42",
            "15550001111@s.whatsapp.net",
            "15550001111@s.whatsapp.net",
            "Project review at 3pm",
            "2026-12-15T09:30:00Z",
            0,
            "",
        ),
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("WHATSAPP_SQLITE_DB", str(db_file))

    chats = json.loads(await whatsapp.list_chats(limit=10))
    assert chats["chats"][0]["name"] == "Carol"

    msgs = json.loads(
        await whatsapp.list_messages(
            chat_jid="15550001111@s.whatsapp.net",
            query="review",
        )
    )
    assert msgs["messages"][0]["text"] == "Project review at 3pm"

    contacts = json.loads(await whatsapp.search_contacts("Carol"))
    assert contacts["contacts"][0]["jid"] == "15550001111@s.whatsapp.net"

    monkeypatch.setenv("WHATSAPP_SQLITE_DB", str(tmp_path / "missing.db"))
    missing_err = await whatsapp.list_chats()
    assert missing_err.startswith("Error:")
