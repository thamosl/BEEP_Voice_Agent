"""WhatsApp FastMCP stdio server talking to the local Node.js Baileys bridge (or optional SQLite DB)."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

DEFAULT_BRIDGE_URL = "http://127.0.0.1:8787"
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_LIMIT = 100

mcp = FastMCP("whatsapp")


def get_bridge_url() -> str:
    """Return the configured WhatsApp bridge base URL without a trailing slash."""
    raw = os.environ.get("WHATSAPP_BRIDGE_URL", DEFAULT_BRIDGE_URL).strip()
    return (raw or DEFAULT_BRIDGE_URL).rstrip("/")


def get_sqlite_db_path() -> Path | None:
    """Return optional SQLite DB path when configured via environment variables."""
    raw = (
        os.environ.get("WHATSAPP_SQLITE_DB")
        or os.environ.get("WHATSAPP_DB_PATH")
        or ""
    ).strip()
    return Path(raw) if raw else None


def _clamp_limit(limit: int, *, name: str = "limit") -> int:
    if limit < 1:
        raise ValueError(f"{name} must be at least 1.")
    return min(limit, MAX_LIMIT)


def _format_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False)


class BridgeRequestError(RuntimeError):
    """Raised when communicating with the local WhatsApp HTTP bridge fails."""


async def _request_bridge(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send an HTTP request to the local WhatsApp bridge and return parsed JSON."""
    bridge_url = get_bridge_url()
    try:
        async with httpx.AsyncClient(
            base_url=bridge_url,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        ) as client:
            response = await client.request(
                method,
                path,
                params=params,
                json=json_body,
            )
            response.raise_for_status()
    except httpx.ConnectError as exc:
        raise BridgeRequestError(
            f"WhatsApp bridge is not reachable at {bridge_url}. "
            "Start it with `cd src/assistant/bridges/whatsapp_node && node index.js` "
            "and scan the QR code."
        ) from exc
    except httpx.TimeoutException as exc:
        raise BridgeRequestError(
            f"Timed out waiting for WhatsApp bridge at {bridge_url} ({path})."
        ) from exc
    except httpx.HTTPStatusError as exc:
        detail = ""
        try:
            err_payload = exc.response.json()
            if isinstance(err_payload, dict) and err_payload.get("error"):
                detail = str(err_payload["error"])
        except ValueError:
            detail = exc.response.text.strip()
        suffix = f": {detail}" if detail else ""
        raise BridgeRequestError(
            f"WhatsApp bridge returned HTTP {exc.response.status_code}{suffix}"
        ) from exc
    except httpx.HTTPError as exc:
        raise BridgeRequestError(f"WhatsApp bridge request failed: {exc}") from exc

    try:
        data = response.json()
    except ValueError as exc:
        raise BridgeRequestError(
            f"WhatsApp bridge returned invalid JSON for {method} {path}."
        ) from exc

    if not isinstance(data, dict):
        raise BridgeRequestError(
            f"Unexpected response payload from WhatsApp bridge for {method} {path}."
        )
    return data


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(
            f"Configured WhatsApp SQLite database not found at '{db_path}'."
        )
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row["name"]) for row in rows}


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def _sqlite_list_chats(db_path: Path, limit: int) -> dict[str, Any]:
    with _open_readonly_sqlite(db_path) as conn:
        if not _table_exists(conn, "chats"):
            return {"chats": []}
        cols = _table_columns(conn, "chats")
        preview_expr = "last_message_preview" if "last_message_preview" in cols else "''"
        unread_expr = "unread_count" if "unread_count" in cols else "0"
        group_expr = "is_group" if "is_group" in cols else "(jid LIKE '%@g.us')"
        rows = conn.execute(
            f"""
            SELECT jid,
                   COALESCE(NULLIF(name, ''), jid) AS name,
                   last_message_time,
                   {preview_expr} AS last_message_preview,
                   {unread_expr} AS unread_count,
                   {group_expr} AS is_group
            FROM chats
            ORDER BY last_message_time DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return {
        "chats": [
            {
                "jid": row["jid"],
                "name": row["name"],
                "last_message_time": row["last_message_time"],
                "last_message_preview": row["last_message_preview"],
                "unread_count": int(row["unread_count"] or 0),
                "is_group": bool(row["is_group"]),
            }
            for row in rows
        ]
    }


def _sqlite_list_messages(
    db_path: Path,
    *,
    chat_jid: str | None,
    limit: int,
    query: str | None,
) -> dict[str, Any]:
    with _open_readonly_sqlite(db_path) as conn:
        if not _table_exists(conn, "messages"):
            return {"messages": []}
        cols = _table_columns(conn, "messages")
        sender_name_expr = "sender_name" if "sender_name" in cols else "''"
        clauses: list[str] = []
        params: list[Any] = []
        if chat_jid:
            clauses.append("chat_jid = ?")
            params.append(chat_jid)
        if query:
            like = f"%{query.lower()}%"
            if "sender_name" in cols:
                clauses.append("(LOWER(content) LIKE ? OR LOWER(sender_name) LIKE ?)")
                params.extend([like, like])
            else:
                clauses.append("LOWER(content) LIKE ?")
                params.append(like)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = conn.execute(
            f"""
            SELECT id, chat_jid, sender, {sender_name_expr} AS sender_name,
                   content, timestamp, is_from_me
            FROM messages
            {where_sql}
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
    return {
        "messages": [
            {
                "id": row["id"],
                "chat_jid": row["chat_jid"],
                "sender_jid": row["sender"],
                "sender_name": row["sender_name"],
                "from_me": bool(row["is_from_me"]),
                "timestamp": row["timestamp"],
                "text": row["content"],
            }
            for row in rows
        ]
    }


def _sqlite_search_contacts(db_path: Path, query: str) -> dict[str, Any]:
    like = f"%{query.lower()}%"
    results: dict[str, dict[str, str]] = {}
    with _open_readonly_sqlite(db_path) as conn:
        if _table_exists(conn, "contacts"):
            rows = conn.execute(
                """
                SELECT jid, name, notify, phone FROM contacts
                WHERE LOWER(name) LIKE ? OR LOWER(notify) LIKE ?
                   OR phone LIKE ? OR LOWER(jid) LIKE ?
                LIMIT 50
                """,
                (like, like, like, like),
            ).fetchall()
            for row in rows:
                jid = str(row["jid"])
                results[jid] = {
                    "jid": jid,
                    "name": row["name"] or row["notify"] or row["phone"] or jid,
                    "phone": row["phone"] or jid.split("@")[0],
                }
        if _table_exists(conn, "chats"):
            rows = conn.execute(
                """
                SELECT jid, name FROM chats
                WHERE LOWER(name) LIKE ? OR LOWER(jid) LIKE ?
                LIMIT 50
                """,
                (like, like),
            ).fetchall()
            for row in rows:
                jid = str(row["jid"])
                if jid not in results:
                    results[jid] = {
                        "jid": jid,
                        "name": row["name"] or jid.split("@")[0],
                        "phone": jid.split("@")[0],
                    }
    return {"contacts": list(results.values())[:50]}


@mcp.tool()
async def list_chats(limit: int = 20) -> str:
    """List recent WhatsApp chats ordered by most recent message."""
    try:
        safe_limit = _clamp_limit(limit)
        db_path = get_sqlite_db_path()
        if db_path is not None:
            return _format_json(_sqlite_list_chats(db_path, safe_limit))
        data = await _request_bridge("GET", "/chats", params={"limit": safe_limit})
        return _format_json({"chats": data.get("chats", [])})
    except (ValueError, FileNotFoundError, sqlite3.Error, BridgeRequestError) as exc:
        return f"Error: {exc}"


@mcp.tool()
async def list_messages(
    chat_jid: str | None = None,
    limit: int = 5,
    query: str | None = None,
) -> str:
    """List recent WhatsApp messages, optionally filtered by chat JID and/or text query."""
    try:
        safe_limit = _clamp_limit(limit)
        cleaned_jid = chat_jid.strip() if chat_jid else None
        cleaned_query = query.strip() if query else None
        db_path = get_sqlite_db_path()
        if db_path is not None:
            return _format_json(
                _sqlite_list_messages(
                    db_path,
                    chat_jid=cleaned_jid,
                    limit=safe_limit,
                    query=cleaned_query,
                )
            )
        params: dict[str, Any] = {"limit": safe_limit}
        if cleaned_jid:
            params["chat_jid"] = cleaned_jid
        if cleaned_query:
            params["query"] = cleaned_query
        data = await _request_bridge("GET", "/messages", params=params)
        return _format_json({"messages": data.get("messages", [])})
    except (ValueError, FileNotFoundError, sqlite3.Error, BridgeRequestError) as exc:
        return f"Error: {exc}"


@mcp.tool()
async def search_contacts(query: str) -> str:
    """Search WhatsApp contacts and chats by name, phone number, or JID."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return "Error: Search query must not be empty."

    try:
        db_path = get_sqlite_db_path()
        if db_path is not None:
            return _format_json(_sqlite_search_contacts(db_path, cleaned_query))
        data = await _request_bridge(
            "GET",
            "/contacts",
            params={"query": cleaned_query},
        )
        return _format_json({"contacts": data.get("contacts", [])})
    except (FileNotFoundError, sqlite3.Error, BridgeRequestError) as exc:
        return f"Error: {exc}"


@mcp.tool()
async def send_message(recipient: str, message: str) -> str:
    """Send a WhatsApp text message to a recipient phone number, JID, or contact name."""
    cleaned_recipient = recipient.strip()
    if not cleaned_recipient:
        return "Error: Recipient must not be empty."
    if not message.strip():
        return "Error: Message must not be empty."

    try:
        data = await _request_bridge(
            "POST",
            "/send",
            json_body={"recipient": cleaned_recipient, "message": message},
        )
        return _format_json(data)
    except BridgeRequestError as exc:
        return f"Error: {exc}"


def main() -> None:
    """Run the WhatsApp FastMCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
