"""FastAPI live telemetry, trial-mode, verified auth, Google OAuth, and WebSocket server."""

from __future__ import annotations

import asyncio
import copy
import hmac
import inspect
import json
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlencode

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

from assistant.config import Settings
from assistant.memory.cache import ResponseCache
from assistant.memory.user_memory import UserMemoryManager
from assistant.storage.auth import (
    AuthError,
    AuthService,
    DuplicateUserError,
    EmailNotVerifiedError,
    InvalidCredentialsError,
    InvalidVerificationCodeError,
    UserRecord,
)
from assistant.storage.database import AssistantDatabase
from assistant.storage.email_sender import send_verification_email
from assistant.storage.rate_limit import RateLimiter, RateLimitResult
from assistant.storage.trial import TrialStatus, TrialTracker

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
PROJECT_ROOT = Path(__file__).resolve().parents[3]

SESSION_COOKIE_NAME = "assistant_session"
TRIAL_COOKIE_NAME = "assistant_trial"
OAUTH_STATE_COOKIE_NAME = "assistant_oauth_state"

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"

VALID_TOOL_STATUSES = {"RUNNING", "AWAITING_CONFIRM", "DONE", "ERROR"}

_TOOL_STATUS_ALIASES: dict[str, str] = {
    "running": "RUNNING",
    "started": "RUNNING",
    "start": "RUNNING",
    "in_progress": "RUNNING",
    "awaiting_confirm": "AWAITING_CONFIRM",
    "awaiting_confirmation": "AWAITING_CONFIRM",
    "pending_confirm": "AWAITING_CONFIRM",
    "pending_confirmation": "AWAITING_CONFIRM",
    "pending": "AWAITING_CONFIRM",
    "hitl_pending": "AWAITING_CONFIRM",
    "done": "DONE",
    "completed": "DONE",
    "complete": "DONE",
    "success": "DONE",
    "ok": "DONE",
    "finished": "DONE",
    "error": "ERROR",
    "failed": "ERROR",
    "failure": "ERROR",
    "cancelled": "ERROR",
    "canceled": "ERROR",
    "rejected": "ERROR",
    "timeout": "ERROR",
}

DEFAULT_CAPABILITIES: list[dict[str, str]] = [
    {"id": "calendar_gmail", "label": "Calendar & Gmail", "desc": "Events, inbox & replies", "detail": "Events, inbox & replies", "status": "Ready"},
    {"id": "drive_youtube", "label": "Drive & YouTube", "desc": "Docs, notes & video search", "detail": "Docs, notes & video search", "status": "Ready"},
    {"id": "whatsapp", "label": "WhatsApp", "desc": "Chats, contacts & messaging", "detail": "Chats, contacts & messaging", "status": "Ready"},
    {"id": "browser_apps", "label": "Browser & Apps", "desc": "Web search & local apps", "detail": "Web search & local apps", "status": "Connected"},
]

ChatHandler = Callable[[str | None, str], Awaitable[dict[str, Any] | str] | dict[str, Any] | str]


class RegisterPayload(BaseModel):
    email: str
    password: str
    display_name: str = ""


class VerifyEmailPayload(BaseModel):
    email: str
    code: str


class ResendVerificationPayload(BaseModel):
    email: str


class LoginPayload(BaseModel):
    email: str
    password: str


class ChatPayload(BaseModel):
    message: str | None = None
    text: str | None = None
    query: str | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_tool_status(raw_status: Any) -> str:
    text = str(raw_status or "RUNNING").strip()
    upper = text.upper()
    if upper in VALID_TOOL_STATUSES:
        return upper
    return _TOOL_STATUS_ALIASES.get(text.lower(), "RUNNING")


def _to_float_ms(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return round(float(value), 2)
    except (TypeError, ValueError):
        return default


def _is_loopback_peer(host: str) -> bool:
    return host in {"127.0.0.1", "::1", "localhost", "testclient"}


def _client_ip(request: Request, settings: Settings | None = None) -> str:
    peer = str(request.client.host) if (request.client and request.client.host) else "127.0.0.1"
    trust_proxy = bool(settings.trust_proxy_headers) if settings is not None else True
    if trust_proxy and _is_loopback_peer(peer):
        cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
        if cf_ip:
            return cf_ip
        forwarded = request.headers.get("x-forwarded-for") or ""
        if forwarded:
            first = forwarded.split(",", 1)[0].strip()
            if first:
                return first
    return peer


def _is_https_request(request: Request, settings: Settings | None = None) -> bool:
    if request.url.scheme == "https":
        return True
    trust_proxy = bool(settings.trust_proxy_headers) if settings is not None else True
    if trust_proxy:
        fwd_proto = (request.headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip().lower()
        if fwd_proto == "https":
            return True
    if settings is not None and (settings.public_base_url or "").strip().lower().startswith("https://"):
        return True
    return False


def _build_google_redirect_uri(request: Request, settings: Settings | None = None) -> str:
    callback_path = request.app.url_path_for("auth_google_callback")
    if settings is not None:
        public_base = (settings.public_base_url or "").strip().rstrip("/")
        if public_base:
            return f"{public_base}{callback_path}"
    trust_proxy = bool(settings.trust_proxy_headers) if settings is not None else True
    if trust_proxy:
        fwd_proto = (request.headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip().lower()
        fwd_host = (request.headers.get("x-forwarded-host") or "").split(",", 1)[0].strip()
        if fwd_proto and fwd_host:
            return f"{fwd_proto}://{fwd_host}{callback_path}"
    return str(request.url_for("auth_google_callback"))


def _should_hide_dev_verification_code(settings: Settings | None) -> bool:
    if settings is None:
        return False
    if settings.hide_dev_verification_code:
        return True
    if (settings.public_base_url or "").strip():
        return True
    return False


def _extract_session_token(
    cookies: dict[str, str],
    headers: Any,
    query_params: Any = None,
) -> str | None:
    token = cookies.get(SESSION_COOKIE_NAME)
    if token:
        return token
    auth_header = headers.get("authorization") if headers else None
    if auth_header and auth_header.lower().startswith("bearer "):
        bearer = auth_header[7:].strip()
        if bearer:
            return bearer
    if query_params is not None:
        q_token = query_params.get("token")
        if q_token:
            return str(q_token)
    return None


def _rate_limit_headers(result: RateLimitResult) -> dict[str, str]:
    headers = {
        "X-RateLimit-Limit": str(result.limit),
        "X-RateLimit-Remaining": str(result.remaining),
        "X-RateLimit-Reset": str(int(max(0.0, result.reset_secs))),
    }
    if not result.allowed:
        headers["Retry-After"] = str(max(1, int(result.retry_after_secs + 0.999)))
    return headers


def _resolve_google_oauth_config(settings: Settings | None) -> tuple[str, str] | None:
    if settings is not None:
        cid = (settings.google_oauth_client_id or "").strip()
        csec = (settings.google_oauth_client_secret or "").strip()
        if cid and csec:
            return cid, csec

    for rel in ("config/credentials/credentials.json", "config/credintials/credentials.json"):
        candidate = PROJECT_ROOT / rel
        if candidate.is_file():
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8"))
                section = raw.get("web") or raw.get("installed") or {}
                cid = str(section.get("client_id") or "").strip()
                csec = str(section.get("client_secret") or "").strip()
                if cid and csec:
                    return cid, csec
            except Exception:
                continue
    return None


_CAPABILITY_STATUS_LABELS: dict[str, str] = {
    "connected": "Connected",
    "app_ready": "App Ready",
    "app ready": "App Ready",
    "qr_needed": "QR Link Needed",
    "qr_link_needed": "QR Link Needed",
    "qr link needed": "QR Link Needed",
    "ready": "Ready",
    "active": "Connected",
    "offline": "Offline",
}


def _normalize_cap_status(raw: Any) -> str:
    text = str(raw or "Ready").strip()
    return _CAPABILITY_STATUS_LABELS.get(text.lower(), text)


def _unpack_cap_entry(raw: Any, default_status: str, default_desc: str) -> tuple[str, str]:
    if isinstance(raw, dict):
        status = _normalize_cap_status(raw.get("status") or default_status)
        detail = str(raw.get("detail") or raw.get("desc") or raw.get("description") or default_desc)
        return status, detail
    status = _normalize_cap_status(raw if raw is not None else default_status)
    return status, default_desc


def _normalize_capabilities(capabilities: list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, str]]:
    if isinstance(capabilities, list):
        normalized: list[dict[str, str]] = []
        for item in capabilities:
            if not isinstance(item, dict):
                continue
            desc = str(item.get("detail") or item.get("desc") or item.get("description") or "")
            normalized.append(
                {
                    "id": str(item.get("id") or item.get("name") or item.get("label") or "cap"),
                    "label": str(item.get("label") or item.get("name") or item.get("id") or "Capability"),
                    "desc": str(item.get("desc") or item.get("description") or desc),
                    "detail": desc,
                    "status": _normalize_cap_status(item.get("status")),
                }
            )
        return normalized

    if isinstance(capabilities, dict):
        os_status, os_detail = _unpack_cap_entry(
            capabilities.get("os_browser"),
            "Connected",
            "Web search & local apps",
        )
        g_status, g_detail = _unpack_cap_entry(
            capabilities.get("google_workspace"),
            "Ready",
            "Events, inbox & replies",
        )
        g_drive_detail = (
            g_detail
            if isinstance(capabilities.get("google_workspace"), dict)
            and (capabilities["google_workspace"].get("detail") or capabilities["google_workspace"].get("desc"))
            else "Docs, notes & video search"
        )
        wa_raw = capabilities.get("whatsapp")
        wa_status_only = _normalize_cap_status(
            wa_raw.get("status") if isinstance(wa_raw, dict) else (wa_raw if wa_raw is not None else "Offline")
        )
        wa_default_desc = (
            "App open works; link QR bridge for chat read/send"
            if wa_status_only in {"App Ready", "QR Link Needed"}
            else "Chats, contacts & messaging"
        )
        wa_status, wa_detail = _unpack_cap_entry(wa_raw, "Offline", wa_default_desc)
        return [
            {"id": "calendar_gmail", "label": "Calendar & Gmail", "desc": g_detail, "detail": g_detail, "status": g_status},
            {"id": "drive_youtube", "label": "Drive & YouTube", "desc": g_drive_detail, "detail": g_drive_detail, "status": g_status},
            {"id": "whatsapp", "label": "WhatsApp", "desc": wa_detail, "detail": wa_detail, "status": wa_status},
            {"id": "browser_apps", "label": "Browser & Apps", "desc": os_detail, "detail": os_detail, "status": os_status},
        ]
    return copy.deepcopy(DEFAULT_CAPABILITIES)


class DashboardHub:
    """Thread-safe and async-safe state store and WebSocket broadcaster."""

    def __init__(
        self,
        *,
        max_transcripts: int = 100,
        max_tool_calls: int = 50,
        max_latencies: int = 50,
        active_user_id: str | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._max_transcripts = max_transcripts
        self._max_tool_calls = max_tool_calls
        self._max_latencies = max_latencies

        self._status: str = "idle"
        self._transcripts: list[dict[str, Any]] = []
        self._tool_calls: list[dict[str, Any]] = []
        self._pending_hitl: dict[str, Any] | None = None
        self._latencies: list[dict[str, Any]] = []
        self._capabilities: list[dict[str, str]] = copy.deepcopy(DEFAULT_CAPABILITIES)
        self._active_user_id: str | None = active_user_id

        self._seq: int = 0
        self._turn_counter: int = 0
        self._clients: dict[WebSocket, tuple[asyncio.AbstractEventLoop, str | None]] = {}

    @property
    def active_user_id(self) -> str | None:
        """Return the currently active dashboard user ID (if any)."""
        with self._lock:
            return self._active_user_id

    def set_active_user(self, user_id: str | None) -> None:
        """Track the active dashboard user ID for voice/agent session sharing."""
        with self._lock:
            self._active_user_id = user_id

    def set_capabilities(self, capabilities: list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, str]]:
        """Update integration capability badges and notify connected clients."""
        normalized = _normalize_capabilities(capabilities)
        with self._lock:
            self._capabilities = normalized
        self.publish({"type": "capabilities", "capabilities": normalized})
        return normalized

    def register_client(
        self,
        websocket: WebSocket,
        loop: asyncio.AbstractEventLoop | None = None,
        *,
        user_id: str | None = None,
    ) -> None:
        """Register an active WebSocket connection and its owning event loop."""
        target_loop = loop or asyncio.get_running_loop()
        with self._lock:
            self._clients[websocket] = (target_loop, user_id)

    def unregister_client(self, websocket: WebSocket) -> None:
        """Remove a disconnected WebSocket connection."""
        with self._lock:
            self._clients.pop(websocket, None)

    @staticmethod
    def _matches_user(item: dict[str, Any], user_id: str | None) -> bool:
        if user_id is None:
            return True
        item_uid = item.get("user_id")
        return item_uid is None or item_uid == user_id

    def get_state(self, *, user_id: str | None = None) -> dict[str, Any]:
        """Return a thread-safe snapshot of the current dashboard state."""
        with self._lock:
            transcripts = [
                copy.deepcopy(item)
                for item in self._transcripts
                if self._matches_user(item, user_id)
            ]
            tool_calls = [
                copy.deepcopy(item)
                for item in self._tool_calls
                if self._matches_user(item, user_id)
            ]
            latencies = [
                copy.deepcopy(item)
                for item in self._latencies
                if self._matches_user(item, user_id)
            ]
            pending_hitl = None
            if self._pending_hitl is not None and self._matches_user(self._pending_hitl, user_id):
                pending_hitl = copy.deepcopy(self._pending_hitl)

            latest_latency = latencies[-1] if latencies else None
            count = len(latencies)
            if count > 0:
                averages = {
                    key: round(sum(item[key] for item in latencies) / count, 2)
                    for key in ("stt_ms", "llm_ms", "tool_ms", "tts_ms", "total_ms")
                }
            else:
                averages = {
                    "stt_ms": 0.0,
                    "llm_ms": 0.0,
                    "tool_ms": 0.0,
                    "tts_ms": 0.0,
                    "total_ms": 0.0,
                }

            return {
                "status": self._status,
                "active_user_id": self._active_user_id,
                "capabilities": copy.deepcopy(self._capabilities),
                "transcripts": transcripts,
                "tool_calls": tool_calls,
                "pending_hitl": pending_hitl,
                "latencies": latencies,
                "latency_summary": {
                    "count": count,
                    "latest": latest_latency,
                    "averages": averages,
                },
                "connected_clients": len(self._clients),
            }

    def publish(self, event: dict[str, Any]) -> dict[str, Any]:
        """Update dashboard state and broadcast the event to matching WebSocket clients."""
        normalized, clients_snapshot = self._apply_event(event)
        self._dispatch_to_clients(normalized, clients_snapshot)
        return normalized

    async def apublish(self, event: dict[str, Any]) -> dict[str, Any]:
        """Async variant of ``publish`` that awaits same-loop WebSocket deliveries."""
        normalized, clients_snapshot = self._apply_event(event)
        if not clients_snapshot:
            return normalized

        event_uid = normalized.get("user_id")
        current_loop = asyncio.get_running_loop()
        same_loop_tasks = []
        for ws, (client_loop, client_uid) in clients_snapshot:
            if event_uid is not None and client_uid is not None and event_uid != client_uid:
                continue
            if client_loop.is_closed():
                self.unregister_client(ws)
                continue
            if client_loop is current_loop:
                same_loop_tasks.append(self._send_safe(ws, normalized))
            else:
                asyncio.run_coroutine_threadsafe(
                    self._send_safe(ws, normalized),
                    client_loop,
                )

        if same_loop_tasks:
            await asyncio.gather(*same_loop_tasks, return_exceptions=True)
        return normalized

    def _apply_event(
        self,
        event: dict[str, Any],
    ) -> tuple[dict[str, Any], list[tuple[WebSocket, tuple[asyncio.AbstractEventLoop, str | None]]]]:
        payload = (
            copy.deepcopy(event)
            if isinstance(event, dict)
            else {"type": "unknown", "data": event}
        )
        event_type = str(payload.get("type") or payload.get("event") or "unknown").strip().lower()
        payload["type"] = event_type
        payload.setdefault("timestamp", _utc_now_iso())

        with self._lock:
            self._seq += 1
            seq = self._seq
            payload.setdefault("seq", seq)

            if event_type == "transcript":
                self._handle_transcript_locked(payload, seq)
            elif event_type in {"tool_call", "tool_status", "tool"}:
                self._handle_tool_call_locked(payload, seq)
            elif event_type in {"hitl_pending", "hitl_requested", "hitl"}:
                self._handle_hitl_locked(payload, seq)
            elif event_type in {
                "hitl_resolved",
                "hitl_confirmed",
                "hitl_cancelled",
                "hitl_canceled",
                "hitl_cleared",
            }:
                self._handle_hitl_resolved_locked(payload, event_type)
            elif event_type in {"latency", "turn_latency", "metrics"}:
                self._handle_latency_locked(payload)
            elif event_type in {"status", "pipeline_status"}:
                self._status = str(payload.get("status") or payload.get("state") or "idle")
                payload["status"] = self._status
            elif event_type == "capabilities" and isinstance(payload.get("capabilities"), (list, dict)):
                self._capabilities = _normalize_capabilities(payload["capabilities"])
            elif event_type in {"reset", "state_reset"}:
                self._status = "idle"
                self._transcripts.clear()
                self._tool_calls.clear()
                self._pending_hitl = None
                self._latencies.clear()

            clients_snapshot = list(self._clients.items())

        return payload, clients_snapshot

    def _handle_transcript_locked(self, payload: dict[str, Any], seq: int) -> None:
        role = str(payload.get("role", "user")).strip().lower() or "user"
        text = str(payload.get("text", ""))
        is_final = bool(payload.get("is_final", True))
        turn_id = payload.get("turn_id")
        user_id = payload.get("user_id")
        entry_id = str(payload.get("id") or payload.get("transcript_id") or f"tr-{seq}")

        record = {
            "id": entry_id,
            "role": role,
            "text": text,
            "is_final": is_final,
            "turn_id": turn_id,
            "user_id": user_id,
            "timestamp": payload["timestamp"],
        }
        payload.update({"id": entry_id, "role": role, "text": text, "is_final": is_final})

        for idx, existing in enumerate(self._transcripts):
            if existing["id"] == entry_id:
                self._transcripts[idx] = record
                return

        if (
            self._transcripts
            and not self._transcripts[-1]["is_final"]
            and self._transcripts[-1]["role"] == role
            and self._transcripts[-1].get("turn_id") == turn_id
            and self._transcripts[-1].get("user_id") == user_id
        ):
            record["id"] = self._transcripts[-1]["id"]
            payload["id"] = record["id"]
            self._transcripts[-1] = record
            return

        self._transcripts.append(record)
        if len(self._transcripts) > self._max_transcripts:
            del self._transcripts[: len(self._transcripts) - self._max_transcripts]

    def _handle_tool_call_locked(self, payload: dict[str, Any], seq: int) -> None:
        raw_call_id = payload.get("call_id") or payload.get("id")
        tool_name = str(
            payload.get("tool_name") or payload.get("name") or payload.get("tool") or "unknown_tool"
        )
        status = _normalize_tool_status(payload.get("status"))
        server = payload.get("server")
        args = payload.get("args") if "args" in payload else payload.get("arguments")
        result = payload.get("result") if "result" in payload else payload.get("summary")
        error = payload.get("error")
        duration_ms = payload.get("duration_ms")
        user_id = payload.get("user_id")

        payload["tool_name"] = tool_name
        payload["status"] = status

        target_idx: int | None = None
        if raw_call_id is not None:
            call_id_str = str(raw_call_id)
            for idx in range(len(self._tool_calls) - 1, -1, -1):
                if self._tool_calls[idx]["call_id"] == call_id_str:
                    target_idx = idx
                    break
        else:
            for idx in range(len(self._tool_calls) - 1, -1, -1):
                candidate = self._tool_calls[idx]
                if candidate["tool_name"] == tool_name and candidate["status"] in {
                    "RUNNING",
                    "AWAITING_CONFIRM",
                }:
                    target_idx = idx
                    break

        if target_idx is not None:
            existing = self._tool_calls[target_idx]
            call_id_str = existing["call_id"]
            updated = {
                "call_id": call_id_str,
                "tool_name": tool_name,
                "server": server if server is not None else existing.get("server"),
                "status": status,
                "args": copy.deepcopy(args) if args is not None else existing.get("args"),
                "result": result if result is not None else existing.get("result"),
                "error": error if error is not None else existing.get("error"),
                "duration_ms": (
                    _to_float_ms(duration_ms)
                    if duration_ms is not None
                    else existing.get("duration_ms")
                ),
                "user_id": user_id if user_id is not None else existing.get("user_id"),
                "timestamp": payload["timestamp"],
            }
            self._tool_calls[target_idx] = updated
        else:
            call_id_str = str(raw_call_id) if raw_call_id is not None else f"tool-{seq}"
            record = {
                "call_id": call_id_str,
                "tool_name": tool_name,
                "server": server,
                "status": status,
                "args": copy.deepcopy(args) if args is not None else None,
                "result": result,
                "error": error,
                "duration_ms": _to_float_ms(duration_ms) if duration_ms is not None else None,
                "user_id": user_id,
                "timestamp": payload["timestamp"],
            }
            self._tool_calls.append(record)
            if len(self._tool_calls) > self._max_tool_calls:
                del self._tool_calls[: len(self._tool_calls) - self._max_tool_calls]

        payload["call_id"] = call_id_str

        if status == "AWAITING_CONFIRM":
            self._pending_hitl = {
                "active": True,
                "action_id": payload.get("action_id") or call_id_str,
                "tool_name": tool_name,
                "server": server,
                "args": copy.deepcopy(args) if args is not None else {},
                "summary": payload.get("summary") or f"Confirm write action: {tool_name}",
                "prompt": payload.get("prompt")
                or 'Say "Yes, confirm" to execute or "Cancel" to abort.',
                "user_id": user_id,
                "timestamp": payload["timestamp"],
            }
        elif status in {"DONE", "ERROR"} and self._pending_hitl is not None:
            pending_id = self._pending_hitl.get("action_id")
            if pending_id == call_id_str or (
                raw_call_id is None and self._pending_hitl.get("tool_name") == tool_name
            ):
                self._pending_hitl = None

    def _handle_hitl_locked(self, payload: dict[str, Any], seq: int) -> None:
        raw_status = str(payload.get("status", "")).strip().lower()
        if payload.get("active") is False or raw_status in {
            "confirmed",
            "cancelled",
            "canceled",
            "rejected",
            "cleared",
            "done",
            "resolved",
        }:
            self._handle_hitl_resolved_locked(payload, raw_status or "hitl_resolved")
            return

        tool_name = str(
            payload.get("tool_name") or payload.get("name") or payload.get("tool") or "write_action"
        )
        action_id = str(payload.get("action_id") or payload.get("call_id") or f"hitl-{seq}")
        args = payload.get("args") if "args" in payload else payload.get("arguments")
        summary = payload.get("summary") or f"Confirm write action: {tool_name}"
        prompt = payload.get("prompt") or 'Say "Yes, confirm" to execute or "Cancel" to abort.'

        self._pending_hitl = {
            "active": True,
            "action_id": action_id,
            "tool_name": tool_name,
            "server": payload.get("server"),
            "args": copy.deepcopy(args) if args is not None else {},
            "summary": summary,
            "prompt": prompt,
            "user_id": payload.get("user_id"),
            "timestamp": payload["timestamp"],
        }
        payload.update(
            {
                "active": True,
                "action_id": action_id,
                "tool_name": tool_name,
                "summary": summary,
                "prompt": prompt,
            }
        )

    def _handle_hitl_resolved_locked(self, payload: dict[str, Any], event_type: str) -> None:
        previous = self._pending_hitl
        self._pending_hitl = None

        outcome = str(
            payload.get("outcome")
            or payload.get("status")
            or ("cancelled" if "cancel" in event_type else "confirmed")
        ).lower()
        payload["outcome"] = outcome

        if outcome in {"cancelled", "canceled", "rejected"}:
            target_id = payload.get("action_id") or payload.get("call_id") or (
                previous.get("action_id") if previous else None
            )
            target_tool = payload.get("tool_name") or (
                previous.get("tool_name") if previous else None
            )
            for idx in range(len(self._tool_calls) - 1, -1, -1):
                tc = self._tool_calls[idx]
                if tc["status"] != "AWAITING_CONFIRM":
                    continue
                if (target_id and tc["call_id"] == target_id) or (
                    target_tool and tc["tool_name"] == target_tool
                ):
                    tc["status"] = "ERROR"
                    tc["error"] = payload.get("reason") or "Cancelled by user"
                    tc["timestamp"] = payload["timestamp"]
                    break

    def _handle_latency_locked(self, payload: dict[str, Any]) -> None:
        stt_ms = _to_float_ms(payload.get("stt_ms"))
        llm_ms = _to_float_ms(payload.get("llm_ms"))
        tool_ms = _to_float_ms(payload.get("tool_ms"))
        tts_ms = _to_float_ms(payload.get("tts_ms"))
        if payload.get("total_ms") is not None:
            total_ms = _to_float_ms(payload.get("total_ms"))
        else:
            total_ms = round(stt_ms + llm_ms + tool_ms + tts_ms, 2)

        turn_id = payload.get("turn_id")
        if turn_id is None:
            self._turn_counter += 1
            turn_id = self._turn_counter

        record = {
            "turn_id": turn_id,
            "stt_ms": stt_ms,
            "llm_ms": llm_ms,
            "tool_ms": tool_ms,
            "tts_ms": tts_ms,
            "total_ms": total_ms,
            "user_id": payload.get("user_id"),
            "timestamp": payload["timestamp"],
        }
        payload.update(record)

        for idx in range(len(self._latencies) - 1, -1, -1):
            if self._latencies[idx]["turn_id"] == turn_id:
                self._latencies[idx] = record
                return

        self._latencies.append(record)
        if len(self._latencies) > self._max_latencies:
            del self._latencies[: len(self._latencies) - self._max_latencies]

    def _dispatch_to_clients(
        self,
        payload: dict[str, Any],
        clients_snapshot: list[tuple[WebSocket, tuple[asyncio.AbstractEventLoop, str | None]]],
    ) -> None:
        if not clients_snapshot:
            return

        event_uid = payload.get("user_id")
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        for ws, (client_loop, client_uid) in clients_snapshot:
            if event_uid is not None and client_uid is not None and event_uid != client_uid:
                continue
            if client_loop.is_closed():
                self.unregister_client(ws)
                continue
            if current_loop is client_loop:
                client_loop.create_task(self._send_safe(ws, payload))
            else:
                asyncio.run_coroutine_threadsafe(
                    self._send_safe(ws, payload),
                    client_loop,
                )

    async def _send_safe(self, websocket: WebSocket, payload: dict[str, Any]) -> None:
        try:
            await websocket.send_json(payload)
        except Exception:
            self.unregister_client(websocket)


def _fallback_memory_chat(
    *,
    user_id: str,
    message: str,
    memory_manager: UserMemoryManager | None,
    response_cache: ResponseCache | None,
) -> tuple[str, bool, dict[str, Any]]:
    """Silent backend memory/cache fallback when no live LangGraph chat_handler is attached."""
    if response_cache is not None:
        cached = response_cache.get(user_id, message)
        if cached is not None:
            if memory_manager is not None:
                memory_manager.record_turn(user_id, message, cached.response_text)
            return cached.response_text, True, {"source": "cache"}

    recall: dict[str, Any] = {"preferences": {}, "memories": [], "history": []}
    if memory_manager is not None:
        recall = memory_manager.recall_relevant(user_id, message, limit=6)

    prefs = recall.get("preferences") or {}
    memories = recall.get("memories") or []
    history = recall.get("history") or []

    parts: list[str] = []
    lowered = message.lower()

    if any(k in lowered for k in ("remember that", "my name is", "i live in", "i work as", "i prefer")):
        if memory_manager is not None:
            turn_info = memory_manager.record_turn(user_id, message, "Got it, I'll remember that.")
            if not (turn_info.get("extracted_memories") or turn_info.get("extracted_preferences")):
                memory_manager.remember_fact(user_id, message, category="personal_data", source="chat")
            return "Got it — I've noted that.", False, {"source": "memory_write"}

    if memories:
        mem_lines = [
            (m.get("summary") or m.get("content", ""))
            if isinstance(m, dict)
            else (getattr(m, "summary", None) or getattr(m, "content", ""))
            for m in memories[:3]
        ]
        mem_lines = [line for line in mem_lines if line]
        if mem_lines:
            parts.append(" ".join(mem_lines))

    if prefs and any(
        w in lowered for w in ("prefer", "preference", "setting", "my ", "about me", "who am i", "data")
    ):
        pref_str = ", ".join(f"{k}: {v}" for k, v in list(prefs.items())[:5])
        parts.append(f"Saved details: {pref_str}.")

    if history and not parts:
        snippets = []
        for h in history[:2]:
            h_content = h.get("content", "") if isinstance(h, dict) else getattr(h, "content", "")
            if h_content:
                snippets.append(h_content)
        if snippets:
            parts.append("Earlier you mentioned: " + "; ".join(snippets) + ".")

    if not parts:
        parts.append(
            "I'm ready! Ask me about your schedule, emails, Drive files, WhatsApp, or tell me to open an app."
        )

    reply = " ".join(parts)
    if memory_manager is not None:
        memory_manager.record_turn(user_id, message, reply)
    if response_cache is not None and response_cache.is_cacheable_query(message):
        response_cache.set(user_id, message, reply, metadata={"source": "fallback"})
    return reply, False, {"source": "fallback"}


def create_app(
    hub_instance: DashboardHub | None = None,
    *,
    db: AssistantDatabase | None = None,
    auth_service: AuthService | None = None,
    rate_limiter: RateLimiter | None = None,
    auth_rate_limiter: RateLimiter | None = None,
    response_cache: ResponseCache | None = None,
    memory_manager: UserMemoryManager | None = None,
    trial_tracker: TrialTracker | None = None,
    chat_handler: ChatHandler | None = None,
    settings: Settings | None = None,
    google_http_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create and configure the FastAPI dashboard application."""
    active_hub = hub_instance or DashboardHub()

    if settings is not None and db is None:
        db = AssistantDatabase(settings.assistant_db_path)
        db.initialize()

    if db is not None:
        db.initialize()
        if auth_service is None:
            ttl_hours = settings.session_ttl_hours if settings is not None else 168
            auth_service = AuthService(db, session_ttl_hours=ttl_hours)
        if rate_limiter is None:
            max_req = settings.rate_limit_requests if settings is not None else 30
            win_secs = settings.rate_limit_window_secs if settings is not None else 60
            rate_limiter = RateLimiter(db, max_requests=max_req, window_secs=win_secs)
        if auth_rate_limiter is None:
            auth_max = settings.auth_rate_limit_requests if settings is not None else 10
            auth_win = settings.auth_rate_limit_window_secs if settings is not None else 60
            auth_rate_limiter = RateLimiter(db, max_requests=auth_max, window_secs=auth_win)
        if response_cache is None:
            cache_ttl = settings.cache_ttl_secs if settings is not None else 300
            cache_max = settings.cache_max_items if settings is not None else 256
            response_cache = ResponseCache(db, ttl_secs=cache_ttl, max_items=cache_max)
        if memory_manager is None:
            memory_manager = UserMemoryManager(db)
        if trial_tracker is None:
            trial_limit = settings.trial_query_limit if settings is not None else 10
            trial_tracker = TrialTracker(db, max_queries=trial_limit)

    application = FastAPI(title="BEEP AI Personal Assistant Dashboard", version="0.3.1")
    application.state.hub = active_hub
    application.state.db = db
    application.state.auth_service = auth_service
    application.state.rate_limiter = rate_limiter
    application.state.auth_rate_limiter = auth_rate_limiter
    application.state.response_cache = response_cache
    application.state.memory_manager = memory_manager
    application.state.trial_tracker = trial_tracker
    application.state.chat_handler = chat_handler
    application.state.settings = settings
    application.state.google_http_transport = google_http_transport

    def _auth_enabled() -> bool:
        return application.state.auth_service is not None

    def _resolve_user(request: Request) -> UserRecord | None:
        svc: AuthService | None = application.state.auth_service
        if svc is None:
            return None
        token = _extract_session_token(request.cookies, request.headers, request.query_params)
        if not token:
            return None
        return svc.get_user_by_session(token)

    def _resolve_trial(request: Request) -> tuple[str, bool, TrialStatus | None]:
        raw = (request.cookies.get(TRIAL_COOKIE_NAME) or "").strip()
        is_new = not bool(raw)
        trial_id = raw or secrets.token_hex(12)
        tracker: TrialTracker | None = application.state.trial_tracker
        status = tracker.peek(trial_id) if tracker is not None else None
        return trial_id, is_new, status

    def _ensure_guest_user_id(trial_id: str) -> str:
        svc: AuthService | None = application.state.auth_service
        if svc is not None:
            guest = svc.ensure_user(f"trial-{trial_id}@trial.local", display_name="Guest")
            return guest.id
        return f"guest:{trial_id}"

    def _set_trial_cookie(response: Response, trial_id: str, request: Request) -> None:
        response.set_cookie(
            key=TRIAL_COOKIE_NAME,
            value=trial_id,
            max_age=30 * 86400,
            httponly=True,
            samesite="lax",
            secure=_is_https_request(request, application.state.settings),
            path="/",
        )

    def _set_session_cookie(response: Response, token: str, request: Request) -> None:
        svc: AuthService | None = application.state.auth_service
        max_age = svc.session_ttl_hours * 3600 if svc is not None else 7 * 86400
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            max_age=max_age,
            httponly=True,
            samesite="lax",
            secure=_is_https_request(request, application.state.settings),
            path="/",
        )

    def _check_auth_rate_limit(request: Request) -> Response | None:
        limiter: RateLimiter | None = application.state.auth_rate_limiter
        if limiter is None:
            return None
        res = limiter.check(f"auth:{_client_ip(request, application.state.settings)}")
        if not res.allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": (
                        f"Too many authentication attempts. Try again in "
                        f"{max(1, int(res.retry_after_secs + 0.999))}s."
                    ),
                    "rate_limit": res.to_dict(),
                },
                headers=_rate_limit_headers(res),
            )
        return None

    def _get_rate_limit_snapshot(
        user: UserRecord | None,
        trial_id: str | None = None,
        request: Request | None = None,
    ) -> dict[str, Any] | None:
        limiter: RateLimiter | None = application.state.rate_limiter
        if limiter is None:
            return None
        if user is not None:
            key = f"user:{user.id}"
        elif trial_id:
            ip = _client_ip(request, application.state.settings) if request is not None else "127.0.0.1"
            key = f"trial:{trial_id}:{ip}"
        else:
            key = "global"
        return limiter.peek(key).to_dict()

    @application.get("/", response_class=HTMLResponse)
    async def get_dashboard() -> HTMLResponse:
        if not INDEX_HTML_PATH.is_file():
            raise HTTPException(status_code=404, detail="Dashboard index.html not found")
        return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))

    @application.get("/api/auth/me")
    async def auth_me(request: Request) -> Response:
        user = _resolve_user(request)
        if user is not None:
            active_hub.set_active_user(user.id)
            return JSONResponse(
                status_code=200,
                content={
                    "auth_enabled": _auth_enabled(),
                    "authenticated": True,
                    "user": user.to_dict(),
                    "trial": None,
                    "rate_limit": _get_rate_limit_snapshot(user),
                },
            )

        trial_id, is_new, trial_status = _resolve_trial(request)
        resp = JSONResponse(
            status_code=200,
            content={
                "auth_enabled": _auth_enabled(),
                "authenticated": False,
                "user": None,
                "trial": trial_status.to_dict() if trial_status is not None else None,
                "rate_limit": _get_rate_limit_snapshot(None, trial_id, request),
            },
        )
        if is_new:
            _set_trial_cookie(resp, trial_id, request)
        return resp

    @application.post("/api/auth/register")
    async def auth_register(payload: RegisterPayload, request: Request) -> Response:
        svc: AuthService | None = application.state.auth_service
        if svc is None:
            raise HTTPException(status_code=503, detail="Authentication is not enabled.")
        limited = _check_auth_rate_limit(request)
        if limited is not None:
            return limited

        try:
            user, code = svc.register_with_verification(
                payload.email,
                payload.password,
                payload.display_name,
            )
        except DuplicateUserError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except AuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        email_sent = send_verification_email(user.email, code, application.state.settings)
        body: dict[str, Any] = {
            "verification_required": True,
            "email": user.email,
            "email_sent": email_sent,
            "user": user.to_dict(),
        }
        if not email_sent and not _should_hide_dev_verification_code(application.state.settings):
            body["dev_verification_code"] = code
        return JSONResponse(status_code=201, content=body)

    @application.post("/api/auth/verify-email")
    async def auth_verify_email(payload: VerifyEmailPayload, request: Request) -> Response:
        svc: AuthService | None = application.state.auth_service
        if svc is None:
            raise HTTPException(status_code=503, detail="Authentication is not enabled.")
        limited = _check_auth_rate_limit(request)
        if limited is not None:
            return limited

        try:
            user, token = svc.verify_email_code(payload.email, payload.code)
        except InvalidVerificationCodeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except AuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        active_hub.set_active_user(user.id)
        resp = JSONResponse(
            status_code=200,
            content={"verified": True, "user": user.to_dict()},
        )
        _set_session_cookie(resp, token, request)
        return resp

    @application.post("/api/auth/resend-verification")
    async def auth_resend_verification(payload: ResendVerificationPayload, request: Request) -> Response:
        svc: AuthService | None = application.state.auth_service
        if svc is None:
            raise HTTPException(status_code=503, detail="Authentication is not enabled.")
        limited = _check_auth_rate_limit(request)
        if limited is not None:
            return limited

        try:
            code = svc.create_verification_code(payload.email)
        except AuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        clean_email = payload.email.strip().lower()
        email_sent = send_verification_email(clean_email, code, application.state.settings)
        body: dict[str, Any] = {"email": clean_email, "email_sent": email_sent}
        if not email_sent and not _should_hide_dev_verification_code(application.state.settings):
            body["dev_verification_code"] = code
        return JSONResponse(status_code=200, content=body)

    @application.post("/api/auth/login")
    async def auth_login(payload: LoginPayload, request: Request) -> Response:
        svc: AuthService | None = application.state.auth_service
        if svc is None:
            raise HTTPException(status_code=503, detail="Authentication is not enabled.")
        limited = _check_auth_rate_limit(request)
        if limited is not None:
            return limited

        try:
            user, token = svc.authenticate_user(payload.email, payload.password, require_verified=True)
        except EmailNotVerifiedError as exc:
            clean_email = payload.email.strip().lower()
            code = svc.create_verification_code(clean_email)
            email_sent = send_verification_email(clean_email, code, application.state.settings)
            err_body: dict[str, Any] = {
                "detail": str(exc),
                "code": "EMAIL_NOT_VERIFIED",
                "email": clean_email,
                "email_sent": email_sent,
            }
            if not email_sent and not _should_hide_dev_verification_code(application.state.settings):
                err_body["dev_verification_code"] = code
            return JSONResponse(status_code=403, content=err_body)
        except InvalidCredentialsError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except AuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        active_hub.set_active_user(user.id)
        resp = JSONResponse(
            status_code=200,
            content={"user": user.to_dict(), "rate_limit": _get_rate_limit_snapshot(user)},
        )
        _set_session_cookie(resp, token, request)
        return resp

    @application.post("/api/auth/logout")
    async def auth_logout(request: Request) -> Response:
        svc: AuthService | None = application.state.auth_service
        token = _extract_session_token(request.cookies, request.headers, request.query_params)
        if svc is not None and token:
            user = svc.get_user_by_session(token)
            svc.logout_session(token)
            if user is not None and active_hub.active_user_id == user.id:
                active_hub.set_active_user(None)
        resp = JSONResponse(status_code=200, content={"ok": True})
        resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return resp

    @application.get("/api/auth/google/login")
    async def auth_google_login(request: Request) -> Response:
        svc: AuthService | None = application.state.auth_service
        if svc is None:
            raise HTTPException(status_code=503, detail="Authentication is not enabled.")

        oauth_cfg = _resolve_google_oauth_config(application.state.settings)
        if oauth_cfg is None:
            if "application/json" in request.headers.get("accept", ""):
                raise HTTPException(status_code=503, detail="Google OAuth is not configured.")
            return RedirectResponse(
                url="/?auth_error=Google+Sign-In+is+not+configured+yet",
                status_code=302,
            )

        client_id, _ = oauth_cfg
        oauth_state = secrets.token_urlsafe(24)
        redirect_uri = _build_google_redirect_uri(request, application.state.settings)
        params = urlencode(
            {
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "scope": "openid email profile",
                "state": oauth_state,
                "access_type": "online",
                "prompt": "select_account",
            }
        )
        resp = RedirectResponse(url=f"{GOOGLE_AUTH_URL}?{params}", status_code=302)
        resp.set_cookie(
            key=OAUTH_STATE_COOKIE_NAME,
            value=oauth_state,
            max_age=600,
            httponly=True,
            samesite="lax",
            secure=_is_https_request(request, application.state.settings),
            path="/",
        )
        return resp

    @application.get("/api/auth/google/callback", name="auth_google_callback")
    async def auth_google_callback(
        request: Request,
        code: str | None = None,
        state: str | None = None,
        error: str | None = None,
    ) -> Response:
        svc: AuthService | None = application.state.auth_service
        if svc is None:
            raise HTTPException(status_code=503, detail="Authentication is not enabled.")

        if error:
            return RedirectResponse(url=f"/?auth_error={urlencode({'e': error})[2:]}", status_code=302)

        expected_state = request.cookies.get(OAUTH_STATE_COOKIE_NAME) or ""
        if not state or not expected_state or not hmac.compare_digest(state, expected_state):
            raise HTTPException(status_code=400, detail="Invalid OAuth state.")
        if not code:
            raise HTTPException(status_code=400, detail="Missing authorization code.")

        oauth_cfg = _resolve_google_oauth_config(application.state.settings)
        if oauth_cfg is None:
            raise HTTPException(status_code=503, detail="Google OAuth is not configured.")
        client_id, client_secret = oauth_cfg
        redirect_uri = _build_google_redirect_uri(request, application.state.settings)

        client_kwargs: dict[str, Any] = {"timeout": 15.0}
        if application.state.google_http_transport is not None:
            client_kwargs["transport"] = application.state.google_http_transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            token_resp = await client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                },
            )
            if token_resp.status_code != 200:
                raise HTTPException(status_code=502, detail="Google token exchange failed.")
            access_token = token_resp.json().get("access_token")
            if not access_token:
                raise HTTPException(status_code=502, detail="Google token response missing access_token.")

            userinfo_resp = await client.get(
                GOOGLE_USERINFO_URL,
                headers={"Authorization": f"Bearer {access_token}"},
            )
            if userinfo_resp.status_code != 200:
                raise HTTPException(status_code=502, detail="Failed to fetch Google user profile.")
            profile = userinfo_resp.json()

        email = str(profile.get("email") or "").strip()
        if not email:
            raise HTTPException(status_code=400, detail="Google profile did not include an email.")
        display_name = str(profile.get("name") or "").strip()

        user, session_token = svc.authenticate_google_user(email, display_name=display_name)
        active_hub.set_active_user(user.id)

        resp = RedirectResponse(url="/", status_code=302)
        resp.delete_cookie(key=OAUTH_STATE_COOKIE_NAME, path="/")
        _set_session_cookie(resp, session_token, request)
        return resp

    @application.get("/api/state")
    async def get_state(request: Request) -> Response:
        user = _resolve_user(request)
        if user is not None:
            state = active_hub.get_state(user_id=user.id)
            state["auth_enabled"] = _auth_enabled()
            state["authenticated"] = True
            state["user"] = user.to_dict()
            state["trial"] = None
            state["rate_limit"] = _get_rate_limit_snapshot(user)
            return JSONResponse(status_code=200, content=state)

        trial_id, is_new, trial_status = _resolve_trial(request)
        guest_uid = _ensure_guest_user_id(trial_id) if _auth_enabled() else None
        state = active_hub.get_state(user_id=guest_uid)
        state["auth_enabled"] = _auth_enabled()
        state["authenticated"] = False
        state["user"] = None
        state["trial"] = trial_status.to_dict() if trial_status is not None else None
        state["rate_limit"] = _get_rate_limit_snapshot(None, trial_id, request)
        resp = JSONResponse(status_code=200, content=state)
        if is_new and _auth_enabled():
            _set_trial_cookie(resp, trial_id, request)
        return resp

    @application.post("/api/chat")
    async def post_chat(payload: ChatPayload, request: Request) -> Response:
        message = (payload.message or payload.text or payload.query or "").strip()
        if not message:
            raise HTTPException(status_code=400, detail="Message cannot be empty.")

        user = _resolve_user(request)
        trial_id, is_new_trial, _ = _resolve_trial(request)
        tracker: TrialTracker | None = application.state.trial_tracker
        trial_status: TrialStatus | None = None

        if user is not None:
            uid = user.id
            rate_key = f"user:{uid}"
        else:
            if tracker is not None:
                allowed, trial_status = tracker.consume(trial_id)
                if not allowed:
                    resp = JSONResponse(
                        status_code=402,
                        content={
                            "detail": (
                                "You've used your 10 free queries — Sign in or create an account to continue."
                            ),
                            "code": "TRIAL_LIMIT_REACHED",
                            "trial": trial_status.to_dict(),
                        },
                    )
                    if is_new_trial:
                        _set_trial_cookie(resp, trial_id, request)
                    return resp
            uid = _ensure_guest_user_id(trial_id) if _auth_enabled() else (active_hub.active_user_id or "default")
            rate_key = f"trial:{trial_id}"

        limiter: RateLimiter | None = application.state.rate_limiter
        rl_result: RateLimitResult | None = None
        if limiter is not None:
            rl_key = rate_key if user is not None else f"trial:{trial_id}:{_client_ip(request, application.state.settings)}"
            rl_result = limiter.check(rl_key)
            if not rl_result.allowed:
                resp = JSONResponse(
                    status_code=429,
                    content={
                        "detail": (
                            f"Rate limit exceeded. Try again in "
                            f"{max(1, int(rl_result.retry_after_secs + 0.999))}s."
                        ),
                        "rate_limit": rl_result.to_dict(),
                        "trial": trial_status.to_dict() if trial_status is not None else None,
                    },
                    headers=_rate_limit_headers(rl_result),
                )
                if user is None and is_new_trial and _auth_enabled():
                    _set_trial_cookie(resp, trial_id, request)
                return resp

        event_uid = uid if _auth_enabled() else None
        active_hub.publish(
            {
                "type": "transcript",
                "role": "user",
                "text": message,
                "user_id": event_uid,
                "is_final": True,
            }
        )

        handler: ChatHandler | None = application.state.chat_handler
        cached = False
        metadata: dict[str, Any] = {}
        already_published = False

        if handler is not None:
            raw_res = handler(uid, message)
            if inspect.isawaitable(raw_res):
                raw_res = await raw_res
            if isinstance(raw_res, dict):
                reply = str(raw_res.get("reply") or raw_res.get("text") or "")
                cached = bool(raw_res.get("cached", False))
                already_published = bool(raw_res.get("published", False))
                metadata = {
                    k: v
                    for k, v in raw_res.items()
                    if k not in {"reply", "text", "cached", "published"}
                }
            else:
                reply = str(raw_res)
        else:
            reply, cached, metadata = _fallback_memory_chat(
                user_id=uid,
                message=message,
                memory_manager=application.state.memory_manager,
                response_cache=application.state.response_cache,
            )

        if reply and not already_published:
            active_hub.publish(
                {
                    "type": "transcript",
                    "role": "assistant",
                    "text": reply,
                    "user_id": event_uid,
                    "is_final": True,
                }
            )

        headers = _rate_limit_headers(rl_result) if rl_result is not None else {}
        resp = JSONResponse(
            status_code=200,
            content={
                "reply": reply,
                "cached": cached,
                "metadata": metadata,
                "trial": trial_status.to_dict() if trial_status is not None else None,
                "rate_limit": rl_result.to_dict() if rl_result is not None else None,
            },
            headers=headers,
        )
        if user is None and is_new_trial and _auth_enabled():
            _set_trial_cookie(resp, trial_id, request)
        return resp

    @application.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        svc: AuthService | None = application.state.auth_service
        ws_user_id: str | None = None
        if svc is not None:
            token = _extract_session_token(
                websocket.cookies,
                websocket.headers,
                websocket.query_params,
            )
            user = svc.get_user_by_session(token) if token else None
            if user is not None:
                ws_user_id = user.id
            else:
                trial_id = (websocket.cookies.get(TRIAL_COOKIE_NAME) or "").strip()
                if trial_id:
                    ws_user_id = _ensure_guest_user_id(trial_id)

        await websocket.accept()
        loop = asyncio.get_running_loop()
        active_hub.register_client(websocket, loop, user_id=ws_user_id)
        try:
            if websocket.query_params.get("snapshot") in {"1", "true", "yes"}:
                await websocket.send_json(
                    {"type": "snapshot", "state": active_hub.get_state(user_id=ws_user_id)}
                )

            while True:
                data = await websocket.receive_json()
                if isinstance(data, dict):
                    msg_type = str(data.get("type", "")).lower()
                    if msg_type == "ping":
                        await websocket.send_json({"type": "pong", "timestamp": _utc_now_iso()})
                    elif msg_type == "get_state":
                        await websocket.send_json(
                            {
                                "type": "snapshot",
                                "state": active_hub.get_state(user_id=ws_user_id),
                            }
                        )
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            active_hub.unregister_client(websocket)

    return application


hub = DashboardHub()
app = create_app(hub)


def _resolve_target_app(
    *,
    hub_instance: DashboardHub | None = None,
    app_instance: FastAPI | None = None,
    db: AssistantDatabase | None = None,
    auth_service: AuthService | None = None,
    rate_limiter: RateLimiter | None = None,
    auth_rate_limiter: RateLimiter | None = None,
    response_cache: ResponseCache | None = None,
    memory_manager: UserMemoryManager | None = None,
    trial_tracker: TrialTracker | None = None,
    chat_handler: ChatHandler | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    if app_instance is not None:
        return app_instance
    has_services = any(
        item is not None
        for item in (
            db,
            auth_service,
            rate_limiter,
            auth_rate_limiter,
            response_cache,
            memory_manager,
            trial_tracker,
            chat_handler,
            settings,
        )
    )
    if not has_services and (hub_instance is None or hub_instance is hub):
        return app
    return create_app(
        hub_instance,
        db=db,
        auth_service=auth_service,
        rate_limiter=rate_limiter,
        auth_rate_limiter=auth_rate_limiter,
        response_cache=response_cache,
        memory_manager=memory_manager,
        trial_tracker=trial_tracker,
        chat_handler=chat_handler,
        settings=settings,
    )


def _resolve_proxy_headers(settings: Settings | None, proxy_headers: bool | None) -> bool:
    if proxy_headers is not None:
        return bool(proxy_headers)
    if settings is not None:
        return bool(settings.trust_proxy_headers)
    return True


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    hub_instance: DashboardHub | None = None,
    *,
    proxy_headers: bool | None = None,
    **kwargs: Any,
) -> None:
    """Run the dashboard server synchronously (blocking)."""
    settings = kwargs.get("settings")
    target_app = _resolve_target_app(hub_instance=hub_instance, **kwargs)
    uvicorn.run(
        target_app,
        host=host,
        port=port,
        log_level="warning",
        proxy_headers=_resolve_proxy_headers(settings, proxy_headers),
        forwarded_allow_ips="127.0.0.1,::1",
    )


def start_server_thread(
    host: str = "127.0.0.1",
    port: int = 8765,
    hub_instance: DashboardHub | None = None,
    *,
    proxy_headers: bool | None = None,
    **kwargs: Any,
) -> tuple[uvicorn.Server, threading.Thread]:
    """Start the dashboard server in a daemon thread and return (server, thread)."""
    settings = kwargs.get("settings")
    target_app = _resolve_target_app(hub_instance=hub_instance, **kwargs)
    config = uvicorn.Config(
        target_app,
        host=host,
        port=port,
        log_level="warning",
        proxy_headers=_resolve_proxy_headers(settings, proxy_headers),
        forwarded_allow_ips="127.0.0.1,::1",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="dashboard-uvicorn", daemon=True)
    thread.start()
    return server, thread
