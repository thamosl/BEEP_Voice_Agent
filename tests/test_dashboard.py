"""Tests for the VOXIS AI dashboard UI, trial mode, verified auth, Google OAuth, and WebSockets."""

from __future__ import annotations

import threading
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient

from assistant.config import Settings
from assistant.dashboard.server import DashboardHub, create_app
from assistant.memory.cache import ResponseCache
from assistant.memory.user_memory import UserMemoryManager
from assistant.storage.auth import AuthService
from assistant.storage.database import AssistantDatabase
from assistant.storage.rate_limit import RateLimiter
from assistant.storage.trial import TrialTracker


def _make_client() -> tuple[DashboardHub, TestClient]:
    hub = DashboardHub(max_transcripts=5, max_tool_calls=5, max_latencies=5)
    app = create_app(hub)
    return hub, TestClient(app)


def _make_configured_client(
    tmp_path: Path,
    *,
    trial_limit: int = 10,
    max_requests: int = 30,
    auth_max_requests: int = 20,
    chat_handler=None,
    google_client_id: str = "test-google-client-id",
    google_client_secret: str = "test-google-client-secret",
    google_transport: httpx.AsyncBaseTransport | None = None,
    public_base_url: str = "",
    trust_proxy_headers: bool = True,
    hide_dev_verification_code: bool = False,
) -> tuple[DashboardHub, AssistantDatabase, TestClient]:
    db = AssistantDatabase(tmp_path / "dashboard_test.db")
    db.initialize()
    hub = DashboardHub(max_transcripts=20, max_tool_calls=20, max_latencies=20)
    settings = Settings(
        _env_file=None,
        assistant_db_path=str(tmp_path / "dashboard_test.db"),
        trial_query_limit=trial_limit,
        rate_limit_requests=max_requests,
        auth_rate_limit_requests=auth_max_requests,
        google_oauth_client_id=google_client_id,
        google_oauth_client_secret=google_client_secret,
        public_base_url=public_base_url,
        trust_proxy_headers=trust_proxy_headers,
        hide_dev_verification_code=hide_dev_verification_code,
    )
    app = create_app(
        hub,
        db=db,
        auth_service=AuthService(db, session_ttl_hours=24),
        rate_limiter=RateLimiter(db, max_requests=max_requests, window_secs=60),
        auth_rate_limiter=RateLimiter(db, max_requests=auth_max_requests, window_secs=60),
        response_cache=ResponseCache(db, ttl_secs=300, max_items=64),
        memory_manager=UserMemoryManager(db),
        trial_tracker=TrialTracker(db, max_queries=trial_limit),
        chat_handler=chat_handler,
        settings=settings,
        google_http_transport=google_transport,
    )
    return hub, db, TestClient(app)


def test_root_serves_beep_html_without_memory_or_preferences_ui() -> None:
    _, client = _make_client()
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]

    html = response.text
    assert "BEEP AI // Personal Assistant" in html
    assert "Sign in to BEEP AI" in html
    assert "wave-svg" in html
    assert "disc-bars" in html
    assert "Continue with Google" in html
    assert "Free Trial" in html
    assert "Live Activity" in html
    assert "System Telemetry" in html
    assert "AWAITING_CONFIRM" in html
    assert "App Ready" in html
    assert "QR Link Needed" in html
    assert "/ws" in html

    # Ensure old branding, inside-disc greeting/name text, and Memory/Preferences UI strings are absent
    for forbidden in (
        "VOXIS",
        "Voxis",
        "HOW CAN I HELP YOU",
        "My Memory",
        "Preferences",
        "Recent History",
        "Memory Context",
        "/api/memories",
        "/api/preferences",
    ):
        assert forbidden not in html


def test_api_state_initial_shape_and_capabilities() -> None:
    hub, client = _make_client()
    hub.set_capabilities(
        {
            "os_browser": "Connected",
            "google_workspace": "Connected",
            "whatsapp": {
                "status": "app_ready",
                "detail": "App open works; link QR bridge for chat read/send",
            },
        }
    )

    response = client.get("/api/state")
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "idle"
    assert data["auth_enabled"] is False
    assert data["transcripts"] == []
    assert data["tool_calls"] == []
    assert data["pending_hitl"] is None
    assert data["latencies"] == []
    assert len(data["capabilities"]) == 4
    wa_cap = next(c for c in data["capabilities"] if c["id"] == "whatsapp")
    assert wa_cap["status"] == "App Ready"
    assert "QR" in wa_cap["detail"]


def test_hub_transcript_and_history_cap() -> None:
    hub, client = _make_client()
    original = {"type": "transcript", "id": "t1", "role": "user", "text": "he", "is_final": False}
    hub.publish(original)
    assert "seq" not in original

    hub.publish({"type": "transcript", "id": "t1", "role": "user", "text": "hello", "is_final": True})
    hub.publish({"type": "transcript", "role": "assistant", "text": "Hi there!"})

    state = client.get("/api/state").json()
    assert len(state["transcripts"]) == 2
    assert state["transcripts"][0]["text"] == "hello"
    assert state["transcripts"][1]["role"] == "assistant"

    for idx in range(6):
        hub.publish({"type": "transcript", "role": "user", "text": f"msg-{idx}"})
    state = client.get("/api/state").json()
    assert [item["text"] for item in state["transcripts"]] == [
        "msg-1",
        "msg-2",
        "msg-3",
        "msg-4",
        "msg-5",
    ]


def test_hub_tool_calls_and_hitl_lifecycle() -> None:
    hub, client = _make_client()

    hub.publish(
        {
            "type": "tool_call",
            "call_id": "call-1",
            "tool_name": "send_message",
            "server": "whatsapp",
            "status": "RUNNING",
            "args": {"recipient": "Alice", "message": "On my way"},
        }
    )
    hub.publish(
        {
            "type": "tool_call",
            "call_id": "call-1",
            "tool_name": "send_message",
            "status": "awaiting_confirm",
            "args": {"recipient": "Alice", "message": "On my way"},
            "summary": "Send WhatsApp message to Alice",
        }
    )

    state = client.get("/api/state").json()
    assert state["tool_calls"][0]["status"] == "AWAITING_CONFIRM"
    assert state["pending_hitl"]["tool_name"] == "send_message"

    hub.publish({"type": "hitl_cancelled", "action_id": "call-1", "reason": "User cancelled"})
    state = client.get("/api/state").json()
    assert state["pending_hitl"] is None
    assert state["tool_calls"][0]["status"] == "ERROR"


def test_websocket_broadcast_in_trial_and_auth_modes(tmp_path: Path) -> None:
    hub, db, client = _make_configured_client(tmp_path)
    try:
        # Guest trial mode can load /api/state and connect to /ws immediately
        state_resp = client.get("/api/state")
        assert state_resp.status_code == 200
        assert state_resp.json()["authenticated"] is False
        assert state_resp.json()["trial"]["remaining"] == 10

        with client.websocket_connect("/ws") as ws:
            errors: list[Exception] = []

            def worker() -> None:
                try:
                    hub.publish({"type": "transcript", "role": "user", "text": "Open calendar"})
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            thread = threading.Thread(target=worker)
            thread.start()
            thread.join(timeout=5)
            assert not errors

            msg = ws.receive_json()
            assert msg["type"] == "transcript"
            assert msg["text"] == "Open calendar"

            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "pong"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_hub_apublish_updates_state() -> None:
    hub = DashboardHub()
    evt = await hub.apublish(
        {"type": "latency", "stt_ms": 95, "llm_ms": 210, "tool_ms": 0, "tts_ms": 115}
    )
    assert evt["total_ms"] == 420.0
    state = hub.get_state()
    assert state["latency_summary"]["count"] == 1
    assert state["latency_summary"]["latest"]["total_ms"] == 420.0


def test_guest_trial_limit_triggers_402_after_10_queries(tmp_path: Path) -> None:
    _, db, client = _make_configured_client(tmp_path, trial_limit=10, max_requests=50)
    try:
        me = client.get("/api/auth/me")
        assert me.status_code == 200
        assert me.json()["authenticated"] is False
        assert me.json()["trial"]["remaining"] == 10

        for idx in range(1, 11):
            resp = client.post("/api/chat", json={"message": f"Question {idx}"})
            assert resp.status_code == 200
            assert resp.json()["trial"]["used"] == idx
            assert resp.json()["trial"]["remaining"] == 10 - idx

        blocked = client.post("/api/chat", json={"message": "Question 11"})
        assert blocked.status_code == 402
        body = blocked.json()
        assert body["code"] == "TRIAL_LIMIT_REACHED"
        assert body["trial"]["exhausted"] is True
        assert body["trial"]["remaining"] == 0
    finally:
        db.close()


def test_email_verification_registration_and_login_flow(tmp_path: Path) -> None:
    hub, db, client = _make_configured_client(tmp_path, trial_limit=2, max_requests=30, auth_max_requests=20)
    try:
        # Exhaust guest trial first
        assert client.post("/api/chat", json={"message": "q1"}).status_code == 200
        assert client.post("/api/chat", json={"message": "q2"}).status_code == 200
        assert client.post("/api/chat", json={"message": "q3"}).status_code == 402

        # Register creates unverified user & returns 6-digit dev code when SMTP unconfigured
        reg = client.post(
            "/api/auth/register",
            json={
                "email": "Alice@gmail.com",
                "password": "Password123!",
                "display_name": "Alice",
            },
        )
        assert reg.status_code == 201
        reg_data = reg.json()
        assert reg_data["verification_required"] is True
        assert reg_data["email_sent"] is False
        code1 = reg_data["dev_verification_code"]
        assert len(code1) == 6

        # Unverified password login returns 403 EMAIL_NOT_VERIFIED
        unverified_login = client.post(
            "/api/auth/login",
            json={"email": "alice@gmail.com", "password": "Password123!"},
        )
        assert unverified_login.status_code == 403
        assert unverified_login.json()["code"] == "EMAIL_NOT_VERIFIED"

        # Resend code issues a fresh code
        resend = client.post("/api/auth/resend-verification", json={"email": "alice@gmail.com"})
        assert resend.status_code == 200
        code2 = resend.json()["dev_verification_code"]
        assert len(code2) == 6

        # Wrong verification code fails
        bad_verify = client.post(
            "/api/auth/verify-email",
            json={"email": "alice@gmail.com", "code": "000000" if code2 != "000000" else "999999"},
        )
        assert bad_verify.status_code == 400

        # Valid code verifies and signs in user
        ok_verify = client.post(
            "/api/auth/verify-email",
            json={"email": "alice@gmail.com", "code": code2},
        )
        assert ok_verify.status_code == 200
        user_id = ok_verify.json()["user"]["id"]
        assert ok_verify.json()["user"]["email_verified"] is True
        assert hub.active_user_id == user_id

        # Signed-in user can chat beyond the exhausted guest trial limit
        authed_chat = client.post("/api/chat", json={"message": "Remember that my favorite tea is masala chai"})
        assert authed_chat.status_code == 200

        # Silent backend memory + cache work without UI exposure
        recall = client.post("/api/chat", json={"message": "What is my favorite tea?"})
        assert recall.status_code == 200
        assert "masala chai" in recall.json()["reply"].lower()

        # Logout & verified login
        assert client.post("/api/auth/logout").status_code == 200
        assert hub.active_user_id is None
        good_login = client.post(
            "/api/auth/login",
            json={"email": "alice@gmail.com", "password": "Password123!"},
        )
        assert good_login.status_code == 200
        assert hub.active_user_id == user_id
    finally:
        db.close()


def test_google_oauth_login_and_callback_mocked(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://oauth2.googleapis.com/token":
            return httpx.Response(200, json={"access_token": "mock-access-token"})
        if str(request.url) == "https://openidconnect.googleapis.com/v1/userinfo":
            assert request.headers.get("Authorization") == "Bearer mock-access-token"
            return httpx.Response(
                200,
                json={"email": "google.user@gmail.com", "name": "Google User"},
            )
        return httpx.Response(404)

    hub, db, client = _make_configured_client(
        tmp_path,
        google_transport=httpx.MockTransport(handler),
    )
    try:
        login_resp = client.get("/api/auth/google/login", follow_redirects=False)
        assert login_resp.status_code == 302
        location = login_resp.headers["location"]
        parsed = urlparse(location)
        qs = parse_qs(parsed.query)
        assert parsed.netloc == "accounts.google.com"
        assert qs["client_id"] == ["test-google-client-id"]
        assert qs["scope"] == ["openid email profile"]
        oauth_state = qs["state"][0]

        # Mismatched CSRF state rejected
        bad_cb = client.get(
            "/api/auth/google/callback",
            params={"code": "auth-code-123", "state": "wrong-state"},
            follow_redirects=False,
        )
        assert bad_cb.status_code == 400

        # Valid callback exchanges token, upserts verified Google user, and logs in
        ok_cb = client.get(
            "/api/auth/google/callback",
            params={"code": "auth-code-123", "state": oauth_state},
            follow_redirects=False,
        )
        assert ok_cb.status_code == 302
        assert ok_cb.headers["location"] == "/"

        me = client.get("/api/auth/me").json()
        assert me["authenticated"] is True
        assert me["user"]["email"] == "google.user@gmail.com"
        assert me["user"]["email_verified"] is True
        assert me["user"]["auth_provider"] == "google"
        assert hub.active_user_id == me["user"]["id"]
    finally:
        db.close()


def test_chat_and_auth_rate_limiting(tmp_path: Path) -> None:
    _, db, client = _make_configured_client(
        tmp_path,
        trial_limit=20,
        max_requests=2,
        auth_max_requests=2,
    )
    try:
        assert client.post("/api/chat", json={"message": "one"}).status_code == 200
        assert client.post("/api/chat", json={"message": "two"}).status_code == 200
        rl_chat = client.post("/api/chat", json={"message": "three"})
        assert rl_chat.status_code == 429
        assert "Retry-After" in rl_chat.headers

        client.post("/api/auth/login", json={"email": "x@gmail.com", "password": "Password123!"})
        client.post("/api/auth/login", json={"email": "x@gmail.com", "password": "Password123!"})
        rl_auth = client.post("/api/auth/login", json={"email": "x@gmail.com", "password": "Password123!"})
        assert rl_auth.status_code == 429
    finally:
        db.close()


def test_proxy_forwarded_ip_rate_limit_isolation(tmp_path: Path) -> None:
    _, db, client = _make_configured_client(
        tmp_path,
        trial_limit=20,
        max_requests=20,
        auth_max_requests=2,
        trust_proxy_headers=True,
    )
    try:
        # Two different tunneled clients via CF-Connecting-IP / X-Forwarded-For get separate buckets
        for _ in range(2):
            r1 = client.post(
                "/api/auth/login",
                json={"email": "a@gmail.com", "password": "Password123!"},
                headers={"CF-Connecting-IP": "203.0.113.10"},
            )
            assert r1.status_code == 401
        blocked_a = client.post(
            "/api/auth/login",
            json={"email": "a@gmail.com", "password": "Password123!"},
            headers={"CF-Connecting-IP": "203.0.113.10"},
        )
        assert blocked_a.status_code == 429

        # Different client IP via X-Forwarded-For is NOT blocked
        other_ip = client.post(
            "/api/auth/login",
            json={"email": "b@gmail.com", "password": "Password123!"},
            headers={"X-Forwarded-For": "198.51.100.77, 127.0.0.1"},
        )
        assert other_ip.status_code == 401
    finally:
        db.close()


def test_https_proxy_cookies_and_public_base_url_google_redirect_uri(tmp_path: Path) -> None:
    captured_redirect_uris: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://oauth2.googleapis.com/token":
            body = parse_qs(request.content.decode("utf-8"))
            captured_redirect_uris.extend(body.get("redirect_uri", []))
            return httpx.Response(200, json={"access_token": "tok"})
        if str(request.url) == "https://openidconnect.googleapis.com/v1/userinfo":
            return httpx.Response(200, json={"email": "tunnel.user@gmail.com", "name": "Tunnel User"})
        return httpx.Response(404)

    # 1) Local HTTP does NOT set Secure cookie flag
    _, db_local, local_client = _make_configured_client(tmp_path / "local")
    try:
        local_me = local_client.get("/api/auth/me")
        assert local_me.status_code == 200
        local_cookie = local_me.headers.get("set-cookie", "")
        assert "assistant_trial=" in local_cookie
        assert "; Secure" not in local_cookie
    finally:
        db_local.close()

    # 2) PUBLIC_BASE_URL + X-Forwarded-Proto: https sets Secure cookies & uses public callback URL
    (tmp_path / "tunnel").mkdir(parents=True, exist_ok=True)
    _, db_tunnel, _ = _make_configured_client(
        tmp_path / "tunnel",
        public_base_url="https://beep.example.com",
        trust_proxy_headers=True,
        google_transport=httpx.MockTransport(handler),
    )
    # Use HTTPS base_url so httpx cookie jar sends Secure cookies across redirects
    tunnel_app = create_app(
        DashboardHub(),
        db=db_tunnel,
        settings=Settings(
            _env_file=None,
            assistant_db_path=str(tmp_path / "tunnel" / "dashboard_test.db"),
            google_oauth_client_id="test-google-client-id",
            google_oauth_client_secret="test-google-client-secret",
            public_base_url="https://beep.example.com",
            trust_proxy_headers=True,
        ),
        google_http_transport=httpx.MockTransport(handler),
    )
    tunnel_client = TestClient(tunnel_app, base_url="https://beep.example.com")
    try:
        me = tunnel_client.get("/api/auth/me", headers={"X-Forwarded-Proto": "https"})
        assert "Secure" in me.headers.get("set-cookie", "")

        login_resp = tunnel_client.get(
            "/api/auth/google/login",
            headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "beep.example.com"},
            follow_redirects=False,
        )
        assert login_resp.status_code == 302
        qs = parse_qs(urlparse(login_resp.headers["location"]).query)
        assert qs["redirect_uri"] == ["https://beep.example.com/api/auth/google/callback"]
        assert "Secure" in login_resp.headers.get("set-cookie", "")

        cb_resp = tunnel_client.get(
            "/api/auth/google/callback",
            params={"code": "c1", "state": qs["state"][0]},
            headers={"X-Forwarded-Proto": "https"},
            follow_redirects=False,
        )
        assert cb_resp.status_code == 302
        assert captured_redirect_uris == ["https://beep.example.com/api/auth/google/callback"]
        set_cookies = cb_resp.headers.get_list("set-cookie")
        assert any("assistant_session=" in c and "Secure" in c for c in set_cookies)
    finally:
        db_tunnel.close()

    # 3) Proxy headers fallback (X-Forwarded-Proto + X-Forwarded-Host) when PUBLIC_BASE_URL is empty
    (tmp_path / "fwd").mkdir(parents=True, exist_ok=True)
    _, db_fwd, fwd_client = _make_configured_client(
        tmp_path / "fwd",
        public_base_url="",
        trust_proxy_headers=True,
    )
    try:
        fwd_login = fwd_client.get(
            "/api/auth/google/login",
            headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "random.trycloudflare.com"},
            follow_redirects=False,
        )
        assert fwd_login.status_code == 302
        fwd_qs = parse_qs(urlparse(fwd_login.headers["location"]).query)
        assert fwd_qs["redirect_uri"] == ["https://random.trycloudflare.com/api/auth/google/callback"]
        assert "Secure" in fwd_login.headers.get("set-cookie", "")
    finally:
        db_fwd.close()


def test_hide_dev_verification_code_suppresses_otp_in_responses(tmp_path: Path) -> None:
    _, db, client = _make_configured_client(
        tmp_path,
        hide_dev_verification_code=True,
        auth_max_requests=20,
    )
    try:
        reg = client.post(
            "/api/auth/register",
            json={"email": "hidden@gmail.com", "password": "Password123!", "display_name": "Hidden"},
        )
        assert reg.status_code == 201
        assert "dev_verification_code" not in reg.json()

        resend = client.post("/api/auth/resend-verification", json={"email": "hidden@gmail.com"})
        assert resend.status_code == 200
        assert "dev_verification_code" not in resend.json()

        unverified = client.post(
            "/api/auth/login",
            json={"email": "hidden@gmail.com", "password": "Password123!"},
        )
        assert unverified.status_code == 403
        assert unverified.json()["code"] == "EMAIL_NOT_VERIFIED"
        assert "dev_verification_code" not in unverified.json()
    finally:
        db.close()
