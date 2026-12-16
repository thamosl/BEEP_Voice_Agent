"""Unit tests for AssistantDatabase, AuthService, and RateLimiter."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from assistant.storage import (
    AssistantDatabase,
    AuthService,
    DuplicateUserError,
    EmailNotVerifiedError,
    InvalidCredentialsError,
    InvalidEmailError,
    InvalidVerificationCodeError,
    RateLimiter,
    TrialTracker,
    WeakPasswordError,
    send_verification_email,
)


@pytest.fixture()
def db(tmp_path: Path) -> AssistantDatabase:
    database = AssistantDatabase(tmp_path / "nested" / "assistant.db")
    yield database
    database.close()


def test_database_initializes_wal_and_all_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "assistant.db"
    with AssistantDatabase(db_path) as db:
        assert db_path.exists()
        mode_row = db.fetchone("PRAGMA journal_mode;")
        assert mode_row is not None
        assert str(mode_row[0]).lower() == "wal"

        fk_row = db.fetchone("PRAGMA foreign_keys;")
        assert fk_row is not None
        assert int(fk_row[0]) == 1

        tables = {
            str(r["name"])
            for r in db.fetchall("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        assert {
            "users",
            "sessions",
            "rate_limit_events",
            "email_verifications",
            "trial_usage",
            "user_preferences",
            "user_memories",
            "conversation_history",
            "response_cache",
        }.issubset(tables)


def test_database_migrates_legacy_users_table(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE users (
            id TEXT PRIMARY KEY,
            email TEXT NOT NULL UNIQUE,
            display_name TEXT NOT NULL DEFAULT '',
            password_hash TEXT NOT NULL,
            created_at REAL NOT NULL,
            last_login_at REAL,
            is_active INTEGER NOT NULL DEFAULT 1
        );
        INSERT INTO users (id, email, display_name, password_hash, created_at, is_active)
        VALUES ('legacy-1', 'old@gmail.com', 'Old User', 'hash', 100.0, 1);
        """
    )
    conn.commit()
    conn.close()

    with AssistantDatabase(db_path) as migrated:
        cols = {
            str(r["name"]) for r in migrated.fetchall("PRAGMA table_info(users);")
        }
        assert "email_verified" in cols
        assert "auth_provider" in cols
        row = migrated.fetchone(
            "SELECT email_verified, auth_provider FROM users WHERE id = 'legacy-1'"
        )
        assert row is not None
        assert int(row["email_verified"]) == 0
        assert str(row["auth_provider"]) == "password"


def test_database_transaction_rollback_and_thread_safety(db: AssistantDatabase) -> None:
    auth = AuthService(db)
    with pytest.raises(RuntimeError):
        with db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO users (id, email, display_name, password_hash, created_at, is_active)
                VALUES ('u1', 'rollback@gmail.com', 'Roll', 'hash', 1.0, 1)
                """
            )
            raise RuntimeError("boom")
    assert auth.get_user_by_email("rollback@gmail.com") is None

    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            auth.register_user(f"user{idx}@gmail.com", "password123", display_name=f"User {idx}")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    rows = db.fetchall("SELECT COUNT(*) AS cnt FROM users")
    assert int(rows[0]["cnt"]) == 12


def test_auth_register_gmail_validation_and_password_hashing(db: AssistantDatabase) -> None:
    auth = AuthService(db)

    user = auth.register_user("  Alice.Bob+work@Gmail.com ", "SuperSecret1!", display_name="Alice")
    assert user.email == "alice.bob+work@gmail.com"
    assert user.display_name == "Alice"
    assert user.is_active is True
    assert "password_hash" not in user.to_dict()

    user2 = auth.register_user("bob@googlemail.com", "SuperSecret1!")
    assert user2.email == "bob@googlemail.com"

    row1 = db.fetchone("SELECT password_hash FROM users WHERE id = ?", (user.id,))
    row2 = db.fetchone("SELECT password_hash FROM users WHERE id = ?", (user2.id,))
    assert row1 is not None and row2 is not None
    assert str(row1["password_hash"]).startswith("pbkdf2_sha256$")
    # Distinct salts mean identical passwords still produce distinct hashes.
    assert row1["password_hash"] != row2["password_hash"]

    with pytest.raises(DuplicateUserError):
        auth.register_user("alice.bob+work@gmail.com", "AnotherPass1!")

    for bad_email in (
        "",
        "notanemail",
        "@gmail.com",
        "alice@.com",
        ".alice@gmail.com",
        "alice.@gmail.com",
        "a..b@gmail.com",
        "alice_invalid!@gmail.com",
    ):
        with pytest.raises(InvalidEmailError):
            auth.register_user(bad_email, "ValidPass123")

    for bad_pw in ("", "short", "1234567", "        "):
        with pytest.raises(WeakPasswordError):
            auth.register_user("valid@gmail.com", bad_pw)


def test_auth_login_session_expiry_logout_and_ensure_user(db: AssistantDatabase) -> None:
    auth = AuthService(db, session_ttl_hours=1)
    registered = auth.register_user("jane@gmail.com", "MyPassword99", display_name="Jane")

    with pytest.raises(InvalidCredentialsError):
        auth.authenticate_user("jane@gmail.com", "WrongPassword")
    with pytest.raises(InvalidCredentialsError):
        auth.authenticate_user("nobody@gmail.com", "MyPassword99")

    logged_in, token = auth.authenticate_user("JANE@gmail.com", "MyPassword99")
    assert logged_in.id == registered.id
    assert logged_in.last_login_at is not None
    assert len(token) >= 32

    resolved = auth.get_user_by_session(token)
    assert resolved is not None
    assert resolved.id == registered.id
    assert auth.get_user_by_session("missing-token") is None

    # Force-expire session and verify cleanup.
    db.execute("UPDATE sessions SET expires_at = ? WHERE token = ?", (time.time() - 10, token))
    assert auth.get_user_by_session(token) is None

    # Fresh login and explicit logout.
    _, token2 = auth.authenticate_user("jane@gmail.com", "MyPassword99")
    assert auth.get_user_by_session(token2) is not None
    assert auth.logout_session(token2) is True
    assert auth.logout_session(token2) is False
    assert auth.get_user_by_session(token2) is None

    # ensure_user is idempotent.
    ensured_1 = auth.ensure_user("voice@assistant.local", display_name="Voice")
    ensured_2 = auth.ensure_user("voice@assistant.local", display_name="Voice")
    assert ensured_1.id == ensured_2.id


def test_rate_limiter_sliding_window_and_isolation(db: AssistantDatabase) -> None:
    limiter = RateLimiter(db, max_requests=3, window_secs=60)
    t0 = 1_000_000.0

    r1 = limiter.check("user:u1", now=t0)
    r2 = limiter.check("user:u1", now=t0 + 10)
    r3 = limiter.check("user:u1", now=t0 + 20)
    assert (r1.allowed, r1.remaining) == (True, 2)
    assert (r2.allowed, r2.remaining) == (True, 1)
    assert (r3.allowed, r3.remaining) == (True, 0)

    # Peek should not consume or alter count.
    peeked = limiter.peek("user:u1", now=t0 + 21)
    assert peeked.allowed is False
    assert peeked.remaining == 0

    blocked = limiter.check("user:u1", now=t0 + 25)
    assert blocked.allowed is False
    assert blocked.remaining == 0
    assert blocked.retry_after_secs == pytest.approx(35.0)

    # Another key has its own independent quota.
    other = limiter.check("user:u2", now=t0 + 25)
    assert other.allowed is True
    assert other.remaining == 2

    # Once oldest event (t0) ages past 60s window, exactly one slot opens.
    reopened = limiter.check("user:u1", now=t0 + 60.1)
    assert reopened.allowed is True
    assert reopened.remaining == 0

    # Reset clears remaining events.
    limiter.reset("user:u1")
    after_reset = limiter.peek("user:u1", now=t0 + 61.0)
    assert after_reset.allowed is True
    assert after_reset.remaining == 3


def test_rate_limiter_concurrent_checks(db: AssistantDatabase) -> None:
    limiter = RateLimiter(db, max_requests=5, window_secs=60)
    results: list[bool] = []
    lock = threading.Lock()

    def hit() -> None:
        res = limiter.check("ip:127.0.0.1", now=5_000.0)
        with lock:
            results.append(res.allowed)

    threads = [threading.Thread(target=hit) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(1 for allowed in results if allowed) == 5
    assert sum(1 for allowed in results if not allowed) == 7


def test_email_verification_otp_lifecycle_and_resend(db: AssistantDatabase) -> None:
    auth = AuthService(db)
    t0 = 3_000_000.0

    user, code1 = auth.register_with_verification(
        "verify.me@gmail.com",
        "StrongPass1!",
        display_name="Verify User",
    )
    assert user.email_verified is False
    assert user.auth_provider == "password"
    assert len(code1) == 6 and code1.isdigit()

    # Wrong password raises InvalidCredentialsError, right password raises EmailNotVerifiedError.
    with pytest.raises(InvalidCredentialsError):
        auth.authenticate_user("verify.me@gmail.com", "WrongPass1!")
    with pytest.raises(EmailNotVerifiedError):
        auth.authenticate_user("verify.me@gmail.com", "StrongPass1!")

    # Resending invalidates code1 and issues a fresh code2.
    code2 = auth.create_verification_code("verify.me@gmail.com", ttl_secs=900, now=t0)
    assert len(code2) == 6 and code2.isdigit()
    if code1 != code2:
        with pytest.raises(InvalidVerificationCodeError):
            auth.verify_email_code("verify.me@gmail.com", code1, now=t0 + 10)

    # Wrong code fails.
    with pytest.raises(InvalidVerificationCodeError):
        auth.verify_email_code("verify.me@gmail.com", "000000" if code2 != "000000" else "999999", now=t0 + 10)

    # Expired code fails.
    code3 = auth.create_verification_code("verify.me@gmail.com", ttl_secs=60, now=t0)
    with pytest.raises(InvalidVerificationCodeError):
        auth.verify_email_code("verify.me@gmail.com", code3, now=t0 + 61)

    # Fresh code succeeds and activates login + issues session token.
    code4 = auth.create_verification_code("verify.me@gmail.com", ttl_secs=900, now=t0 + 100)
    verified_user, token = auth.verify_email_code("verify.me@gmail.com", code4, now=t0 + 120)
    assert verified_user.email_verified is True
    assert auth.get_user_by_session(token) is not None

    # Code cannot be reused twice.
    with pytest.raises(InvalidVerificationCodeError):
        auth.verify_email_code("verify.me@gmail.com", code4, now=t0 + 125)

    # Password login now works.
    authed, token2 = auth.authenticate_user("verify.me@gmail.com", "StrongPass1!")
    assert authed.email_verified is True
    assert auth.get_user_by_session(token2) is not None


def test_google_user_upsert_and_upgrades_unverified_account(db: AssistantDatabase) -> None:
    auth = AuthService(db)

    # Brand new Google user.
    g_user, g_token = auth.authenticate_google_user("Google.User@gmail.com", "Google User")
    assert g_user.email == "google.user@gmail.com"
    assert g_user.email_verified is True
    assert g_user.auth_provider == "google"
    assert auth.get_user_by_session(g_token) is not None

    # Existing unverified password user gets verified & linked when signing in with Google.
    pw_user, _ = auth.register_with_verification("both@gmail.com", "Password123!", display_name="")
    assert pw_user.email_verified is False
    linked, linked_token = auth.authenticate_google_user("both@gmail.com", "Both Name")
    assert linked.id == pw_user.id
    assert linked.email_verified is True
    assert linked.auth_provider == "google"
    assert linked.display_name == "Both Name"
    assert auth.get_user_by_session(linked_token) is not None


def test_send_verification_email_fallback_and_smtp(monkeypatch: pytest.MonkeyPatch) -> None:
    # Unconfigured SMTP returns False cleanly.
    assert send_verification_email("user@gmail.com", "123456", SimpleNamespace(smtp_host="")) is False
    assert send_verification_email("user@gmail.com", "123456", None) is False

    sent_messages: list[object] = []
    calls: list[str] = []

    class FakeSMTP:
        def __init__(self, host: str, port: int, timeout: int = 10) -> None:
            calls.append(f"connect:{host}:{port}")

        def __enter__(self) -> FakeSMTP:
            return self

        def __exit__(self, *args) -> None:
            return None

        def ehlo(self) -> None:
            calls.append("ehlo")

        def has_extn(self, name: str) -> bool:
            return name == "starttls"

        def starttls(self) -> None:
            calls.append("starttls")

        def login(self, user: str, password: str) -> None:
            calls.append(f"login:{user}")

        def send_message(self, msg) -> None:
            sent_messages.append(msg)

    monkeypatch.setattr("assistant.storage.email_sender.smtplib.SMTP", FakeSMTP)
    settings = SimpleNamespace(
        smtp_host="smtp.example.com",
        smtp_port=587,
        smtp_user="mailer@example.com",
        smtp_password="app-password",
        smtp_from="noreply@example.com",
    )
    ok = send_verification_email("alice@gmail.com", "654321", settings)
    assert ok is True
    assert "connect:smtp.example.com:587" in calls
    assert "starttls" in calls
    assert "login:mailer@example.com" in calls
    assert len(sent_messages) == 1
    assert "654321" in sent_messages[0].get_content()


def test_trial_tracker_limit_isolation_and_concurrency(db: AssistantDatabase) -> None:
    tracker = TrialTracker(db, max_queries=10)

    initial = tracker.peek("trial-a")
    assert (initial.used, initial.limit, initial.remaining, initial.exhausted) == (0, 10, 10, False)

    for step in range(1, 11):
        allowed, status = tracker.consume("trial-a")
        assert allowed is True
        assert status.used == step
        assert status.remaining == 10 - step
        assert status.exhausted is (step == 10)

    # 11th query is blocked and exhausted stays True.
    allowed_11, status_11 = tracker.consume("trial-a")
    assert allowed_11 is False
    assert status_11.used == 10
    assert status_11.remaining == 0
    assert status_11.exhausted is True

    # Other trial IDs remain unaffected.
    allowed_b, status_b = tracker.consume("trial-b")
    assert allowed_b is True
    assert status_b.used == 1
    assert status_b.remaining == 9

    tracker.reset("trial-a")
    assert tracker.peek("trial-a").used == 0

    # Concurrent consumers cannot exceed max_queries.
    results: list[bool] = []
    lock = threading.Lock()

    def worker() -> None:
        ok, _ = tracker.consume("trial-concurrent")
        with lock:
            results.append(ok)

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(1 for ok in results if ok) == 10
    assert sum(1 for ok in results if not ok) == 6
