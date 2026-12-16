"""Thread-safe SQLite store with WAL mode for users, sessions, rate limits, memory, and cache."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    created_at REAL NOT NULL,
    last_login_at REAL,
    is_active INTEGER NOT NULL DEFAULT 1,
    email_verified INTEGER NOT NULL DEFAULT 0,
    auth_provider TEXT NOT NULL DEFAULT 'password'
);

CREATE TABLE IF NOT EXISTS email_verifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL,
    code_hash TEXT NOT NULL,
    expires_at REAL NOT NULL,
    used INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS trial_usage (
    trial_id TEXT PRIMARY KEY,
    query_count INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS rate_limit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rate_key TEXT NOT NULL,
    ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS user_preferences (
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    pref_key TEXT NOT NULL,
    pref_value TEXT NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(user_id, pref_key)
);

CREATE TABLE IF NOT EXISTS user_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    category TEXT NOT NULL DEFAULT 'personal_data',
    summary TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'explicit',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS conversation_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    turn_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS response_cache (
    cache_key TEXT NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    query_norm TEXT NOT NULL,
    response_text TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    hit_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    UNIQUE(user_id, cache_key)
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions(expires_at);
CREATE INDEX IF NOT EXISTS idx_email_verifications_email
    ON email_verifications(email, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_rate_limit_key_ts ON rate_limit_events(rate_key, ts);
CREATE INDEX IF NOT EXISTS idx_user_memories_user_updated
    ON user_memories(user_id, updated_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_conversation_history_user_id
    ON conversation_history(user_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_response_cache_user_expires
    ON response_cache(user_id, expires_at);
"""


class AssistantDatabase:
    """Thread-safe SQLite database wrapper configured with WAL mode and foreign keys."""

    def __init__(self, db_path: str | Path = "data/assistant.db") -> None:
        self._is_memory = str(db_path) == ":memory:" or str(db_path).startswith("file::memory:")
        self.db_path: str | Path = str(db_path) if self._is_memory else Path(db_path)
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=15.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._closed = False
        self.initialize()

    def initialize(self) -> None:
        """Apply SQLite pragmas (WAL, foreign keys, busy timeout) and create schema."""
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA busy_timeout = 5000;")
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode = WAL;")
                self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_users_table()

    def _migrate_users_table(self) -> None:
        """Safely add new columns to an existing `users` table if missing."""
        columns = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(users);").fetchall()
        }
        if "email_verified" not in columns:
            self._conn.execute(
                "ALTER TABLE users ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 0;"
            )
        if "auth_provider" not in columns:
            self._conn.execute(
                "ALTER TABLE users ADD COLUMN auth_provider TEXT NOT NULL DEFAULT 'password';"
            )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire the DB lock and execute statements atomically inside a transaction."""
        with self._lock:
            self._ensure_open()
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
            else:
                self._conn.execute("COMMIT;")

    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        """Execute a single SQL statement thread-safely."""
        with self._lock:
            self._ensure_open()
            return self._conn.execute(sql, params)

    def executemany(self, sql: str, seq_of_params: Sequence[Sequence[Any]]) -> sqlite3.Cursor:
        """Execute a SQL statement against multiple parameter sequences inside a transaction."""
        with self.transaction() as conn:
            return conn.executemany(sql, seq_of_params)

    def fetchone(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        """Fetch a single row thread-safely."""
        with self._lock:
            self._ensure_open()
            cursor = self._conn.execute(sql, params)
            return cursor.fetchone()

    def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        """Fetch all matching rows thread-safely."""
        with self._lock:
            self._ensure_open()
            cursor = self._conn.execute(sql, params)
            return cursor.fetchall()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("AssistantDatabase connection is closed.")

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> AssistantDatabase:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
