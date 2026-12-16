"""Sliding-window rate limiter backed by SQLite with an in-memory lock."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

from assistant.storage.database import AssistantDatabase


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    """Outcome of a rate-limit check."""

    allowed: bool
    limit: int
    remaining: int
    reset_secs: float
    retry_after_secs: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize result to a JSON-safe dictionary."""
        return {
            "allowed": self.allowed,
            "limit": self.limit,
            "remaining": self.remaining,
            "reset_secs": round(self.reset_secs, 3),
            "retry_after_secs": round(self.retry_after_secs, 3),
        }


class RateLimiter:
    """Thread-safe sliding-window rate limiter persisted in SQLite."""

    def __init__(
        self,
        db: AssistantDatabase,
        max_requests: int = 30,
        window_secs: int = 60,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive.")
        if window_secs <= 0:
            raise ValueError("window_secs must be positive.")
        self.db = db
        self.max_requests = int(max_requests)
        self.window_secs = float(window_secs)
        self._lock = threading.Lock()

    def check(
        self,
        rate_key: str,
        *,
        now: float | None = None,
        cost: int = 1,
    ) -> RateLimitResult:
        """Check and consume `cost` request units for `rate_key` under the sliding window."""
        if not rate_key:
            raise ValueError("rate_key must not be empty.")
        if cost <= 0:
            raise ValueError("cost must be positive.")

        current = time.time() if now is None else float(now)
        cutoff = current - self.window_secs

        with self._lock:
            with self.db.transaction() as conn:
                conn.execute(
                    "DELETE FROM rate_limit_events WHERE rate_key = ? AND ts <= ?",
                    (rate_key, cutoff),
                )
                rows = conn.execute(
                    "SELECT ts FROM rate_limit_events WHERE rate_key = ? ORDER BY ts ASC",
                    (rate_key,),
                ).fetchall()
                timestamps = [float(r["ts"]) for r in rows]
                count = len(timestamps)

                if count + cost <= self.max_requests:
                    conn.executemany(
                        "INSERT INTO rate_limit_events (rate_key, ts) VALUES (?, ?)",
                        [(rate_key, current) for _ in range(cost)],
                    )
                    oldest = timestamps[0] if timestamps else current
                    reset_secs = max(0.0, (oldest + self.window_secs) - current)
                    return RateLimitResult(
                        allowed=True,
                        limit=self.max_requests,
                        remaining=self.max_requests - (count + cost),
                        reset_secs=reset_secs,
                        retry_after_secs=0.0,
                    )

                oldest = timestamps[0] if timestamps else current
                retry_after = max(0.0, (oldest + self.window_secs) - current)
                return RateLimitResult(
                    allowed=False,
                    limit=self.max_requests,
                    remaining=max(0, self.max_requests - count),
                    reset_secs=retry_after,
                    retry_after_secs=retry_after,
                )

    def peek(self, rate_key: str, *, now: float | None = None) -> RateLimitResult:
        """Inspect current rate-limit quota for `rate_key` without consuming a request."""
        if not rate_key:
            raise ValueError("rate_key must not be empty.")

        current = time.time() if now is None else float(now)
        cutoff = current - self.window_secs

        with self._lock:
            with self.db.transaction() as conn:
                conn.execute(
                    "DELETE FROM rate_limit_events WHERE rate_key = ? AND ts <= ?",
                    (rate_key, cutoff),
                )
                rows = conn.execute(
                    "SELECT ts FROM rate_limit_events WHERE rate_key = ? ORDER BY ts ASC",
                    (rate_key,),
                ).fetchall()
                timestamps = [float(r["ts"]) for r in rows]
                count = len(timestamps)
                remaining = max(0, self.max_requests - count)
                if timestamps:
                    reset_secs = max(0.0, (timestamps[0] + self.window_secs) - current)
                else:
                    reset_secs = 0.0
                allowed = count < self.max_requests
                return RateLimitResult(
                    allowed=allowed,
                    limit=self.max_requests,
                    remaining=remaining,
                    reset_secs=reset_secs,
                    retry_after_secs=0.0 if allowed else reset_secs,
                )

    def reset(self, rate_key: str) -> None:
        """Clear all recorded rate-limit events for `rate_key`."""
        with self._lock:
            self.db.execute("DELETE FROM rate_limit_events WHERE rate_key = ?", (rate_key,))
