"""SQLite-backed guest free-trial query quota tracker."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

from assistant.storage.database import AssistantDatabase


@dataclass(frozen=True, slots=True)
class TrialStatus:
    """Snapshot of a guest trial session's query quota."""

    trial_id: str
    used: int
    limit: int
    remaining: int
    exhausted: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize trial status to a JSON-safe dictionary."""
        return {
            "trial_id": self.trial_id,
            "used": self.used,
            "limit": self.limit,
            "remaining": self.remaining,
            "exhausted": self.exhausted,
        }


class TrialTracker:
    """Thread-safe tracker enforcing a guest trial query limit in SQLite."""

    def __init__(self, db: AssistantDatabase, max_queries: int = 10) -> None:
        if max_queries <= 0:
            raise ValueError("max_queries must be positive.")
        self.db = db
        self.max_queries = int(max_queries)
        self._lock = threading.Lock()

    def peek(self, trial_id: str) -> TrialStatus:
        """Return current trial quota without consuming a query."""
        if not trial_id:
            raise ValueError("trial_id must not be empty.")
        with self._lock:
            row = self.db.fetchone(
                "SELECT query_count FROM trial_usage WHERE trial_id = ?",
                (trial_id,),
            )
            used = int(row["query_count"]) if row is not None else 0
            remaining = max(0, self.max_queries - used)
            return TrialStatus(
                trial_id=trial_id,
                used=used,
                limit=self.max_queries,
                remaining=remaining,
                exhausted=used >= self.max_queries,
            )

    def consume(self, trial_id: str, *, cost: int = 1) -> tuple[bool, TrialStatus]:
        """Consume `cost` trial queries if available; returns `(allowed, TrialStatus)`."""
        if not trial_id:
            raise ValueError("trial_id must not be empty.")
        if cost <= 0:
            raise ValueError("cost must be positive.")

        now = time.time()
        with self._lock:
            with self.db.transaction() as conn:
                row = conn.execute(
                    "SELECT query_count FROM trial_usage WHERE trial_id = ?",
                    (trial_id,),
                ).fetchone()
                used = int(row["query_count"]) if row is not None else 0

                if used >= self.max_queries or used + cost > self.max_queries:
                    status = TrialStatus(
                        trial_id=trial_id,
                        used=used,
                        limit=self.max_queries,
                        remaining=max(0, self.max_queries - used),
                        exhausted=True,
                    )
                    return False, status

                new_used = used + cost
                conn.execute(
                    """
                    INSERT INTO trial_usage (trial_id, query_count, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(trial_id) DO UPDATE SET
                        query_count = excluded.query_count,
                        updated_at = excluded.updated_at
                    """,
                    (trial_id, new_used, now),
                )
                status = TrialStatus(
                    trial_id=trial_id,
                    used=new_used,
                    limit=self.max_queries,
                    remaining=max(0, self.max_queries - new_used),
                    exhausted=new_used >= self.max_queries,
                )
                return True, status

    def reset(self, trial_id: str) -> None:
        """Reset recorded trial usage for `trial_id`."""
        if not trial_id:
            return
        with self._lock:
            self.db.execute("DELETE FROM trial_usage WHERE trial_id = ?", (trial_id,))
