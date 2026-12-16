"""Two-tier per-user response cache (L1 OrderedDict LRU+TTL + L2 SQLite)."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from assistant.storage.database import AssistantDatabase

_NON_CACHEABLE_PATTERNS = (
    # Time-sensitive queries
    re.compile(
        r"\b(?:"
        r"today|now|right\s+now|current|currently|latest|recent|recently|"
        r"this\s+(?:morning|afternoon|evening|week|month|year)|"
        r"tonight|tomorrow|yesterday|live|weather|news|forecast|"
        r"what\s+time|time\s+is\s+it|what\s+date|date\s+is\s+it"
        r")\b",
        re.IGNORECASE,
    ),
    # Write / side-effect / real-time action queries
    re.compile(
        r"\b(?:"
        r"send|email|mail|reply|forward|message|whatsapp|"
        r"schedule|book|create|add|delete|remove|cancel|"
        r"update|edit|set|open|launch|play|close|"
        r"remind|remember|forget|save|store|draft|post|call"
        r")\b",
        re.IGNORECASE,
    ),
    # Confirmation / HITL phrases
    re.compile(
        r"\b(?:"
        r"yes\s+confirm|confirm|abort|approve|reject|never\s*mind"
        r")\b",
        re.IGNORECASE,
    ),
)


def normalize_query(query: str) -> str:
    """Normalize a user query into a canonical lowercase form for cache lookup."""
    if not query:
        return ""
    collapsed = " ".join(query.strip().lower().split())
    return collapsed.rstrip("?!.,;: ")


def is_cacheable_query(query: str) -> bool:
    """Return True when a query is safe and useful to cache across turns."""
    norm = normalize_query(query)
    if not norm:
        return False
    return not any(pattern.search(norm) for pattern in _NON_CACHEABLE_PATTERNS)


def _hash_query(query_norm: str) -> str:
    return hashlib.sha256(query_norm.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class CachedResponse:
    """Cached response payload returned by `ResponseCache.get`."""

    cache_key: str
    user_id: str
    query_norm: str
    response_text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    hit_count: int = 0
    created_at: float = 0.0
    expires_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize cache entry to a JSON-safe dictionary."""
        return {
            "cache_key": self.cache_key,
            "user_id": self.user_id,
            "query_norm": self.query_norm,
            "response_text": self.response_text,
            "metadata": dict(self.metadata),
            "hit_count": self.hit_count,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
        }


class ResponseCache:
    """Two-tier per-user response cache backed by L1 OrderedDict LRU+TTL and L2 SQLite."""

    def __init__(
        self,
        db: AssistantDatabase,
        ttl_secs: int = 300,
        max_items: int = 256,
    ) -> None:
        if ttl_secs <= 0:
            raise ValueError("ttl_secs must be positive.")
        if max_items <= 0:
            raise ValueError("max_items must be positive.")
        self.db = db
        self.ttl_secs = int(ttl_secs)
        self.max_items = int(max_items)
        self._lock = threading.RLock()
        self._l1: OrderedDict[tuple[str, str], CachedResponse] = OrderedDict()
        self._hits: dict[str, int] = {}
        self._misses: dict[str, int] = {}

    def is_cacheable_query(self, query: str) -> bool:
        """Check whether `query` is eligible for caching."""
        return is_cacheable_query(query)

    def get(
        self,
        user_id: str,
        query: str,
        *,
        now: float | None = None,
    ) -> CachedResponse | None:
        """Fetch a non-expired cached response for `(user_id, query)` from L1 or L2."""
        if not user_id or not self.is_cacheable_query(query):
            return None

        query_norm = normalize_query(query)
        cache_key = _hash_query(query_norm)
        l1_key = (user_id, cache_key)
        current = time.time() if now is None else float(now)

        with self._lock:
            entry = self._l1.get(l1_key)
            if entry is not None:
                if entry.expires_at > current:
                    self._l1.move_to_end(l1_key)
                    entry.hit_count += 1
                    self._hits[user_id] = self._hits.get(user_id, 0) + 1
                    self.db.execute(
                        """
                        UPDATE response_cache
                        SET hit_count = hit_count + 1
                        WHERE user_id = ? AND cache_key = ?
                        """,
                        (user_id, cache_key),
                    )
                    return entry
                del self._l1[l1_key]

            row = self.db.fetchone(
                """
                SELECT cache_key, user_id, query_norm, response_text, metadata_json,
                       hit_count, created_at, expires_at
                FROM response_cache
                WHERE user_id = ? AND cache_key = ?
                """,
                (user_id, cache_key),
            )
            if row is None:
                self._misses[user_id] = self._misses.get(user_id, 0) + 1
                return None

            if float(row["expires_at"]) <= current:
                self.db.execute(
                    "DELETE FROM response_cache WHERE user_id = ? AND cache_key = ?",
                    (user_id, cache_key),
                )
                self._misses[user_id] = self._misses.get(user_id, 0) + 1
                return None

            new_hit_count = int(row["hit_count"]) + 1
            self.db.execute(
                """
                UPDATE response_cache
                SET hit_count = ?
                WHERE user_id = ? AND cache_key = ?
                """,
                (new_hit_count, user_id, cache_key),
            )
            try:
                metadata = json.loads(str(row["metadata_json"] or "{}"))
            except json.JSONDecodeError:
                metadata = {}
            if not isinstance(metadata, dict):
                metadata = {}

            entry = CachedResponse(
                cache_key=str(row["cache_key"]),
                user_id=str(row["user_id"]),
                query_norm=str(row["query_norm"]),
                response_text=str(row["response_text"]),
                metadata=metadata,
                hit_count=new_hit_count,
                created_at=float(row["created_at"]),
                expires_at=float(row["expires_at"]),
            )
            self._insert_l1(l1_key, entry)
            self._hits[user_id] = self._hits.get(user_id, 0) + 1
            return entry

    def set(
        self,
        user_id: str,
        query: str,
        response_text: str,
        metadata: dict[str, Any] | None = None,
        *,
        now: float | None = None,
    ) -> bool:
        """Store a cacheable response in L1 and L2 SQLite. Returns False if skipped."""
        if not user_id or not response_text or not response_text.strip():
            return False
        if not self.is_cacheable_query(query):
            return False

        query_norm = normalize_query(query)
        cache_key = _hash_query(query_norm)
        current = time.time() if now is None else float(now)
        expires_at = current + self.ttl_secs
        meta_dict = dict(metadata) if metadata else {}
        metadata_json = json.dumps(meta_dict, ensure_ascii=False)
        clean_response = response_text.strip()

        with self._lock:
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO response_cache (
                        cache_key, user_id, query_norm, response_text, metadata_json,
                        hit_count, created_at, expires_at
                    )
                    VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                    ON CONFLICT(user_id, cache_key) DO UPDATE SET
                        query_norm = excluded.query_norm,
                        response_text = excluded.response_text,
                        metadata_json = excluded.metadata_json,
                        hit_count = 0,
                        created_at = excluded.created_at,
                        expires_at = excluded.expires_at
                    """,
                    (
                        cache_key,
                        user_id,
                        query_norm,
                        clean_response,
                        metadata_json,
                        current,
                        expires_at,
                    ),
                )
            entry = CachedResponse(
                cache_key=cache_key,
                user_id=user_id,
                query_norm=query_norm,
                response_text=clean_response,
                metadata=meta_dict,
                hit_count=0,
                created_at=current,
                expires_at=expires_at,
            )
            self._insert_l1((user_id, cache_key), entry)
            return True

    def clear_user_cache(self, user_id: str) -> int:
        """Remove all cached entries and reset hit/miss counters for `user_id`."""
        if not user_id:
            return 0
        with self._lock:
            keys_to_drop = [k for k in self._l1 if k[0] == user_id]
            for k in keys_to_drop:
                del self._l1[k]
            self._hits.pop(user_id, None)
            self._misses.pop(user_id, None)
            with self.db.transaction() as conn:
                cursor = conn.execute(
                    "DELETE FROM response_cache WHERE user_id = ?",
                    (user_id,),
                )
                return cursor.rowcount

    def stats(self, user_id: str, *, now: float | None = None) -> dict[str, Any]:
        """Return cache hit/miss and entry counts scoped to `user_id`."""
        current = time.time() if now is None else float(now)
        with self._lock:
            expired_keys = [
                k for k, v in self._l1.items() if v.expires_at <= current
            ]
            for k in expired_keys:
                del self._l1[k]

            self.db.execute(
                "DELETE FROM response_cache WHERE user_id = ? AND expires_at <= ?",
                (user_id, current),
            )
            row = self.db.fetchone(
                "SELECT COUNT(*) AS cnt FROM response_cache WHERE user_id = ? AND expires_at > ?",
                (user_id, current),
            )
            l2_entries = int(row["cnt"]) if row is not None else 0
            l1_entries = sum(1 for k in self._l1 if k[0] == user_id)
            hits = self._hits.get(user_id, 0)
            misses = self._misses.get(user_id, 0)
            total = hits + misses
            hit_rate = round(hits / total, 4) if total > 0 else 0.0
            return {
                "user_id": user_id,
                "hits": hits,
                "misses": misses,
                "hit_rate": hit_rate,
                "l1_entries": l1_entries,
                "l2_entries": l2_entries,
                "ttl_secs": self.ttl_secs,
                "max_items": self.max_items,
            }

    def _insert_l1(self, l1_key: tuple[str, str], entry: CachedResponse) -> None:
        self._l1[l1_key] = entry
        self._l1.move_to_end(l1_key)
        while len(self._l1) > self.max_items:
            self._l1.popitem(last=False)
