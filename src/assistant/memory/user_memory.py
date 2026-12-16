"""Per-user preferences, personal memories, conversation history, and LangChain memory tools."""

from __future__ import annotations

import re
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import BaseTool, tool

from assistant.storage.database import AssistantDatabase

_QUESTION_START_RE = re.compile(
    r"^(?:what|where|who|when|why|how|which|do|did|does|am|is|are|was|were|can|could|would|should|will|have|has|tell\s+me)\b",
    re.IGNORECASE,
)
_REMEMBER_EXPLICIT_RE = re.compile(
    r"(?:please\s+)?remember\s+(?:that\s+)?(?P<fact>.+)",
    re.IGNORECASE,
)
_NAME_RE = re.compile(
    r"\b(?:my\s+name\s+is|call\s+me|i\s+am\s+named|i'm\s+named)\s+(?P<name>[A-Za-z][A-Za-z .'-]{0,48}?)(?=[,.!?\n]|\s+(?:and|but)\b|$)",
    re.IGNORECASE,
)
_LOCATION_RE = re.compile(
    r"\b(?:i\s+live\s+in|i\s+am\s+from|i'm\s+from|i\s+am\s+based\s+in|i'm\s+based\s+in|my\s+(?:city|location)\s+is)\s+(?P<place>[A-Za-z0-9][A-Za-z0-9 ,.'-]{1,64}?)(?=[.!?\n]|\s+(?:and|but|so)\s+(?:i|my)\b|$)",
    re.IGNORECASE,
)
_OCCUPATION_RE = re.compile(
    r"\b(?:i\s+work\s+as\s+(?:a|an)?\s*|my\s+job\s+is\s+)(?P<role>[A-Za-z0-9][A-Za-z0-9 ,.&/-]{1,64}?)(?=[,.!?\n]|\s+(?:and|but)\s+(?:i|my)\b|\s+at\s+|$)",
    re.IGNORECASE,
)
_WORKPLACE_RE = re.compile(
    r"\b(?:i\s+work\s+(?:as\s+[^,.!?\n]+?\s+)?at|my\s+company\s+is)\s+(?P<company>[A-Za-z0-9][A-Za-z0-9 ,.&'-]{1,64}?)(?=[,.!?\n]|\s+(?:and|but)\s+(?:i|my)\b|$)",
    re.IGNORECASE,
)
_CLAUSE_STOP = r"(?=[,.!?\n]|\s+(?:and|but)\s+(?:i|my|remember|please)\b|$)"
_FAVORITE_RE = re.compile(
    rf"\bmy\s+favorite\s+(?P<item>[a-z][a-z0-9 _-]{{1,24}})\s+is\s+(?P<value>[^.?!\n]{{1,80}}?){_CLAUSE_STOP}",
    re.IGNORECASE,
)
_PREFER_RE = re.compile(
    rf"\b(?:i\s+prefer|my\s+preference\s+is|please\s+always|i\s+like\s+my\s+.+?\s+to\s+be)\s+(?P<pref>[^.?!\n]{{2,120}}?){_CLAUSE_STOP}",
    re.IGNORECASE,
)
_PROFILE_FIELD_RE = re.compile(
    rf"\bmy\s+(?P<field>timezone|time\s+zone|language|birthday|phone\s+number|email)\s+is\s+(?P<value>[^.?!\n]{{1,80}}?){_CLAUSE_STOP}",
    re.IGNORECASE,
)
_LIKE_DISLIKE_RE = re.compile(
    rf"\b(?P<polarity>i\s+like|i\s+love|i\s+enjoy|i\s+dislike|i\s+hate)\s+(?P<subject>[^.?!\n]{{2,100}}?){_CLAUSE_STOP}",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "am",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "earlier",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "myself",
        "of",
        "on",
        "or",
        "our",
        "please",
        "previous",
        "remember",
        "tell",
        "that",
        "the",
        "their",
        "them",
        "then",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_SELF_OR_HISTORY_RE = re.compile(
    r"\b(?:"
    r"myself|about\s+me|my\s+(?:data|info|information|profile|details|preferences?|settings|history|memories|memory|name|job|work|location|city|favorite)|"
    r"what\s+did\s+i|did\s+i\s+tell|told\s+you|asked\s+you|earlier|last\s+time|before|past\s+conversation"
    r")\b",
    re.IGNORECASE,
)


def _normalize_pref_key(key: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (key or "").strip().lower()).strip("_")
    if not cleaned:
        raise ValueError("Preference key must not be empty.")
    return cleaned


def _clean_clause(value: str) -> str:
    return value.strip(" \t\r\n.,;:?!")


def _make_summary(content: str, max_len: int = 120) -> str:
    collapsed = " ".join(content.split())
    if len(collapsed) <= max_len:
        return collapsed
    return f"{collapsed[: max_len - 3].rstrip()}..."


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    return {t for t in tokens if len(t) >= 2 and t not in _STOPWORDS}


@dataclass(frozen=True, slots=True)
class PreferenceRecord:
    """Stored user preference key-value entry."""

    user_id: str
    pref_key: str
    pref_value: str
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize preference record to a JSON-safe dictionary."""
        return {
            "user_id": self.user_id,
            "pref_key": self.pref_key,
            "pref_value": self.pref_value,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """Stored personal fact or preference memory entry."""

    id: int
    user_id: str
    category: str
    summary: str
    content: str
    source: str
    created_at: float
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize memory record to a JSON-safe dictionary."""
        return {
            "id": self.id,
            "user_id": self.user_id,
            "category": self.category,
            "summary": self.summary,
            "content": self.content,
            "source": self.source,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class HistoryTurn:
    """Single message from persisted per-user conversation history."""

    id: int
    user_id: str
    turn_id: str
    role: str
    content: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize history turn to a JSON-safe dictionary."""
        return {
            "id": self.id,
            "user_id": self.user_id,
            "turn_id": self.turn_id,
            "role": self.role,
            "content": self.content,
            "created_at": self.created_at,
        }


def _row_to_memory(row: sqlite3.Row) -> MemoryRecord:
    return MemoryRecord(
        id=int(row["id"]),
        user_id=str(row["user_id"]),
        category=str(row["category"]),
        summary=str(row["summary"]),
        content=str(row["content"]),
        source=str(row["source"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _row_to_turn(row: sqlite3.Row) -> HistoryTurn:
    return HistoryTurn(
        id=int(row["id"]),
        user_id=str(row["user_id"]),
        turn_id=str(row["turn_id"]),
        role=str(row["role"]),
        content=str(row["content"]),
        created_at=float(row["created_at"]),
    )


class UserMemoryManager:
    """Manages per-user preferences, personal memories, conversation history, and retrieval."""

    def __init__(self, db: AssistantDatabase) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Preferences
    # ------------------------------------------------------------------
    def set_preference(
        self,
        user_id: str,
        pref_key: str,
        pref_value: str,
    ) -> PreferenceRecord:
        """Create or update a user preference key-value pair."""
        if not user_id:
            raise ValueError("user_id must not be empty.")
        clean_key = _normalize_pref_key(pref_key)
        clean_val = str(pref_value).strip()
        if not clean_val:
            raise ValueError("Preference value must not be empty.")
        now = time.time()

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO user_preferences (user_id, pref_key, pref_value, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, pref_key) DO UPDATE SET
                    pref_value = excluded.pref_value,
                    updated_at = excluded.updated_at
                """,
                (user_id, clean_key, clean_val, now),
            )
        return PreferenceRecord(
            user_id=user_id,
            pref_key=clean_key,
            pref_value=clean_val,
            updated_at=now,
        )

    def get_preferences(self, user_id: str) -> dict[str, str]:
        """Return all preferences for `user_id` as `{pref_key: pref_value}`."""
        if not user_id:
            return {}
        rows = self.db.fetchall(
            """
            SELECT pref_key, pref_value
            FROM user_preferences
            WHERE user_id = ?
            ORDER BY pref_key ASC
            """,
            (user_id,),
        )
        return {str(r["pref_key"]): str(r["pref_value"]) for r in rows}

    def list_preferences(self, user_id: str) -> list[PreferenceRecord]:
        """Return full preference records with timestamps for `user_id`."""
        if not user_id:
            return []
        rows = self.db.fetchall(
            """
            SELECT user_id, pref_key, pref_value, updated_at
            FROM user_preferences
            WHERE user_id = ?
            ORDER BY updated_at DESC, pref_key ASC
            """,
            (user_id,),
        )
        return [
            PreferenceRecord(
                user_id=str(r["user_id"]),
                pref_key=str(r["pref_key"]),
                pref_value=str(r["pref_value"]),
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        ]

    def delete_preference(self, user_id: str, pref_key: str) -> bool:
        """Delete a single user preference by key. Returns True if removed."""
        if not user_id or not pref_key:
            return False
        try:
            clean_key = _normalize_pref_key(pref_key)
        except ValueError:
            return False
        with self.db.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM user_preferences WHERE user_id = ? AND pref_key = ?",
                (user_id, clean_key),
            )
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Personal memories
    # ------------------------------------------------------------------
    def remember_fact(
        self,
        user_id: str,
        content: str,
        category: str = "personal_data",
        source: str = "explicit",
        summary: str | None = None,
    ) -> MemoryRecord:
        """Persist (or refresh if duplicate) a user memory entry."""
        if not user_id:
            raise ValueError("user_id must not be empty.")
        clean_content = " ".join((content or "").strip().split())
        if not clean_content:
            raise ValueError("Memory content must not be empty.")
        clean_category = (category or "personal_data").strip().lower() or "personal_data"
        clean_source = (source or "explicit").strip().lower() or "explicit"
        clean_summary = (summary.strip() if summary else "") or _make_summary(clean_content)
        now = time.time()

        with self.db.transaction() as conn:
            existing = conn.execute(
                """
                SELECT id, user_id, category, summary, content, source, created_at, updated_at
                FROM user_memories
                WHERE user_id = ? AND category = ? AND LOWER(TRIM(content)) = LOWER(?)
                LIMIT 1
                """,
                (user_id, clean_category, clean_content),
            ).fetchone()
            if existing is not None:
                mem_id = int(existing["id"])
                conn.execute(
                    """
                    UPDATE user_memories
                    SET summary = ?, source = ?, updated_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (clean_summary, clean_source, now, mem_id, user_id),
                )
                return MemoryRecord(
                    id=mem_id,
                    user_id=user_id,
                    category=clean_category,
                    summary=clean_summary,
                    content=str(existing["content"]),
                    source=clean_source,
                    created_at=float(existing["created_at"]),
                    updated_at=now,
                )

            cursor = conn.execute(
                """
                INSERT INTO user_memories (
                    user_id, category, summary, content, source, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    clean_category,
                    clean_summary,
                    clean_content,
                    clean_source,
                    now,
                    now,
                ),
            )
            mem_id = int(cursor.lastrowid)

        return MemoryRecord(
            id=mem_id,
            user_id=user_id,
            category=clean_category,
            summary=clean_summary,
            content=clean_content,
            source=clean_source,
            created_at=now,
            updated_at=now,
        )

    def list_memories(
        self,
        user_id: str,
        limit: int = 50,
        category: str | None = None,
    ) -> list[MemoryRecord]:
        """List stored memories for `user_id`, ordered most-recently-updated first."""
        if not user_id or limit <= 0:
            return []
        if category:
            rows = self.db.fetchall(
                """
                SELECT id, user_id, category, summary, content, source, created_at, updated_at
                FROM user_memories
                WHERE user_id = ? AND category = ?
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (user_id, category.strip().lower(), int(limit)),
            )
        else:
            rows = self.db.fetchall(
                """
                SELECT id, user_id, category, summary, content, source, created_at, updated_at
                FROM user_memories
                WHERE user_id = ?
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (user_id, int(limit)),
            )
        return [_row_to_memory(r) for r in rows]

    def delete_memory(self, user_id: str, memory_id: int | str) -> bool:
        """Delete a memory owned by `user_id`. Returns True if a row was deleted."""
        if not user_id:
            return False
        try:
            mem_id = int(memory_id)
        except (TypeError, ValueError):
            return False
        with self.db.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM user_memories WHERE id = ? AND user_id = ?",
                (mem_id, user_id),
            )
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Conversation history & auto-extraction
    # ------------------------------------------------------------------
    def record_turn(
        self,
        user_id: str,
        user_text: str,
        assistant_text: str,
        turn_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist a user/assistant turn and extract explicit user preferences and facts."""
        if not user_id:
            raise ValueError("user_id must not be empty.")
        clean_turn_id = turn_id or uuid.uuid4().hex[:12]
        now = time.time()
        clean_user = (user_text or "").strip()
        clean_assistant = (assistant_text or "").strip()

        with self.db.transaction() as conn:
            if clean_user:
                conn.execute(
                    """
                    INSERT INTO conversation_history (user_id, turn_id, role, content, created_at)
                    VALUES (?, ?, 'user', ?, ?)
                    """,
                    (user_id, clean_turn_id, clean_user, now),
                )
            if clean_assistant:
                conn.execute(
                    """
                    INSERT INTO conversation_history (user_id, turn_id, role, content, created_at)
                    VALUES (?, ?, 'assistant', ?, ?)
                    """,
                    (user_id, clean_turn_id, clean_assistant, now + 0.0001),
                )

        extracted_prefs: list[PreferenceRecord] = []
        extracted_memories: list[MemoryRecord] = []
        if clean_user:
            extracted_prefs, extracted_memories = self._extract_from_user_text(
                user_id, clean_user
            )

        return {
            "turn_id": clean_turn_id,
            "extracted_preferences": [p.to_dict() for p in extracted_prefs],
            "extracted_memories": [m.to_dict() for m in extracted_memories],
        }

    def get_history(self, user_id: str, limit: int = 20) -> list[HistoryTurn]:
        """Return up to `limit` most recent conversation messages in chronological order."""
        if not user_id or limit <= 0:
            return []
        rows = self.db.fetchall(
            """
            SELECT id, user_id, turn_id, role, content, created_at
            FROM conversation_history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, int(limit)),
        )
        rows.reverse()
        return [_row_to_turn(r) for r in rows]

    def _extract_from_user_text(
        self,
        user_id: str,
        text: str,
    ) -> tuple[list[PreferenceRecord], list[MemoryRecord]]:
        prefs: list[PreferenceRecord] = []
        memories: list[MemoryRecord] = []
        stripped = text.strip()

        # Explicit "remember that ..." is always captured even if phrased as a request.
        rem_match = _REMEMBER_EXPLICIT_RE.search(stripped)
        if rem_match:
            fact = _clean_clause(rem_match.group("fact"))
            if fact:
                memories.append(
                    self.remember_fact(
                        user_id,
                        fact,
                        category="personal_data",
                        source="auto_extracted",
                    )
                )

        # Avoid extracting false facts from questions like "What is my name?"
        if stripped.endswith("?") or _QUESTION_START_RE.match(stripped):
            return prefs, memories

        name_match = _NAME_RE.search(stripped)
        if name_match:
            name = _clean_clause(name_match.group("name"))
            if name and len(name.split()) <= 5:
                prefs.append(self.set_preference(user_id, "name", name))
                memories.append(
                    self.remember_fact(
                        user_id,
                        f"User's name is {name}",
                        category="profile",
                        source="auto_extracted",
                    )
                )

        loc_match = _LOCATION_RE.search(stripped)
        if loc_match:
            place = _clean_clause(loc_match.group("place"))
            if place:
                prefs.append(self.set_preference(user_id, "location", place))
                memories.append(
                    self.remember_fact(
                        user_id,
                        f"User is located in {place}",
                        category="profile",
                        source="auto_extracted",
                    )
                )

        occ_match = _OCCUPATION_RE.search(stripped)
        if occ_match:
            role = _clean_clause(occ_match.group("role"))
            if role:
                prefs.append(self.set_preference(user_id, "occupation", role))
                memories.append(
                    self.remember_fact(
                        user_id,
                        f"User works as {role}",
                        category="profile",
                        source="auto_extracted",
                    )
                )

        work_match = _WORKPLACE_RE.search(stripped)
        if work_match:
            company = _clean_clause(work_match.group("company"))
            if company:
                prefs.append(self.set_preference(user_id, "workplace", company))
                memories.append(
                    self.remember_fact(
                        user_id,
                        f"User works at {company}",
                        category="profile",
                        source="auto_extracted",
                    )
                )

        for fav_match in _FAVORITE_RE.finditer(stripped):
            item = _normalize_pref_key(fav_match.group("item"))
            val = _clean_clause(fav_match.group("value"))
            if item and val:
                prefs.append(self.set_preference(user_id, f"favorite_{item}", val))
                memories.append(
                    self.remember_fact(
                        user_id,
                        f"User's favorite {item.replace('_', ' ')} is {val}",
                        category="preference",
                        source="auto_extracted",
                    )
                )

        for field_match in _PROFILE_FIELD_RE.finditer(stripped):
            key = _normalize_pref_key(field_match.group("field"))
            val = _clean_clause(field_match.group("value"))
            if key and val:
                prefs.append(self.set_preference(user_id, key, val))
                memories.append(
                    self.remember_fact(
                        user_id,
                        f"User's {key.replace('_', ' ')} is {val}",
                        category="personal_data",
                        source="auto_extracted",
                    )
                )

        pref_match = _PREFER_RE.search(stripped)
        if pref_match:
            pref_text = _clean_clause(pref_match.group("pref"))
            if pref_text:
                memories.append(
                    self.remember_fact(
                        user_id,
                        f"User prefers {pref_text}",
                        category="preference",
                        source="auto_extracted",
                    )
                )

        like_match = _LIKE_DISLIKE_RE.search(stripped)
        if like_match:
            polarity = " ".join(like_match.group("polarity").lower().split())
            subject = _clean_clause(like_match.group("subject"))
            if subject:
                memories.append(
                    self.remember_fact(
                        user_id,
                        f"User says {polarity} {subject}",
                        category="preference",
                        source="auto_extracted",
                    )
                )

        return prefs, memories

    # ------------------------------------------------------------------
    # Retrieval & prompt construction
    # ------------------------------------------------------------------
    def recall_relevant(
        self,
        user_id: str,
        query: str,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Retrieve user preferences plus relevant personal memories and historical turns."""
        if not user_id:
            return {"preferences": {}, "memories": [], "history": []}

        preferences = self.get_preferences(user_id)
        all_memories = self.list_memories(user_id, limit=200)
        recent_history = self.get_history(user_id, limit=100)

        query_tokens = _tokenize(query)
        is_self_or_history = bool(_SELF_OR_HISTORY_RE.search(query or ""))

        scored_memories: list[tuple[float, MemoryRecord]] = []
        for idx, mem in enumerate(all_memories):
            mem_tokens = _tokenize(f"{mem.category} {mem.summary} {mem.content}")
            overlap = len(query_tokens & mem_tokens)
            recency_bonus = max(0.0, 0.5 - (idx * 0.01))
            score = overlap * 2.0 + (recency_bonus if (is_self_or_history or not query_tokens) else 0.0)
            if overlap > 0 or is_self_or_history or not query_tokens:
                scored_memories.append((score, mem))

        scored_memories.sort(key=lambda item: (item[0], item[1].updated_at, item[1].id), reverse=True)
        matched_memories = [m for _, m in scored_memories[:limit]]

        # Fall back to most recent memories if user has memories but query used uncommon words.
        if not matched_memories and all_memories and is_self_or_history:
            matched_memories = all_memories[:limit]

        scored_history: list[tuple[float, HistoryTurn]] = []
        total_turns = len(recent_history)
        for idx, turn in enumerate(recent_history):
            turn_tokens = _tokenize(turn.content)
            overlap = len(query_tokens & turn_tokens)
            recency_bonus = (idx + 1) / max(1, total_turns) * 0.5
            if overlap > 0:
                scored_history.append((overlap * 2.0 + recency_bonus, turn))
            elif is_self_or_history and idx >= max(0, total_turns - limit):
                scored_history.append((recency_bonus, turn))

        scored_history.sort(key=lambda item: (item[0], item[1].id), reverse=True)
        selected_history = sorted(
            [t for _, t in scored_history[:limit]],
            key=lambda t: t.id,
        )

        return {
            "preferences": preferences,
            "memories": matched_memories,
            "history": selected_history,
        }

    def build_user_context_prompt(
        self,
        user_id: str,
        query: str,
        *,
        limit: int = 8,
    ) -> str:
        """Format user preferences, matching personal memories, and relevant history for LLM context."""
        if not user_id:
            return ""
        recalled = self.recall_relevant(user_id, query, limit=limit)
        prefs: dict[str, str] = recalled["preferences"]
        memories: list[MemoryRecord] = recalled["memories"]
        history: list[HistoryTurn] = recalled["history"]

        if not prefs and not memories and not history:
            return ""

        sections: list[str] = [
            "User-Specific Memory & Historical Context "
            "(use this data directly when the user asks about their own preferences, "
            "personal facts, or past conversations; never leak or invent data):"
        ]
        if prefs:
            pref_lines = [f"- {k}: {v}" for k, v in prefs.items()]
            sections.append("User Preferences:\n" + "\n".join(pref_lines))
        if memories:
            mem_lines = [f"- [{m.category}] {m.content}" for m in memories]
            sections.append("Saved Personal Memories:\n" + "\n".join(mem_lines))
        if history:
            hist_lines = [f"- {h.role}: {h.content}" for h in history]
            sections.append("Relevant Historical Conversation:\n" + "\n".join(hist_lines))
        return "\n\n".join(sections)

    # ------------------------------------------------------------------
    # LangChain dynamic memory tools
    # ------------------------------------------------------------------
    def build_memory_tools(
        self,
        user_id_getter: Callable[[], str | None],
    ) -> list[BaseTool]:
        """Build LangChain tools so the agent can read and update the active user's memory."""
        manager = self

        @tool
        def remember_user_preference(
            key: str,
            value: str,
            category: str = "preference",
        ) -> str:
            """Save a preference or personal fact for the active user (e.g. key='favorite_color', value='blue')."""
            uid = user_id_getter()
            if not uid:
                return "No active user profile is available right now."
            pref = manager.set_preference(uid, key, value)
            manager.remember_fact(
                uid,
                f"{pref.pref_key.replace('_', ' ')}: {pref.pref_value}",
                category=category,
                source="tool",
            )
            return f"Saved preference {pref.pref_key} = {pref.pref_value}."

        @tool
        def recall_user_data(query: str, limit: int = 8) -> str:
            """Search the active user's saved preferences, personal memories, and historical conversations."""
            uid = user_id_getter()
            if not uid:
                return "No active user profile is available right now."
            context = manager.build_user_context_prompt(uid, query, limit=limit)
            if not context:
                return "No saved user preferences, personal memories, or matching history found."
            return context

        @tool
        def get_recent_history(limit: int = 10) -> str:
            """Fetch the active user's most recent conversation turns from history."""
            uid = user_id_getter()
            if not uid:
                return "No active user profile is available right now."
            turns = manager.get_history(uid, limit=limit)
            if not turns:
                return "No conversation history has been recorded for this user yet."
            return "\n".join(f"{t.role}: {t.content}" for t in turns)

        return [remember_user_preference, recall_user_data, get_recent_history]


def build_memory_tools(
    memory_manager: UserMemoryManager,
    user_id_getter: Callable[[], str | None],
) -> list[BaseTool]:
    """Module-level convenience wrapper for `memory_manager.build_memory_tools(user_id_getter)`."""
    return memory_manager.build_memory_tools(user_id_getter)
