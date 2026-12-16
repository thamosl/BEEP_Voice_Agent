"""Unit tests for ResponseCache and UserMemoryManager."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.tools import BaseTool

from assistant.memory import ResponseCache, UserMemoryManager, build_memory_tools, is_cacheable_query
from assistant.storage import AssistantDatabase, AuthService


@pytest.fixture()
def setup_env(tmp_path: Path):
    db = AssistantDatabase(tmp_path / "memory.db")
    auth = AuthService(db)
    u1 = auth.register_user("alice@gmail.com", "Password123!", display_name="Alice")
    u2 = auth.register_user("bob@gmail.com", "Password123!", display_name="Bob")
    cache = ResponseCache(db, ttl_secs=300, max_items=3)
    memory = UserMemoryManager(db)
    yield db, u1, u2, cache, memory
    db.close()


def test_cache_query_eligibility() -> None:
    assert is_cacheable_query("What is the capital of Japan?") is True
    assert is_cacheable_query("Explain how Python decorators work") is True
    assert is_cacheable_query("What is my favorite programming language?") is True

    # Time-sensitive, write/action, and HITL confirmation queries must not be cached.
    for skipped in (
        "",
        "   ",
        "What is on my calendar today?",
        "What time is it right now?",
        "Give me the latest news",
        "Send an email to Bob",
        "Schedule a meeting for tomorrow",
        "Open YouTube",
        "Remember that I love sushi",
        "Yes, confirm",
        "Cancel that action",
    ):
        assert is_cacheable_query(skipped) is False, f"Expected non-cacheable: {skipped!r}"


def test_response_cache_l1_l2_isolation_ttl_and_lru(setup_env) -> None:
    db, u1, u2, cache, _ = setup_env
    t0 = 2_000_000.0

    # Non-cacheable query is never stored.
    assert cache.set(u1.id, "Send an email to Bob", "Asking confirmation", now=t0) is False

    # Store and retrieve via L1 (normalized query punctuation/case).
    assert cache.set(
        u1.id,
        "What is the capital of France?",
        "Paris is the capital of France.",
        metadata={"source": "llm"},
        now=t0,
    ) is True

    hit1 = cache.get(u1.id, "  what is the capital of france  ", now=t0 + 5)
    assert hit1 is not None
    assert hit1.response_text == "Paris is the capital of France."
    assert hit1.metadata == {"source": "llm"}
    assert hit1.hit_count == 1

    # Per-user isolation: u2 gets a miss.
    assert cache.get(u2.id, "What is the capital of France?", now=t0 + 6) is None

    # Cold L1 instance still hits L2 SQLite and promotes back into L1.
    cold_cache = ResponseCache(db, ttl_secs=300, max_items=3)
    hit_l2 = cold_cache.get(u1.id, "What is the capital of France?", now=t0 + 10)
    assert hit_l2 is not None
    assert hit_l2.response_text == "Paris is the capital of France."
    assert hit_l2.hit_count == 2

    # TTL expiration removes stale entries.
    assert cold_cache.get(u1.id, "What is the capital of France?", now=t0 + 305) is None

    # LRU eviction in L1 when exceeding max_items=3, while L2 still retains items.
    for idx in range(4):
        assert cache.set(u1.id, f"Explain topic number {idx}", f"Answer {idx}", now=t0 + idx) is True

    stats = cache.stats(u1.id, now=t0 + 10)
    assert stats["l1_entries"] == 3
    assert stats["l2_entries"] >= 4
    assert stats["hits"] >= 1

    # Clearing user cache wipes both L1 and L2 for that user only.
    cache.set(u2.id, "Explain topic number 0", "Bob answer", now=t0 + 10)
    cleared = cache.clear_user_cache(u1.id)
    assert cleared >= 4
    assert cache.get(u1.id, "Explain topic number 3", now=t0 + 11) is None
    bob_hit = cache.get(u2.id, "Explain topic number 0", now=t0 + 11)
    assert bob_hit is not None
    assert bob_hit.response_text == "Bob answer"


def test_user_preferences_and_memories_crud_and_isolation(setup_env) -> None:
    _, u1, u2, _, memory = setup_env

    pref = memory.set_preference(u1.id, "Response Style", "concise")
    assert pref.pref_key == "response_style"
    assert pref.pref_value == "concise"

    memory.set_preference(u1.id, "response_style", "very concise")
    assert memory.get_preferences(u1.id) == {"response_style": "very concise"}
    assert memory.get_preferences(u2.id) == {}

    assert memory.delete_preference(u2.id, "response_style") is False
    assert memory.delete_preference(u1.id, "response_style") is True
    assert memory.get_preferences(u1.id) == {}

    m1 = memory.remember_fact(u1.id, "Allergic to peanuts", category="health", source="explicit")
    # Duplicate content in same category updates rather than duplicating.
    m1_dup = memory.remember_fact(u1.id, "Allergic to peanuts", category="health", source="explicit")
    assert m1_dup.id == m1.id
    assert len(memory.list_memories(u1.id)) == 1

    # User 2 cannot delete User 1's memory.
    assert memory.delete_memory(u2.id, m1.id) is False
    assert memory.delete_memory(u1.id, m1.id) is True
    assert memory.list_memories(u1.id) == []


def test_record_turn_auto_extraction_and_historical_recall(setup_env) -> None:
    _, u1, u2, _, memory = setup_env

    turn1 = memory.record_turn(
        u1.id,
        "My name is Alice, I live in Seattle and I work as a software engineer at Acme Corp.",
        "Nice to meet you, Alice!",
    )
    assert turn1["turn_id"]
    prefs = memory.get_preferences(u1.id)
    assert prefs["name"] == "Alice"
    assert prefs["location"] == "Seattle"
    assert prefs["occupation"] == "software engineer"
    assert prefs["workplace"] == "Acme Corp"

    memory.record_turn(
        u1.id,
        "My favorite color is emerald green and remember that my dog's name is Milo.",
        "Got it, I will remember Milo and your favorite color.",
    )
    assert memory.get_preferences(u1.id)["favorite_color"] == "emerald green"

    # Questions must NOT auto-extract bogus preferences or facts.
    q_turn = memory.record_turn(
        u1.id,
        "What is my favorite color and where do I live?",
        "Your favorite color is emerald green and you live in Seattle.",
    )
    assert q_turn["extracted_preferences"] == []
    assert q_turn["extracted_memories"] == []

    # History is chronological (oldest -> newest).
    history = memory.get_history(u1.id, limit=10)
    assert len(history) == 6
    assert history[0].role == "user"
    assert "Alice" in history[0].content
    assert history[-1].role == "assistant"

    # Recall relevant own/historical data.
    recalled = memory.recall_relevant(u1.id, "What is my dog's name?")
    assert recalled["preferences"]["name"] == "Alice"
    assert any("Milo" in m.content for m in recalled["memories"])
    assert any("Milo" in h.content for h in recalled["history"])

    # Meta-queries like "Tell me about myself" still surface profile & recent history.
    prompt = memory.build_user_context_prompt(u1.id, "Tell me about myself")
    assert "User Preferences:" in prompt
    assert "Saved Personal Memories:" in prompt
    assert "Alice" in prompt
    assert "Seattle" in prompt

    # User 2 has empty context prompt and sees none of User 1's data.
    assert memory.build_user_context_prompt(u2.id, "What is my name?") == ""


def test_build_memory_tools_for_langchain_agent(setup_env) -> None:
    _, u1, u2, _, memory = setup_env
    active_uid: list[str | None] = [u1.id]

    tools = build_memory_tools(memory, lambda: active_uid[0])
    assert len(tools) == 3
    assert all(isinstance(t, BaseTool) for t in tools)
    by_name = {t.name: t for t in tools}
    assert set(by_name) == {
        "remember_user_preference",
        "recall_user_data",
        "get_recent_history",
    }

    save_out = by_name["remember_user_preference"].invoke(
        {"key": "drink", "value": "iced matcha"}
    )
    assert "drink" in save_out and "iced matcha" in save_out

    memory.record_turn(u1.id, "I visited Kyoto last autumn.", "Kyoto is beautiful in autumn!")

    recall_out = by_name["recall_user_data"].invoke({"query": "Kyoto"})
    assert "Kyoto" in recall_out
    assert "iced matcha" in recall_out

    hist_out = by_name["get_recent_history"].invoke({"limit": 5})
    assert "Kyoto" in hist_out

    # Switching user switches tool scope immediately.
    active_uid[0] = u2.id
    assert "No saved user preferences" in by_name["recall_user_data"].invoke({"query": "Kyoto"})
    assert "No conversation history" in by_name["get_recent_history"].invoke({"limit": 5})

    # Missing active user is handled gracefully.
    active_uid[0] = None
    assert "No active user profile" in by_name["remember_user_preference"].invoke(
        {"key": "color", "value": "blue"}
    )
