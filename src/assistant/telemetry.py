"""Per-turn latency tracking, tool/transcript event records, and async event bus."""

from __future__ import annotations

import asyncio
import contextvars
import copy
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from loguru import logger

LatencyStage = Literal["stt", "llm", "tool", "tts"]
ToolStatus = Literal["RUNNING", "AWAITING_CONFIRM", "DONE", "ERROR", "CANCELLED"]
Subscriber = Callable[[dict[str, Any]], Awaitable[None] | None]

_ACTIVE_TURN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "assistant_active_turn_id", default=None
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _round_ms(value: float | None) -> float | None:
    if value is None:
        return None
    return round(max(0.0, float(value)), 2)


@dataclass
class TurnLatency:
    """Latency breakdown in milliseconds for a single conversational turn."""

    turn_id: str
    stt_ms: float | None = None
    llm_ms: float | None = None
    tool_ms: float | None = None
    tts_ms: float | None = None
    total_ms: float | None = None
    timestamp: str = field(default_factory=_utc_now_iso)

    def sum_stages_ms(self) -> float:
        """Return the sum of all recorded stage latencies in milliseconds."""
        parts = [
            v
            for v in (self.stt_ms, self.llm_ms, self.tool_ms, self.tts_ms)
            if v is not None
        ]
        return round(sum(parts), 2)

    def computed_total_ms(self) -> float:
        """Return explicit total_ms or sum of recorded stage latencies."""
        if self.total_ms is not None:
            return self.total_ms
        return self.sum_stages_ms()

    def to_dict(self) -> dict[str, Any]:
        """Serialize latency record as a dashboard-compatible dictionary."""
        return {
            "turn_id": self.turn_id,
            "stt_ms": self.stt_ms if self.stt_ms is not None else 0.0,
            "llm_ms": self.llm_ms if self.llm_ms is not None else 0.0,
            "tool_ms": self.tool_ms if self.tool_ms is not None else 0.0,
            "tts_ms": self.tts_ms if self.tts_ms is not None else 0.0,
            "total_ms": self.computed_total_ms(),
            "timestamp": self.timestamp,
        }


@dataclass
class ToolCallEvent:
    """Lifecycle record for an MCP or agent tool invocation."""

    call_id: str
    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    status: ToolStatus = "RUNNING"
    turn_id: str | None = None
    server: str | None = None
    result: str | None = None
    error: str | None = None
    duration_ms: float | None = None
    summary: str | None = None
    timestamp: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        """Serialize tool call event as a JSON-safe dictionary."""
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "args": copy.deepcopy(self.args),
            "status": self.status,
            "turn_id": self.turn_id,
            "server": self.server,
            "result": self.result,
            "error": self.error,
            "duration_ms": self.duration_ms,
            "summary": self.summary,
            "timestamp": self.timestamp,
        }


@dataclass
class TranscriptEvent:
    """Transcript record for a user, assistant, or system utterance."""

    id: str
    role: str
    text: str
    turn_id: str | None = None
    is_final: bool = True
    timestamp: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        """Serialize transcript event as a JSON-safe dictionary."""
        return {
            "id": self.id,
            "role": self.role,
            "text": self.text,
            "turn_id": self.turn_id,
            "is_final": self.is_final,
            "timestamp": self.timestamp,
        }


class TelemetryTracker:
    """Tracks per-turn latency, tool calls, transcripts, and notifies async subscribers."""

    def __init__(self, *, max_events: int = 200) -> None:
        self._max_events = max(1, max_events)
        self._subscribers: list[Subscriber] = []

        self._turns: dict[str, TurnLatency] = {}
        self._turn_order: deque[str] = deque(maxlen=self._max_events)
        self._turn_starts: dict[str, float] = {}
        self._stage_starts: dict[tuple[str, LatencyStage], float] = {}
        self._active_turn_id: str | None = None

        self._transcripts: deque[TranscriptEvent] = deque(maxlen=self._max_events)
        self._tool_calls: deque[ToolCallEvent] = deque(maxlen=self._max_events)
        self._tool_calls_by_id: dict[str, ToolCallEvent] = {}
        self._pending_hitl: dict[str, Any] | None = None
        self._status: str = "idle"

    @property
    def active_turn_id(self) -> str | None:
        """Return the current context-local turn ID, or the latest started turn ID."""
        return _ACTIVE_TURN_ID.get() or self._active_turn_id

    def set_active_turn_context(self, turn_id: str | None) -> contextvars.Token[str | None]:
        """Bind turn_id into the current asyncio context."""
        return _ACTIVE_TURN_ID.set(turn_id)

    def reset_active_turn_context(self, token: contextvars.Token[str | None]) -> None:
        """Restore the previous asyncio turn context."""
        _ACTIVE_TURN_ID.reset(token)

    def subscribe(self, callback: Subscriber) -> Callable[[], None]:
        """Register an async or sync event callback and return an unsubscribe handle."""
        if all(cb != callback for cb in self._subscribers):
            self._subscribers.append(callback)
        return lambda: self.unsubscribe(callback)

    def unsubscribe(self, callback: Subscriber) -> None:
        """Remove a previously registered subscriber callback."""
        self._subscribers = [cb for cb in self._subscribers if cb != callback]

    async def publish(self, event: dict[str, Any]) -> None:
        """Publish an event dictionary to all registered subscribers."""
        payload = copy.deepcopy(event)
        payload.setdefault("timestamp", _utc_now_iso())

        for callback in list(self._subscribers):
            try:
                outcome = callback(copy.deepcopy(payload))
                if asyncio.iscoroutine(outcome) or isinstance(outcome, asyncio.Future):
                    await outcome
            except Exception as exc:
                logger.warning(f"Telemetry subscriber {callback!r} raised error: {exc}")

    def start_turn(self, turn_id: str | None = None) -> str:
        """Start timing a new turn and return its turn_id."""
        tid = turn_id or f"turn-{uuid.uuid4().hex[:10]}"
        if tid not in self._turns:
            if len(self._turn_order) == self._turn_order.maxlen:
                evicted = self._turn_order[0]
                self._turns.pop(evicted, None)
                self._turn_starts.pop(evicted, None)
            self._turn_order.append(tid)
            self._turns[tid] = TurnLatency(turn_id=tid)
        self._turn_starts[tid] = time.perf_counter()
        self._active_turn_id = tid
        return tid

    def _get_or_create_turn(self, turn_id: str) -> TurnLatency:
        if turn_id not in self._turns:
            self.start_turn(turn_id)
        return self._turns[turn_id]

    def start_stage(self, turn_id: str, stage: LatencyStage) -> None:
        """Begin timing a pipeline stage ('stt', 'llm', 'tool', 'tts') for a turn."""
        self._get_or_create_turn(turn_id)
        self._stage_starts[(turn_id, stage)] = time.perf_counter()

    def stop_stage(
        self,
        turn_id: str,
        stage: LatencyStage,
        *,
        accumulate: bool = True,
    ) -> float | None:
        """Stop timing a pipeline stage and record elapsed milliseconds."""
        started = self._stage_starts.pop((turn_id, stage), None)
        if started is None:
            return None
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.record_stage_ms(turn_id, stage, elapsed_ms, accumulate=accumulate)
        return round(elapsed_ms, 2)

    def record_stage_ms(
        self,
        turn_id: str,
        stage: LatencyStage | Literal["total"],
        duration_ms: float,
        *,
        accumulate: bool = False,
    ) -> TurnLatency:
        """Record an explicit latency measurement in milliseconds for a turn stage."""
        turn = self._get_or_create_turn(turn_id)
        attr = f"{stage}_ms"
        existing = getattr(turn, attr)
        if accumulate and existing is not None and stage != "total":
            value = _round_ms(existing + duration_ms)
        else:
            value = _round_ms(duration_ms)
        setattr(turn, attr, value)
        turn.timestamp = _utc_now_iso()
        return turn

    async def finish_turn(
        self,
        turn_id: str,
        *,
        total_ms: float | None = None,
    ) -> TurnLatency:
        """Finalize a turn's latency metrics and emit a 'latency' event."""
        turn = self._get_or_create_turn(turn_id)
        started = self._turn_starts.pop(turn_id, None)
        if total_ms is not None:
            turn.total_ms = _round_ms(total_ms)
        elif started is not None and turn.total_ms is None:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            turn.total_ms = _round_ms(max(elapsed_ms, turn.sum_stages_ms()))
        elif turn.total_ms is None:
            turn.total_ms = turn.computed_total_ms()
        else:
            turn.total_ms = _round_ms(max(turn.total_ms, turn.sum_stages_ms()))
        turn.timestamp = _utc_now_iso()

        if self._active_turn_id == turn_id:
            self._active_turn_id = None

        await self.publish({"type": "latency", **turn.to_dict()})
        return turn

    async def record_latency(
        self,
        turn_id: str | None = None,
        *,
        stt_ms: float | None = None,
        llm_ms: float | None = None,
        tool_ms: float | None = None,
        tts_ms: float | None = None,
        total_ms: float | None = None,
    ) -> TurnLatency:
        """Directly record one or more latency fields for a turn and publish an event."""
        tid = turn_id or self.start_turn()
        turn = self._get_or_create_turn(tid)
        if stt_ms is not None:
            turn.stt_ms = _round_ms(stt_ms)
        if llm_ms is not None:
            turn.llm_ms = _round_ms(llm_ms)
        if tool_ms is not None:
            turn.tool_ms = _round_ms(tool_ms)
        if tts_ms is not None:
            turn.tts_ms = _round_ms(tts_ms)
        if total_ms is not None:
            turn.total_ms = _round_ms(total_ms)
        else:
            turn.total_ms = turn.computed_total_ms()
        turn.timestamp = _utc_now_iso()
        await self.publish({"type": "latency", **turn.to_dict()})
        return turn

    async def record_transcript(
        self,
        role: str,
        text: str,
        *,
        turn_id: str | None = None,
        is_final: bool = True,
        transcript_id: str | None = None,
    ) -> TranscriptEvent:
        """Record a transcript event and emit it to subscribers."""
        tid = turn_id if turn_id is not None else self.active_turn_id
        entry_id = transcript_id or f"tr-{uuid.uuid4().hex[:10]}"
        event = TranscriptEvent(
            id=entry_id,
            role=role.strip().lower() or "user",
            text=text,
            turn_id=tid,
            is_final=is_final,
        )
        self._transcripts.append(event)
        await self.publish({"type": "transcript", **event.to_dict()})
        return event

    async def record_tool_call(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        call_id: str | None = None,
        status: ToolStatus = "RUNNING",
        turn_id: str | None = None,
        server: str | None = None,
        result: str | None = None,
        error: str | None = None,
        duration_ms: float | None = None,
        summary: str | None = None,
    ) -> ToolCallEvent:
        """Record a new tool call event and notify subscribers."""
        cid = call_id or f"call-{uuid.uuid4().hex[:10]}"
        tid = turn_id if turn_id is not None else self.active_turn_id
        event = ToolCallEvent(
            call_id=cid,
            tool_name=tool_name,
            args=copy.deepcopy(args) if args is not None else {},
            status=status,
            turn_id=tid,
            server=server,
            result=result,
            error=error,
            duration_ms=_round_ms(duration_ms),
            summary=summary,
        )
        if len(self._tool_calls) == self._tool_calls.maxlen:
            evicted = self._tool_calls[0]
            self._tool_calls_by_id.pop(evicted.call_id, None)
        self._tool_calls.append(event)
        self._tool_calls_by_id[cid] = event

        await self.publish({"type": "tool_call", **event.to_dict()})
        return event

    async def update_tool_call(
        self,
        call_id: str,
        *,
        status: ToolStatus,
        result: str | None = None,
        error: str | None = None,
        duration_ms: float | None = None,
        summary: str | None = None,
    ) -> ToolCallEvent | None:
        """Update an existing tool call record by call_id and notify subscribers."""
        event = self._tool_calls_by_id.get(call_id)
        if event is None:
            return None

        event.status = status
        if result is not None:
            event.result = result
        if error is not None:
            event.error = error
        if duration_ms is not None:
            event.duration_ms = _round_ms(duration_ms)
            if event.turn_id is not None:
                self.record_stage_ms(
                    event.turn_id, "tool", event.duration_ms, accumulate=True
                )
        if summary is not None:
            event.summary = summary
        event.timestamp = _utc_now_iso()

        await self.publish({"type": "tool_call", **event.to_dict()})
        return event

    async def set_pending_hitl(
        self,
        pending: dict[str, Any] | None,
        *,
        outcome: str | None = None,
        reason: str | None = None,
        action_id: str | None = None,
        call_id: str | None = None,
        tool_name: str | None = None,
    ) -> None:
        """Update and broadcast the active HITL confirmation state."""
        previous = self._pending_hitl
        if pending is not None:
            payload = copy.deepcopy(pending)
            payload["active"] = True
            self._pending_hitl = payload
            await self.publish({"type": "hitl_pending", **payload})
            return

        self._pending_hitl = None
        resolved_payload: dict[str, Any] = {
            "type": "hitl_resolved",
            "outcome": outcome or "resolved",
            "action_id": action_id or (previous.get("action_id") if previous else None),
            "call_id": call_id or (previous.get("call_id") if previous else None),
            "tool_name": tool_name or (previous.get("tool_name") if previous else None),
        }
        if reason is not None:
            resolved_payload["reason"] = reason
        await self.publish(resolved_payload)

    async def set_status(self, status: str) -> None:
        """Update and publish overall pipeline status (e.g. idle, listening, thinking)."""
        self._status = status
        await self.publish({"type": "status", "status": status})

    def get_turn(self, turn_id: str) -> TurnLatency | None:
        """Return latency data for a specific turn_id, if tracked."""
        return self._turns.get(turn_id)

    def get_snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of transcripts, tool calls, HITL, and latencies."""
        latencies = [
            self._turns[tid].to_dict() for tid in self._turn_order if tid in self._turns
        ]
        return {
            "status": self._status,
            "transcripts": [item.to_dict() for item in self._transcripts],
            "tool_calls": [item.to_dict() for item in self._tool_calls],
            "pending_hitl": copy.deepcopy(self._pending_hitl),
            "latencies": latencies,
        }

    def clear(self) -> None:
        """Clear all stored telemetry history."""
        self._turns.clear()
        self._turn_order.clear()
        self._turn_starts.clear()
        self._stage_starts.clear()
        self._active_turn_id = None
        self._transcripts.clear()
        self._tool_calls.clear()
        self._tool_calls_by_id.clear()
        self._pending_hitl = None
        self._status = "idle"
