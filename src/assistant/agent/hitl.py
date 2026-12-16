"""Human-in-the-Loop (HITL) PendingAction store and write-tool guardrail."""

from __future__ import annotations

import asyncio
import copy
import inspect
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.tools import BaseTool, StructuredTool

from assistant.telemetry import TelemetryTracker

DEFAULT_WRITE_TOOLS: frozenset[str] = frozenset({"create_event", "send_message", "send_email"})

ToolExecutor = Callable[..., Any]

_CONFIRM_RE = re.compile(r"^yes\s+confirm(?:\s+please)?$")
_CANCEL_RE = re.compile(
    r"^(?:"
    r"no|cancel|abort|stop|reject|skip|"
    r"never\s*mind|dont|do\s+not|"
    r"no\s+cancel|no\s+thanks|"
    r"(?:cancel|skip|forget)\s+(?:it|that|this|action)|"
    r"(?:dont|do\s+not)\s+(?:confirm|send|create|do\s+it)"
    r")$"
)


def _normalize_phrase(text: str) -> str:
    """Lowercase, strip apostrophes, replace punctuation with spaces, and collapse whitespace."""
    if not text:
        return ""
    cleaned = re.sub(r"['’]", "", text.lower())
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return " ".join(cleaned.split())


def is_confirm_phrase(text: str) -> bool:
    """Return True if text matches the explicit confirmation phrase ('Yes, confirm')."""
    normalized = _normalize_phrase(text)
    if not normalized:
        return False
    return bool(_CONFIRM_RE.fullmatch(normalized))


def is_cancel_phrase(text: str) -> bool:
    """Return True if text matches an explicit cancellation phrase."""
    normalized = _normalize_phrase(text)
    if not normalized:
        return False
    return bool(_CANCEL_RE.fullmatch(normalized))


def _format_result_preview(result: Any, max_len: int = 240) -> str:
    """Format a tool execution result into a concise string preview."""
    if isinstance(result, list):
        parts: list[str] = []
        for item in result:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        text = " ".join(p for p in parts if p).strip()
    else:
        text = str(result).strip()
    if len(text) > max_len:
        return f"{text[:max_len - 3]}..."
    return text


async def _invoke_executor(executor: ToolExecutor, args: dict[str, Any]) -> Any:
    """Invoke a sync/async callable or LangChain BaseTool with action args."""
    if isinstance(executor, BaseTool):
        return await executor.ainvoke(dict(args))

    # Inspect parameter signature so both fn(args_dict) and fn(**kwargs) work cleanly.
    try:
        sig = inspect.signature(executor)
        params = list(sig.parameters.values())
    except (TypeError, ValueError):
        params = []

    if len(params) == 1 and params[0].kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ) and params[0].name not in args:
        outcome = executor(dict(args))
    elif any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        outcome = executor(**args)
    elif params and all(p.name in args or p.default is not inspect.Parameter.empty for p in params):
        outcome = executor(**args)
    else:
        outcome = executor(dict(args))

    if inspect.isawaitable(outcome):
        return await outcome
    return outcome


@dataclass
class PendingAction:
    """A write tool call paused pending explicit user confirmation."""

    action_id: str
    tool_name: str
    args: dict[str, Any]
    description: str
    server: str | None = None
    call_id: str | None = None
    turn_id: str | None = None
    status: Literal["AWAITING_CONFIRM", "CONFIRMED", "CANCELLED", "EXPIRED", "FAILED"] = (
        "AWAITING_CONFIRM"
    )
    created_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    executor: ToolExecutor | None = field(default=None, repr=False, compare=False)

    def is_expired(self, now: float | None = None) -> bool:
        """Return True if this action has a TTL and has expired."""
        if self.expires_at is None:
            return False
        current = time.time() if now is None else now
        return current >= self.expires_at

    def to_dict(self) -> dict[str, Any]:
        """Serialize pending action metadata without non-JSON executor state."""
        return {
            "action_id": self.action_id,
            "tool_name": self.tool_name,
            "args": copy.deepcopy(self.args),
            "summary": self.description,
            "description": self.description,
            "server": self.server,
            "call_id": self.call_id,
            "turn_id": self.turn_id,
            "status": self.status,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "prompt": 'Say "Yes, confirm" to execute or "Cancel" to abort.',
        }


@dataclass
class HITLDecisionResult:
    """Result of confirming, cancelling, or evaluating a pending HITL action."""

    status: Literal["CONFIRMED", "CANCELLED", "EXPIRED", "FAILED", "NONE"]
    action: PendingAction | None = None
    output: Any = None
    message: str = ""
    error: str | None = None


class HITLGuardrail:
    """Intercepts configured write tools and requires spoken 'Yes, confirm' before execution."""

    def __init__(
        self,
        *,
        write_tools: Iterable[str] = DEFAULT_WRITE_TOOLS,
        telemetry: TelemetryTracker | None = None,
        ttl_seconds: float | None = 120.0,
    ) -> None:
        self.write_tools: frozenset[str] = frozenset(write_tools)
        self._telemetry = telemetry
        self._ttl_seconds = ttl_seconds
        self._pending: dict[str, PendingAction] = {}
        self._latest_id: str | None = None
        self.history: list[PendingAction] = []

    def requires_confirmation(self, tool_name: str) -> bool:
        """Return True if the tool is a guarded write action."""
        return tool_name in self.write_tools

    @staticmethod
    def describe_action(tool_name: str, args: Mapping[str, Any]) -> str:
        """Create a concise human-readable description of a pending write action."""
        if tool_name == "create_event":
            summary = args.get("summary") or "Untitled event"
            start = args.get("start_iso") or args.get("start") or ""
            return (
                f"Create calendar event '{summary}' at {start}".strip()
                if start
                else f"Create calendar event '{summary}'"
            )
        if tool_name == "send_message":
            recipient = args.get("recipient") or args.get("chat_jid") or "recipient"
            msg = str(args.get("message") or "")
            preview = f"{msg[:60]}..." if len(msg) > 60 else msg
            return f"Send WhatsApp message to '{recipient}': '{preview}'"
        if tool_name == "send_email":
            recipient = args.get("to") or args.get("recipient") or "recipient"
            subject = args.get("subject") or "(no subject)"
            return f"Send email to '{recipient}' with subject '{subject}'"
        arg_summary = ", ".join(f"{k}={v!r}" for k, v in args.items())
        return f"Execute {tool_name}({arg_summary})"

    def _prune_expired(self) -> None:
        now = time.time()
        expired_ids = [
            aid for aid, action in self._pending.items() if action.is_expired(now)
        ]
        for aid in expired_ids:
            action = self._pending.pop(aid)
            action.status = "EXPIRED"
            self.history.append(action)
            if self._latest_id == aid:
                self._latest_id = next(reversed(self._pending), None)

    def get_pending(self, action_id: str | None = None) -> PendingAction | None:
        """Return the requested or latest active PendingAction, or None."""
        self._prune_expired()
        target_id = action_id or self._latest_id
        if target_id is None:
            return None
        return self._pending.get(target_id)

    @property
    def has_pending(self) -> bool:
        """Return True if at least one active PendingAction awaits confirmation."""
        return self.get_pending() is not None

    def list_pending(self) -> list[PendingAction]:
        """Return all active non-expired pending actions."""
        self._prune_expired()
        return list(self._pending.values())

    @staticmethod
    def format_confirmation_instruction(action: PendingAction) -> str:
        """Return the guardrail message instructing the LLM to ask for 'Yes, confirm'."""
        return (
            f"CONFIRMATION_REQUIRED (action_id={action.action_id}): "
            f"{action.description}. This action has NOT been executed yet. "
            'Please ask the user clearly to say "Yes, confirm" to proceed, '
            'or "Cancel" to abort.'
        )

    async def request_confirmation(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        executor: ToolExecutor | None = None,
        *,
        server: str | None = None,
        call_id: str | None = None,
        turn_id: str | None = None,
        description: str | None = None,
    ) -> PendingAction:
        """Store a PendingAction without executing it and notify telemetry."""
        self._prune_expired()
        action_id = f"hitl-{uuid.uuid4().hex[:10]}"
        now = time.time()
        expires_at = (now + self._ttl_seconds) if self._ttl_seconds is not None else None
        desc = description or self.describe_action(tool_name, args)
        cid = call_id or f"call-{uuid.uuid4().hex[:10]}"

        action = PendingAction(
            action_id=action_id,
            tool_name=tool_name,
            args=copy.deepcopy(dict(args)),
            description=desc,
            server=server,
            call_id=cid,
            turn_id=turn_id,
            created_at=now,
            expires_at=expires_at,
            executor=executor,
        )
        self._pending[action_id] = action
        self._latest_id = action_id

        if self._telemetry is not None:
            updated = await self._telemetry.update_tool_call(
                cid,
                status="AWAITING_CONFIRM",
                summary=desc,
            )
            if updated is None:
                await self._telemetry.record_tool_call(
                    tool_name,
                    action.args,
                    call_id=cid,
                    status="AWAITING_CONFIRM",
                    turn_id=turn_id,
                    server=server,
                    summary=desc,
                )
            await self._telemetry.set_pending_hitl(action.to_dict())

        return action

    async def intercept(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        executor: ToolExecutor | None = None,
        *,
        server: str | None = None,
        call_id: str | None = None,
        turn_id: str | None = None,
        description: str | None = None,
    ) -> tuple[bool, str]:
        """Intercept a tool call if it requires confirmation.

        Returns:
            Tuple of (intercepted, instruction_message). If intercepted is False,
            the caller may proceed with executing the tool normally.
        """
        if not self.requires_confirmation(tool_name):
            return False, ""

        action = await self.request_confirmation(
            tool_name,
            args,
            executor=executor,
            server=server,
            call_id=call_id,
            turn_id=turn_id,
            description=description,
        )
        return True, self.format_confirmation_instruction(action)

    async def confirm_action(self, action_id: str | None = None) -> HITLDecisionResult:
        """Execute a pending action after explicit user confirmation."""
        action = self.get_pending(action_id)
        if action is None:
            return HITLDecisionResult(
                status="NONE",
                message="There is no pending action waiting for confirmation.",
            )

        self._pending.pop(action.action_id, None)
        if self._latest_id == action.action_id:
            self._latest_id = next(reversed(self._pending), None)

        if action.executor is None:
            action.status = "CONFIRMED"
            self.history.append(action)
            if self._telemetry is not None:
                if action.call_id:
                    await self._telemetry.update_tool_call(
                        action.call_id,
                        status="DONE",
                        result="Confirmed (no executor attached)",
                    )
                await self._telemetry.set_pending_hitl(
                    None,
                    outcome="confirmed",
                    action_id=action.action_id,
                    call_id=action.call_id,
                    tool_name=action.tool_name,
                )
            return HITLDecisionResult(
                status="CONFIRMED",
                action=action,
                message=f"Confirmed: {action.description}.",
            )

        started = time.perf_counter()
        if self._telemetry is not None and action.call_id:
            await self._telemetry.update_tool_call(
                action.call_id,
                status="RUNNING",
                summary=action.description,
            )

        try:
            output = await _invoke_executor(action.executor, action.args)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            action.status = "FAILED"
            self.history.append(action)
            if self._telemetry is not None:
                if action.call_id:
                    await self._telemetry.update_tool_call(
                        action.call_id,
                        status="ERROR",
                        error=str(exc),
                        duration_ms=elapsed_ms,
                    )
                await self._telemetry.set_pending_hitl(
                    None,
                    outcome="failed",
                    reason=str(exc),
                    action_id=action.action_id,
                    call_id=action.call_id,
                    tool_name=action.tool_name,
                )
            return HITLDecisionResult(
                status="FAILED",
                action=action,
                error=str(exc),
                message=f"I tried to execute that action, but it failed: {exc}",
            )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        action.status = "CONFIRMED"
        self.history.append(action)
        preview = _format_result_preview(output)

        if self._telemetry is not None:
            if action.call_id:
                await self._telemetry.update_tool_call(
                    action.call_id,
                    status="DONE",
                    result=preview,
                    duration_ms=elapsed_ms,
                )
            await self._telemetry.set_pending_hitl(
                None,
                outcome="confirmed",
                action_id=action.action_id,
                call_id=action.call_id,
                tool_name=action.tool_name,
            )

        spoken = f"Confirmed. {preview}" if preview else f"Confirmed: {action.description}."
        return HITLDecisionResult(
            status="CONFIRMED",
            action=action,
            output=output,
            message=spoken,
        )

    async def cancel_action(
        self,
        action_id: str | None = None,
        *,
        reason: str = "Cancelled by user",
    ) -> HITLDecisionResult:
        """Cancel a pending action without executing it."""
        action = self.get_pending(action_id)
        if action is None:
            return HITLDecisionResult(
                status="NONE",
                message="There is no pending action to cancel.",
            )

        self._pending.pop(action.action_id, None)
        if self._latest_id == action.action_id:
            self._latest_id = next(reversed(self._pending), None)

        action.status = "CANCELLED"
        self.history.append(action)

        if self._telemetry is not None:
            if action.call_id:
                await self._telemetry.update_tool_call(
                    action.call_id,
                    status="ERROR",
                    error=reason,
                )
            await self._telemetry.set_pending_hitl(
                None,
                outcome="cancelled",
                reason=reason,
                action_id=action.action_id,
                call_id=action.call_id,
                tool_name=action.tool_name,
            )

        return HITLDecisionResult(
            status="CANCELLED",
            action=action,
            message="Okay, I cancelled that action.",
        )

    async def handle_user_utterance(self, text: str) -> tuple[bool, str]:
        """Handle confirmation or cancellation utterances if an action is pending.

        Returns:
            (handled, response_message). If handled is False, the caller should
            route the utterance normally to the LLM/agent.
        """
        if not self.has_pending:
            return False, ""
        if is_confirm_phrase(text):
            decision = await self.confirm_action()
            return True, decision.message
        if is_cancel_phrase(text):
            decision = await self.cancel_action()
            return True, decision.message
        return False, ""


def wrap_tool_with_hitl(
    tool: BaseTool,
    guardrail: HITLGuardrail,
    telemetry: TelemetryTracker | None = None,
    *,
    server_name: str | None = None,
) -> BaseTool:
    """Wrap a LangChain BaseTool with HITL confirmation gating and telemetry tracking."""
    effective_telemetry = telemetry or guardrail._telemetry
    resolved_server = server_name or (tool.metadata or {}).get("server_name")

    async def _execute_underlying(args: dict[str, Any]) -> Any:
        return await tool.ainvoke(args)

    async def _wrapped_coro(**arguments: Any) -> Any:
        call_id = f"call-{uuid.uuid4().hex[:10]}"
        turn_id = effective_telemetry.active_turn_id if effective_telemetry else None

        if guardrail.requires_confirmation(tool.name):
            _, instruction = await guardrail.intercept(
                tool.name,
                arguments,
                executor=_execute_underlying,
                server=resolved_server,
                call_id=call_id,
                turn_id=turn_id,
            )
            return instruction

        started = time.perf_counter()
        if effective_telemetry is not None:
            await effective_telemetry.record_tool_call(
                tool.name,
                arguments,
                call_id=call_id,
                status="RUNNING",
                turn_id=turn_id,
                server=resolved_server,
            )

        try:
            result = await _execute_underlying(arguments)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if effective_telemetry is not None:
                await effective_telemetry.update_tool_call(
                    call_id,
                    status="ERROR",
                    error=str(exc),
                    duration_ms=elapsed_ms,
                )
            raise

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if effective_telemetry is not None:
            await effective_telemetry.update_tool_call(
                call_id,
                status="DONE",
                result=_format_result_preview(result),
                duration_ms=elapsed_ms,
            )
        return result

    meta = copy.deepcopy(tool.metadata) if tool.metadata else {}
    meta["_hitl_wrapped"] = True

    return StructuredTool(
        name=tool.name,
        description=tool.description or "",
        args_schema=tool.args_schema,
        coroutine=_wrapped_coro,
        response_format="content",
        metadata=meta,
        handle_tool_error=tool.handle_tool_error,
    )


def wrap_tools_with_hitl(
    tools: Sequence[BaseTool],
    guardrail: HITLGuardrail,
    telemetry: TelemetryTracker | None = None,
    *,
    server_lookup: Mapping[str, str] | None = None,
) -> list[BaseTool]:
    """Wrap a sequence of LangChain tools with HITL gating and telemetry."""
    wrapped: list[BaseTool] = []
    for tool in tools:
        server = server_lookup.get(tool.name) if server_lookup else None
        wrapped.append(
            wrap_tool_with_hitl(
                tool,
                guardrail,
                telemetry=telemetry,
                server_name=server,
            )
        )
    return wrapped
