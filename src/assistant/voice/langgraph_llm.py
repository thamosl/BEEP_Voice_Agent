"""Custom Pipecat LLMService bridging LLMContext frames to LangGraph, Cache, Memory, and Rate Limit."""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable, Sequence
from contextlib import aclosing
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage
from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext, standard_message_text
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings

from assistant.agent.graph import strip_think_tags
from assistant.agent.hitl import HITLGuardrail
from assistant.telemetry import TelemetryTracker

if TYPE_CHECKING:
    from assistant.memory.cache import ResponseCache
    from assistant.memory.user_memory import UserMemoryManager
    from assistant.storage.rate_limit import RateLimiter

_TURN_USER_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "assistant_turn_user_id", default=None
)


def get_turn_user_id() -> str | None:
    """Return the per-task user ID bound during an active turn, if any."""
    return _TURN_USER_ID.get()


class ThinkStreamFilter:
    """Incremental streaming filter that strips `<think>...</think>` blocks across chunks."""

    _OPEN_TAG = "<think>"
    _CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._buffer = ""
        self._in_think = False

    def feed(self, chunk: str) -> str:
        """Process a streamed text chunk and return only safe non-thinking text."""
        if not chunk:
            return ""
        self._buffer += chunk
        output: list[str] = []

        while self._buffer:
            lower = self._buffer.lower()
            if self._in_think:
                end_idx = lower.find(self._CLOSE_TAG)
                if end_idx != -1:
                    self._buffer = self._buffer[end_idx + len(self._CLOSE_TAG) :]
                    self._in_think = False
                    continue
                keep = len(self._CLOSE_TAG) - 1
                if len(self._buffer) > keep:
                    self._buffer = self._buffer[-keep:]
                break

            start_idx = lower.find(self._OPEN_TAG)
            if start_idx != -1:
                if start_idx > 0:
                    output.append(self._buffer[:start_idx])
                self._buffer = self._buffer[start_idx + len(self._OPEN_TAG) :]
                self._in_think = True
                continue

            hold = 0
            max_prefix = min(len(self._buffer), len(self._OPEN_TAG) - 1)
            for size in range(max_prefix, 0, -1):
                if self._OPEN_TAG.startswith(lower[-size:]):
                    hold = size
                    break
            if hold:
                if len(self._buffer) > hold:
                    output.append(self._buffer[:-hold])
                    self._buffer = self._buffer[-hold:]
                break

            output.append(self._buffer)
            self._buffer = ""

        return "".join(output)

    def flush(self) -> str:
        """Flush any remaining buffered non-thinking text at stream end."""
        if self._in_think:
            self._buffer = ""
            self._in_think = False
            return ""
        remaining = self._buffer
        self._buffer = ""
        return remaining


def _extract_message_text(content: Any) -> str:
    """Normalize LangChain message content (string or content blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return ""


def context_to_langchain_messages(
    context: LLMContext,
    *,
    system_instruction: str | None = None,
) -> tuple[list[BaseMessage], str]:
    """Convert Pipecat LLMContext messages into LangChain messages and latest user text."""
    lc_messages: list[BaseMessage] = []
    last_user_text = ""

    for msg in context.get_messages():
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).strip().lower()
        text = standard_message_text(msg)
        if not text:
            continue
        if role in ("system", "developer"):
            lc_messages.append(SystemMessage(content=text))
        elif role == "user":
            lc_messages.append(HumanMessage(content=text))
            last_user_text = text
        elif role == "assistant":
            lc_messages.append(AIMessage(content=text))

    if system_instruction and (
        not lc_messages or not isinstance(lc_messages[0], SystemMessage)
    ):
        lc_messages.insert(0, SystemMessage(content=system_instruction))

    return lc_messages, last_user_text


class LangGraphLLMService(LLMService):
    """Pipecat LLMService routing conversation turns through LangGraph, cache, memory, and rate limit."""

    Settings = LLMSettings
    _settings: LLMSettings

    def __init__(
        self,
        *,
        agent: Any,
        guardrail: HITLGuardrail | None = None,
        telemetry: TelemetryTracker | None = None,
        rate_limiter: RateLimiter | None = None,
        response_cache: ResponseCache | None = None,
        memory_manager: UserMemoryManager | None = None,
        user_id_getter: Callable[[], str | None] | None = None,
        default_user_id: str | None = None,
        model: str = "openai/gpt-oss-120b",
        temperature: float = 0.2,
        system_instruction: str | None = None,
        settings: LLMSettings | None = None,
        **kwargs: Any,
    ) -> None:
        default_settings = LLMSettings(
            model=model,
            system_instruction=system_instruction,
            temperature=temperature,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(settings=default_settings, **kwargs)
        self._agent = agent
        self._guardrail = guardrail
        self._telemetry = telemetry or (
            guardrail._telemetry if guardrail and guardrail._telemetry else TelemetryTracker()
        )
        self._rate_limiter = rate_limiter
        self._response_cache = response_cache
        self._memory_manager = memory_manager
        self._user_id_getter = user_id_getter
        self._default_user_id = default_user_id
        self._active_turn_task: asyncio.Task[Any] | None = None
        self._interrupted = False

    def can_generate_metrics(self) -> bool:
        """Enable Pipecat TTFB, TTFAT, and processing metrics on this service."""
        return True

    @property
    def telemetry(self) -> TelemetryTracker:
        """Return the TelemetryTracker used by this service."""
        return self._telemetry

    @property
    def guardrail(self) -> HITLGuardrail | None:
        """Return the HITLGuardrail attached to this service, if any."""
        return self._guardrail

    def resolve_user_id(self) -> str | None:
        """Resolve the active user ID from turn context, getter callback, or default fallback."""
        scoped = _TURN_USER_ID.get()
        if scoped:
            return scoped
        if self._user_id_getter is not None:
            uid = self._user_id_getter()
            if uid:
                return uid
        return self._default_user_id

    async def _handle_interruptions(self, frame: InterruptionFrame) -> None:
        """Cancel any active LangGraph inference task when the user interrupts."""
        self._interrupted = True
        if self._active_turn_task is not None and not self._active_turn_task.done():
            self._active_turn_task.cancel()
        await super()._handle_interruptions(frame)

    async def _invoke_agent_text(self, lc_messages: list[BaseMessage]) -> str:
        """Run a non-streaming invoke against the LangGraph agent and extract reply text."""
        result = await self._agent.ainvoke({"messages": lc_messages})
        if isinstance(result, dict):
            messages = result.get("messages") or []
            for msg in reversed(messages):
                if isinstance(msg, AIMessage):
                    return strip_think_tags(_extract_message_text(msg.content))
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    return strip_think_tags(str(msg.get("content", "")))
        return strip_think_tags(str(result)) if result is not None else ""

    async def _stream_agent_response(self, lc_messages: list[BaseMessage]) -> str:
        """Stream agent tokens if supported, otherwise fall back to ainvoke."""
        astream_fn = getattr(self._agent, "astream", None)
        if callable(astream_fn):
            stream_obj = astream_fn({"messages": lc_messages}, stream_mode="messages")
            if hasattr(stream_obj, "__aiter__"):
                think_filter = ThinkStreamFilter()
                emitted_parts: list[str] = []
                first_token = True

                async with aclosing(stream_obj) as stream_iter:
                    async for item in stream_iter:
                        if self._interrupted:
                            break
                        msg_chunk = item[0] if isinstance(item, tuple) else item
                        if not isinstance(msg_chunk, (AIMessage, AIMessageChunk)):
                            continue
                        if getattr(msg_chunk, "tool_calls", None) or getattr(
                            msg_chunk, "tool_call_chunks", None
                        ):
                            continue

                        raw_text = _extract_message_text(msg_chunk.content)
                        if not raw_text:
                            continue
                        safe_text = think_filter.feed(raw_text)
                        if not safe_text:
                            continue

                        if first_token:
                            await self.stop_ttfb_metrics()
                            first_token = False
                        emitted_parts.append(safe_text)
                        await self._push_llm_text(safe_text)

                if not self._interrupted:
                    tail = think_filter.flush()
                    if tail:
                        if first_token:
                            await self.stop_ttfb_metrics()
                            first_token = False
                        emitted_parts.append(tail)
                        await self._push_llm_text(tail)

                return "".join(emitted_parts).strip()

        text = await self._invoke_agent_text(lc_messages)
        if text and not self._interrupted:
            await self.stop_ttfb_metrics()
            await self._push_llm_text(text)
        return text

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> str | None:
        """Run one-shot out-of-band inference against the LangGraph agent."""
        effective_sys = system_instruction or (
            self._settings.system_instruction
            if isinstance(self._settings.system_instruction, str)
            else None
        )
        lc_messages, _ = context_to_langchain_messages(
            context, system_instruction=effective_sys
        )
        text = await self._invoke_agent_text(lc_messages)
        return text or None

    def _record_cache_and_memory(
        self,
        *,
        uid: str | None,
        user_text: str,
        assistant_text: str,
        turn_id: str,
        allow_cache_write: bool,
    ) -> None:
        if not uid or not user_text or not assistant_text:
            return
        pending_hitl = self._guardrail is not None and self._guardrail.has_pending
        if allow_cache_write and not pending_hitl and self._response_cache is not None:
            self._response_cache.set(uid, user_text, assistant_text)

        if self._memory_manager is not None:
            turn_info = self._memory_manager.record_turn(
                uid, user_text, assistant_text, turn_id=turn_id
            )
            extracted_prefs = turn_info.get("extracted_preferences") or []
            extracted_mems = turn_info.get("extracted_memories") or []
            if (extracted_prefs or extracted_mems) and self._response_cache is not None:
                self._response_cache.clear_user_cache(uid)

    async def run_chat_turn(
        self,
        user_text: str,
        *,
        user_id: str | None = None,
        history: Sequence[dict[str, str]] | None = None,
        skip_rate_limit: bool = False,
        publish_user_transcript: bool = True,
    ) -> dict[str, Any]:
        """Execute a non-audio text turn (used by dashboard /api/chat) through the full pipeline."""
        clean_text = (user_text or "").strip()
        uid = user_id or self.resolve_user_id()
        user_token = _TURN_USER_ID.set(uid)
        turn_id = self._telemetry.start_turn()
        turn_token = self._telemetry.set_active_turn_context(turn_id)
        self._telemetry.start_stage(turn_id, "llm")

        rate_limit_info: dict[str, Any] | None = None
        cache_hit = False
        rate_limited = False
        reply = ""

        try:
            if not clean_text:
                return {
                    "reply": "",
                    "cached": False,
                    "cache_hit": False,
                    "rate_limited": False,
                    "published": False,
                }

            if not skip_rate_limit and self._rate_limiter is not None:
                rate_key = f"user:{uid}" if uid else "user:anonymous"
                limit_res = self._rate_limiter.check(rate_key)
                rate_limit_info = limit_res.to_dict()
                if not limit_res.allowed:
                    rate_limited = True
                    wait_secs = max(1, int(round(limit_res.retry_after_secs)))
                    reply = (
                        f"You have reached the request rate limit. "
                        f"Please wait about {wait_secs} seconds and try again."
                    )
                    await self._telemetry.publish(
                        {"type": "rate_limit", "user_id": uid, **rate_limit_info}
                    )
                    return {
                        "reply": reply,
                        "turn_id": turn_id,
                        "cached": False,
                        "cache_hit": False,
                        "rate_limited": True,
                        "rate_limit": rate_limit_info,
                        "published": False,
                    }

            if publish_user_transcript:
                await self._telemetry.record_transcript(
                    "user", clean_text, turn_id=turn_id, is_final=True
                )

            if self._guardrail is not None and self._guardrail.has_pending:
                handled, hitl_reply = await self._guardrail.handle_user_utterance(clean_text)
                if handled:
                    reply = hitl_reply
                    published = False
                    if reply:
                        await self._telemetry.record_transcript(
                            "assistant", reply, turn_id=turn_id, is_final=True
                        )
                        published = True
                        self._record_cache_and_memory(
                            uid=uid,
                            user_text=clean_text,
                            assistant_text=reply,
                            turn_id=turn_id,
                            allow_cache_write=False,
                        )
                    return {
                        "reply": reply,
                        "turn_id": turn_id,
                        "cached": False,
                        "cache_hit": False,
                        "rate_limited": False,
                        "rate_limit": rate_limit_info,
                        "hitl_handled": True,
                        "published": published,
                    }

            if self._response_cache is not None and uid:
                cached = self._response_cache.get(uid, clean_text)
                if cached is not None and cached.response_text:
                    cache_hit = True
                    reply = cached.response_text
                    await self._telemetry.record_transcript(
                        "assistant", reply, turn_id=turn_id, is_final=True
                    )
                    self._record_cache_and_memory(
                        uid=uid,
                        user_text=clean_text,
                        assistant_text=reply,
                        turn_id=turn_id,
                        allow_cache_write=False,
                    )
                    await self._telemetry.publish(
                        {
                            "type": "cache",
                            "hit": True,
                            "user_id": uid,
                            **self._response_cache.stats(uid),
                        }
                    )
                    return {
                        "reply": reply,
                        "turn_id": turn_id,
                        "cached": True,
                        "cache_hit": True,
                        "rate_limited": False,
                        "rate_limit": rate_limit_info,
                        "cache_stats": self._response_cache.stats(uid),
                        "published": True,
                    }

            lc_messages: list[BaseMessage] = []
            if isinstance(self._settings.system_instruction, str) and self._settings.system_instruction:
                lc_messages.append(SystemMessage(content=self._settings.system_instruction))
            if history:
                for item in history:
                    role = str(item.get("role", "")).strip().lower()
                    content = str(item.get("content", "")).strip()
                    if not content:
                        continue
                    if role == "user":
                        lc_messages.append(HumanMessage(content=content))
                    elif role == "assistant":
                        lc_messages.append(AIMessage(content=content))
            lc_messages.append(HumanMessage(content=clean_text))

            reply = await self._invoke_agent_text(lc_messages)
            published = False
            if reply:
                await self._telemetry.record_transcript(
                    "assistant", reply, turn_id=turn_id, is_final=True
                )
                published = True
                self._record_cache_and_memory(
                    uid=uid,
                    user_text=clean_text,
                    assistant_text=reply,
                    turn_id=turn_id,
                    allow_cache_write=True,
                )

            cache_stats = (
                self._response_cache.stats(uid)
                if self._response_cache is not None and uid
                else None
            )
            if cache_stats is not None:
                await self._telemetry.publish(
                    {"type": "cache", "hit": False, "user_id": uid, **cache_stats}
                )
            return {
                "reply": reply,
                "turn_id": turn_id,
                "cached": cache_hit,
                "cache_hit": cache_hit,
                "rate_limited": rate_limited,
                "rate_limit": rate_limit_info,
                "cache_stats": cache_stats,
                "published": published,
                "pending_hitl": (
                    self._guardrail.get_pending().to_dict()
                    if self._guardrail and self._guardrail.get_pending()
                    else None
                ),
            }
        finally:
            self._telemetry.stop_stage(turn_id, "llm")
            await self._telemetry.finish_turn(turn_id)
            self._telemetry.reset_active_turn_context(turn_token)
            _TURN_USER_ID.reset(user_token)

    async def _process_context(self, context: LLMContext) -> None:
        """Execute a single conversational turn via rate limit, HITL, cache, or LangGraph."""
        uid = self.resolve_user_id()
        user_token = _TURN_USER_ID.set(uid)
        turn_id = self._telemetry.active_turn_id or self._telemetry.start_turn()
        token = self._telemetry.set_active_turn_context(turn_id)
        self._telemetry.start_stage(turn_id, "llm")
        await self.start_ttfb_metrics()

        system_inst = (
            self._settings.system_instruction
            if isinstance(self._settings.system_instruction, str)
            else None
        )
        lc_messages, user_text = context_to_langchain_messages(
            context, system_instruction=system_inst
        )

        cancelled = False
        try:
            if user_text:
                await self._telemetry.record_transcript(
                    "user", user_text, turn_id=turn_id, is_final=True
                )

            if self._rate_limiter is not None:
                rate_key = f"user:{uid}" if uid else "user:anonymous"
                limit_res = self._rate_limiter.check(rate_key)
                if not limit_res.allowed:
                    wait_secs = max(1, int(round(limit_res.retry_after_secs)))
                    limit_msg = (
                        f"You have reached the request rate limit. "
                        f"Please wait about {wait_secs} seconds and try again."
                    )
                    await self.stop_ttfb_metrics()
                    if not self._interrupted:
                        await self._push_llm_text(limit_msg)
                        await self._telemetry.record_transcript(
                            "assistant", limit_msg, turn_id=turn_id, is_final=True
                        )
                    await self._telemetry.publish(
                        {"type": "rate_limit", "user_id": uid, **limit_res.to_dict()}
                    )
                    return

            if self._guardrail is not None and self._guardrail.has_pending and user_text:
                handled, hitl_reply = await self._guardrail.handle_user_utterance(user_text)
                if handled:
                    await self.stop_ttfb_metrics()
                    if hitl_reply and not self._interrupted:
                        await self._push_llm_text(hitl_reply)
                        await self._telemetry.record_transcript(
                            "assistant", hitl_reply, turn_id=turn_id, is_final=True
                        )
                        self._record_cache_and_memory(
                            uid=uid,
                            user_text=user_text,
                            assistant_text=hitl_reply,
                            turn_id=turn_id,
                            allow_cache_write=False,
                        )
                    return

            if self._response_cache is not None and uid and user_text:
                cached = self._response_cache.get(uid, user_text)
                if cached is not None and cached.response_text:
                    await self.stop_ttfb_metrics()
                    if not self._interrupted:
                        await self._push_llm_text(cached.response_text)
                        await self._telemetry.record_transcript(
                            "assistant", cached.response_text, turn_id=turn_id, is_final=True
                        )
                        self._record_cache_and_memory(
                            uid=uid,
                            user_text=user_text,
                            assistant_text=cached.response_text,
                            turn_id=turn_id,
                            allow_cache_write=False,
                        )
                    await self._telemetry.publish(
                        {
                            "type": "cache",
                            "hit": True,
                            "user_id": uid,
                            **self._response_cache.stats(uid),
                        }
                    )
                    return

            assistant_text = await self._stream_agent_response(lc_messages)
            if assistant_text and not self._interrupted:
                await self._telemetry.record_transcript(
                    "assistant", assistant_text, turn_id=turn_id, is_final=True
                )
                self._record_cache_and_memory(
                    uid=uid,
                    user_text=user_text,
                    assistant_text=assistant_text,
                    turn_id=turn_id,
                    allow_cache_write=True,
                )
                if self._response_cache is not None and uid:
                    await self._telemetry.publish(
                        {
                            "type": "cache",
                            "hit": False,
                            "user_id": uid,
                            **self._response_cache.stats(uid),
                        }
                    )
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            self._telemetry.stop_stage(turn_id, "llm")
            self._telemetry.reset_active_turn_context(token)
            _TURN_USER_ID.reset(user_token)
            if not cancelled:
                await self.stop_ttfb_metrics()
                await self._telemetry.finish_turn(turn_id)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Process incoming Pipecat frames and route LLMContextFrame turns."""
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            self._interrupted = False
            try:
                await self.push_frame(LLMFullResponseStartFrame())
                await self.start_processing_metrics()
                self._active_turn_task = asyncio.create_task(
                    self._process_context(frame.context)
                )
                await self._active_turn_task
            except asyncio.CancelledError:
                self._interrupted = True
                if self._active_turn_task is not None and not self._active_turn_task.done():
                    self._active_turn_task.cancel()
                    try:
                        await asyncio.wait_for(self._active_turn_task, timeout=0.2)
                    except (TimeoutError, asyncio.CancelledError, Exception):
                        pass
                logger.debug(f"{self}: Turn cancelled due to interruption.")
                current = asyncio.current_task()
                if current is not None and current.cancelling() > 0:
                    raise
            except Exception as exc:
                await self.push_error(
                    error_msg=f"Error during LangGraph completion: {exc}",
                    exception=exc,
                )
            finally:
                self._active_turn_task = None
                if not self._cancelling:
                    await self.stop_processing_metrics()
                    await self.push_frame(LLMFullResponseEndFrame())
        else:
            await self.push_frame(frame, direction)
