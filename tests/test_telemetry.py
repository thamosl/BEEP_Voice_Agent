"""Unit tests for telemetry tracking and Pipecat LangGraphLLMService."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from assistant.agent.hitl import HITLGuardrail
from assistant.telemetry import TelemetryTracker
from assistant.voice.langgraph_llm import LangGraphLLMService, ThinkStreamFilter


class _RecordingSink(FrameProcessor):
    """Downstream test processor that captures all pushed frames."""

    def __init__(self) -> None:
        super().__init__(enable_direct_mode=True)
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.frames.append(frame)


@pytest.mark.asyncio
async def test_telemetry_turn_latency_and_subscribers() -> None:
    tracker = TelemetryTracker()
    received: list[dict[str, Any]] = []
    sync_received: list[dict[str, Any]] = []

    async def async_sub(event: dict[str, Any]) -> None:
        received.append(event)

    def broken_sub(_event: dict[str, Any]) -> None:
        raise RuntimeError("subscriber failure should be isolated")

    def sync_sub(event: dict[str, Any]) -> None:
        sync_received.append(event)

    unsub_async = tracker.subscribe(async_sub)
    tracker.subscribe(broken_sub)
    tracker.subscribe(sync_sub)

    turn_id = tracker.start_turn("turn-1")
    tracker.record_stage_ms(turn_id, "stt", 120.5)
    tracker.start_stage(turn_id, "llm")
    await asyncio.sleep(0.015)
    llm_elapsed = tracker.stop_stage(turn_id, "llm")
    assert llm_elapsed is not None and llm_elapsed >= 5.0

    # Tool latencies accumulate across calls in the same turn.
    tracker.record_stage_ms(turn_id, "tool", 40.0, accumulate=True)
    tracker.record_stage_ms(turn_id, "tool", 60.0, accumulate=True)
    tracker.record_stage_ms(turn_id, "tts", 85.0)

    latency = await tracker.finish_turn(turn_id)
    assert latency.stt_ms == 120.5
    assert latency.tool_ms == 100.0
    assert latency.tts_ms == 85.0
    assert latency.total_ms is not None and latency.total_ms > 0.0

    assert len(received) == 1
    assert received[0]["type"] == "latency"
    assert received[0]["turn_id"] == "turn-1"
    assert received[0]["tool_ms"] == 100.0
    assert len(sync_received) == 1

    unsub_async()
    await tracker.record_transcript("user", "Hello", turn_id=turn_id)
    assert len(received) == 1
    assert len(sync_received) == 2

    # Bound-method unsubscribe must match by equality (cb != callback), not identity.
    class _BoundConsumer:
        def __init__(self) -> None:
            self.items: list[dict[str, Any]] = []

        async def handle(self, event: dict[str, Any]) -> None:
            self.items.append(event)

    consumer = _BoundConsumer()
    tracker.subscribe(consumer.handle)
    await tracker.record_transcript("user", "First", turn_id=turn_id)
    tracker.unsubscribe(consumer.handle)
    await tracker.record_transcript("user", "Second", turn_id=turn_id)
    assert len(consumer.items) == 1


@pytest.mark.asyncio
async def test_telemetry_tool_calls_transcripts_and_snapshot() -> None:
    tracker = TelemetryTracker()
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    tracker.subscribe(on_event)

    turn_id = tracker.start_turn("t-42")
    token = tracker.set_active_turn_context(turn_id)
    try:
        await tracker.record_transcript("user", "Check my schedule")
        call = await tracker.record_tool_call(
            "list_events",
            {"date_range": "today"},
            server="google_workspace",
        )
        assert call.turn_id == "t-42"
        assert call.status == "RUNNING"

        updated = await tracker.update_tool_call(
            call.call_id,
            status="DONE",
            result="2 meetings",
            duration_ms=42.25,
        )
        assert updated is not None
        assert updated.status == "DONE"
        assert updated.duration_ms == 42.25

        await tracker.record_transcript("assistant", "You have two meetings today.")
        await tracker.finish_turn(turn_id)
    finally:
        tracker.reset_active_turn_context(token)

    snapshot = tracker.get_snapshot()
    assert len(snapshot["transcripts"]) == 2
    assert snapshot["transcripts"][0]["role"] == "user"
    assert snapshot["transcripts"][1]["role"] == "assistant"
    assert len(snapshot["tool_calls"]) == 1
    assert snapshot["tool_calls"][0]["status"] == "DONE"
    assert len(snapshot["latencies"]) == 1
    assert snapshot["latencies"][0]["tool_ms"] == 42.25
    assert [e["type"] for e in events] == [
        "transcript",
        "tool_call",
        "tool_call",
        "transcript",
        "latency",
    ]


def test_think_stream_filter_strips_split_think_tags() -> None:
    filt = ThinkStreamFilter()
    chunks = [
        "<th",
        "ink>internal reasoning",
        " still thinking</th",
        "ink>Hello ",
        "world!<THINK>hidden</think>!",
    ]
    out = "".join(filt.feed(c) for c in chunks) + filt.flush()
    assert out == "Hello world!!"


@pytest.mark.asyncio
async def test_langgraph_llm_service_emits_frames_and_strips_think() -> None:
    class _StreamingAgent:
        async def astream(self, inputs: dict[str, Any], stream_mode: str = "messages"):
            assert stream_mode == "messages"
            assert any(m.content == "What is 2 plus 2?" for m in inputs["messages"])
            yield (AIMessageChunk(content="<think>2+2=4</think>"), {"langgraph_node": "agent"})
            yield (ToolMessage(content="ignored", tool_call_id="1"), {"langgraph_node": "tools"})
            yield (AIMessageChunk(content="Two plus two "), {"langgraph_node": "agent"})
            yield (AIMessageChunk(content="is four."), {"langgraph_node": "agent"})

    tracker = TelemetryTracker()
    service = LangGraphLLMService(
        agent=_StreamingAgent(),
        telemetry=tracker,
        enable_direct_mode=True,
    )
    sink = _RecordingSink()
    service.link(sink)

    context = LLMContext(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is 2 plus 2?"},
        ]
    )
    await service.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)

    assert isinstance(sink.frames[0], LLMFullResponseStartFrame)
    assert isinstance(sink.frames[-1], LLMFullResponseEndFrame)
    text_frames = [f.text for f in sink.frames if isinstance(f, LLMTextFrame)]
    assert "".join(text_frames) == "Two plus two is four."
    assert "<think>" not in "".join(text_frames)

    snap = tracker.get_snapshot()
    assert len(snap["transcripts"]) == 2
    assert snap["transcripts"][0]["text"] == "What is 2 plus 2?"
    assert snap["transcripts"][1]["text"] == "Two plus two is four."
    assert len(snap["latencies"]) == 1
    assert snap["latencies"][0]["llm_ms"] >= 0.0


@pytest.mark.asyncio
async def test_langgraph_llm_service_handles_interruption() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class _SlowAgent:
        async def ainvoke(self, _inputs: dict[str, Any]) -> dict[str, Any]:
            started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return {"messages": [AIMessage(content="Should never emit")]}

    tracker = TelemetryTracker()
    service = LangGraphLLMService(
        agent=_SlowAgent(),
        telemetry=tracker,
        enable_direct_mode=True,
    )
    sink = _RecordingSink()
    service.link(sink)

    context = LLMContext([{"role": "user", "content": "Tell me a long story"}])
    turn_task = asyncio.create_task(
        service.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)
    )
    await started.wait()

    await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
    await turn_task

    assert cancelled.is_set()
    text_frames = [f.text for f in sink.frames if isinstance(f, LLMTextFrame)]
    assert text_frames == []
    assert any(isinstance(f, LLMFullResponseEndFrame) for f in sink.frames)
    assert any(isinstance(f, InterruptionFrame) for f in sink.frames)


@pytest.mark.asyncio
async def test_langgraph_llm_service_routes_hitl_confirmation_without_agent() -> None:
    executed_payloads: list[dict[str, Any]] = []

    async def _send_exec(args: dict[str, Any]) -> str:
        executed_payloads.append(args)
        return "Message sent to Alex."

    class _NeverCalledAgent:
        async def ainvoke(self, _inputs: dict[str, Any]) -> dict[str, Any]:
            raise AssertionError("Agent should not be invoked for HITL confirmation phrase")

    tracker = TelemetryTracker()
    guardrail = HITLGuardrail(telemetry=tracker)
    await guardrail.intercept(
        "send_message",
        {"recipient": "Alex", "message": "Running 5 minutes late"},
        executor=_send_exec,
        server="whatsapp",
    )

    service = LangGraphLLMService(
        agent=_NeverCalledAgent(),
        guardrail=guardrail,
        telemetry=tracker,
        enable_direct_mode=True,
    )
    sink = _RecordingSink()
    service.link(sink)

    context = LLMContext([{"role": "user", "content": "Yes, confirm."}])
    await service.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)

    assert executed_payloads == [{"recipient": "Alex", "message": "Running 5 minutes late"}]
    assert not guardrail.has_pending
    text_frames = [f.text for f in sink.frames if isinstance(f, LLMTextFrame)]
    assert "Message sent to Alex." in "".join(text_frames)


@pytest.mark.asyncio
async def test_langgraph_llm_service_start_stop_and_ainvoke_fallback() -> None:
    class _InvokeOnlyAgent:
        async def ainvoke(self, _inputs: dict[str, Any]) -> dict[str, Any]:
            return {"messages": [AIMessage(content="<think>plan</think>All set.")]}

    tracker = TelemetryTracker()
    service = LangGraphLLMService(
        agent=_InvokeOnlyAgent(),
        telemetry=tracker,
        system_instruction="Be brief.",
        enable_direct_mode=True,
    )
    sink = _RecordingSink()
    service.link(sink)

    await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    service.settings.validate_complete()

    context = LLMContext([{"role": "user", "content": "Status?"}])
    await service.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)
    await service.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)

    text_frames = [f.text for f in sink.frames if isinstance(f, LLMTextFrame)]
    assert "".join(text_frames) == "All set."
    assert any(isinstance(f, StartFrame) for f in sink.frames)
    assert any(isinstance(f, EndFrame) for f in sink.frames)


@pytest.mark.asyncio
async def test_langgraph_llm_service_pipeline_worker_interruption_no_timeout() -> None:
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker

    started = asyncio.Event()
    cancelled = asyncio.Event()

    class _SlowStreamingAgent:
        async def astream(self, _inputs: dict[str, Any], stream_mode: str = "messages"):
            started.set()
            try:
                await asyncio.sleep(5.0)
                yield (AIMessageChunk(content="late"), {})
            except asyncio.CancelledError:
                cancelled.set()
                raise

    service = LangGraphLLMService(agent=_SlowStreamingAgent())
    pipeline = Pipeline([service])
    worker = PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True))
    runner = PipelineRunner(handle_sigint=False)

    run_task = asyncio.create_task(runner.run(worker))
    await asyncio.sleep(0.05)
    await worker.queue_frame(
        LLMContextFrame(LLMContext([{"role": "user", "content": "hi"}]))
    )
    await asyncio.wait_for(started.wait(), timeout=2.0)
    await worker.queue_frame(InterruptionFrame())
    await asyncio.sleep(0.15)
    await worker.queue_frame(EndFrame())
    await asyncio.wait_for(run_task, timeout=3.0)

    assert cancelled.is_set()


