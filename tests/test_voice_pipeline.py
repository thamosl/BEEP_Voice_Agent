"""Tests for voice pipeline wiring, TelemetryObserver, DashboardHub bridge, and CLI flags."""

from __future__ import annotations

from typing import Any

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData, TTFAMetricsData, TTFBMetricsData
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from assistant import build_parser, main as cli_main
from assistant.config import Settings
from assistant.dashboard.server import DashboardHub
from assistant.telemetry import TelemetryTracker
from assistant.voice.langgraph_llm import LangGraphLLMService
from assistant.voice.pipeline import TelemetryObserver, build_voice_pipeline


class _DummyProcessor(FrameProcessor):
    pass


def test_missing_voice_keys_raises() -> None:
    settings = Settings(
        _env_file=None,
        deepgram_api_key="",
        groq_api_key="your_groq_api_key_here",
        cartesia_api_key="valid-test-key",
    )
    assert settings.missing_voice_keys() == ["DEEPGRAM_API_KEY", "GROQ_API_KEY"]
    with pytest.raises(ValueError, match="DEEPGRAM_API_KEY, GROQ_API_KEY"):
        settings.validate_voice_keys()


@pytest.mark.asyncio
async def test_build_voice_pipeline_simple_mode_wires_groq_and_observer() -> None:
    settings = Settings(
        _env_file=None,
        deepgram_api_key="dg-test-key",
        groq_api_key="gsk-test-key",
        cartesia_api_key="cart-test-key",
    )
    tracker = TelemetryTracker()
    hub = DashboardHub()
    pipeline, worker = build_voice_pipeline(
        settings,
        use_agent=False,
        telemetry=tracker,
        dashboard_hub=hub,
    )
    processor_names = [type(p).__name__ for p in pipeline.processors]

    assert "LocalAudioInputTransport" in processor_names
    assert "DeepgramSTTService" in processor_names
    assert "LLMUserAggregator" in processor_names
    assert "GroqLLMService" in processor_names
    assert "CartesiaTTSService" in processor_names
    assert "LocalAudioOutputTransport" in processor_names
    assert "LLMAssistantAggregator" in processor_names
    assert any(isinstance(obs, TelemetryObserver) for obs in worker._observer._observers)

    await tracker.record_transcript("user", "Hello simple mode")
    assert len(hub.get_state()["transcripts"]) == 1

    await worker.cancel()


@pytest.mark.asyncio
async def test_build_voice_pipeline_agent_mode_wires_langgraph_and_dashboard() -> None:
    settings = Settings(
        _env_file=None,
        deepgram_api_key="dg-test-key",
        groq_api_key="gsk-test-key",
        cartesia_api_key="cart-test-key",
    )
    tracker = TelemetryTracker()
    hub = DashboardHub()
    pipeline, worker = build_voice_pipeline(
        settings,
        use_agent=True,
        telemetry=tracker,
        dashboard_hub=hub,
    )
    processor_names = [type(p).__name__ for p in pipeline.processors]

    assert "LocalAudioInputTransport" in processor_names
    assert "DeepgramSTTService" in processor_names
    assert "LLMUserAggregator" in processor_names
    assert "LangGraphLLMService" in processor_names
    assert "CartesiaTTSService" in processor_names
    assert "LocalAudioOutputTransport" in processor_names
    assert "LLMAssistantAggregator" in processor_names
    assert any(isinstance(obs, TelemetryObserver) for obs in worker._observer._observers)

    await tracker.record_transcript("assistant", "Agent mode ready")
    assert hub.get_state()["transcripts"][0]["text"] == "Agent mode ready"

    await worker.cancel()


@pytest.mark.asyncio
async def test_telemetry_observer_records_metrics_status_and_simple_transcripts() -> None:
    tracker = TelemetryTracker()
    hub = DashboardHub()
    tracker.subscribe(hub.apublish)
    observer = TelemetryObserver(
        tracker,
        capture_transcripts=True,
        capture_llm_metrics=True,
    )

    src = _DummyProcessor()
    dst = _DummyProcessor()

    def _pushed(frame: object) -> FramePushed:
        return FramePushed(
            source=src,
            destination=dst,
            frame=frame,  # type: ignore[arg-type]
            direction=FrameDirection.DOWNSTREAM,
            timestamp=0,
        )

    await observer.on_push_frame(_pushed(UserStartedSpeakingFrame()))
    assert hub.get_state()["status"] == "listening"

    await observer.on_push_frame(
        _pushed(TranscriptionFrame(text="Hi there", user_id="u1", timestamp="0"))
    )
    await observer.on_push_frame(
        _pushed(
            MetricsFrame(
                data=[
                    ProcessingMetricsData(processor="DeepgramSTTService#0", value=0.11),
                    TTFBMetricsData(processor="GroqLLMService#0", value=0.22),
                    TTFAMetricsData(
                        processor="CartesiaTTSService#0",
                        ttfa=0.18,
                        ttfb=0.15,
                        leading_silence=0.03,
                    ),
                ]
            )
        )
    )
    await observer.on_push_frame(_pushed(LLMTextFrame("Hello! ")))
    await observer.on_push_frame(_pushed(LLMTextFrame("How can I help?")))
    await observer.on_push_frame(_pushed(LLMFullResponseEndFrame()))
    await observer.on_push_frame(_pushed(BotStartedSpeakingFrame()))
    assert hub.get_state()["status"] == "speaking"
    await observer.on_push_frame(_pushed(BotStoppedSpeakingFrame()))

    state = hub.get_state()
    assert state["status"] == "idle"
    assert [t["text"] for t in state["transcripts"]] == ["Hi there", "Hello! How can I help?"]
    assert len(state["latencies"]) == 1
    lat = state["latencies"][0]
    assert lat["stt_ms"] == pytest.approx(110.0)
    assert lat["llm_ms"] == pytest.approx(220.0)
    assert lat["tts_ms"] == pytest.approx(180.0)
    assert lat["total_ms"] > 0.0


@pytest.mark.asyncio
async def test_agent_mode_correlates_single_turn_stt_llm_tts_and_separates_next_turn() -> None:
    from langchain_core.messages import AIMessage

    class _TwoTurnAgent:
        async def ainvoke(self, inputs: dict[str, object]) -> dict[str, object]:
            last = inputs["messages"][-1].content  # type: ignore[index, union-attr]
            return {"messages": [AIMessage(content=f"Reply to: {last}")]}

    tracker = TelemetryTracker()
    hub = DashboardHub()
    tracker.subscribe(hub.apublish)

    observer = TelemetryObserver(
        tracker,
        capture_transcripts=False,
        capture_llm_metrics=False,
    )
    llm = LangGraphLLMService(
        agent=_TwoTurnAgent(),
        telemetry=tracker,
        enable_direct_mode=True,
    )
    src = _DummyProcessor()
    dst = _DummyProcessor()

    def _pushed(frame: object) -> FramePushed:
        return FramePushed(
            source=src,
            destination=dst,
            frame=frame,  # type: ignore[arg-type]
            direction=FrameDirection.DOWNSTREAM,
            timestamp=0,
        )

    for idx, prompt in enumerate(("Turn one", "Turn two"), start=1):
        await observer.on_push_frame(_pushed(UserStartedSpeakingFrame()))
        await observer.on_push_frame(
            _pushed(
                MetricsFrame(
                    data=[ProcessingMetricsData(processor="DeepgramSTTService#0", value=0.10 * idx)]
                )
            )
        )
        await observer.on_push_frame(_pushed(UserStoppedSpeakingFrame()))

        ctx = LLMContext([{"role": "user", "content": prompt}])
        await llm.process_frame(LLMContextFrame(ctx), FrameDirection.DOWNSTREAM)

        await observer.on_push_frame(
            _pushed(
                MetricsFrame(
                    data=[
                        TTFAMetricsData(
                            processor="CartesiaTTSService#0",
                            ttfa=0.15 * idx,
                            ttfb=0.12 * idx,
                            leading_silence=0.03 * idx,
                        )
                    ]
                )
            )
        )

    state = hub.get_state()
    assert len(state["latencies"]) == 2
    t1, t2 = state["latencies"]
    assert t1["turn_id"] != t2["turn_id"]
    assert t1["stt_ms"] == pytest.approx(100.0)
    assert t1["tts_ms"] == pytest.approx(150.0)
    assert t1["llm_ms"] >= 0.0
    assert t1["total_ms"] >= 250.0
    assert t2["stt_ms"] == pytest.approx(200.0)
    assert t2["tts_ms"] == pytest.approx(300.0)
    assert t2["total_ms"] >= 500.0
    assert [t["text"] for t in state["transcripts"]] == [
        "Turn one",
        "Reply to: Turn one",
        "Turn two",
        "Reply to: Turn two",
    ]


def test_cli_missing_keys_returns_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("DEEPGRAM_API_KEY", "GROQ_API_KEY", "CARTESIA_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("assistant.Settings", lambda: Settings(_env_file=None))
    assert cli_main([]) == 1


def test_cli_flag_parsing_and_help(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_parser()
    parsed = parser.parse_args(["--simple", "--no-dashboard", "--dashboard-port", "9001", "--verbose"])
    assert parsed.simple is True
    assert parsed.no_dashboard is True
    assert parsed.dashboard_port == 9001
    assert parsed.verbose is True

    captured: dict[str, object] = {}

    def _fake_run_sync(settings: Settings, **kwargs: object) -> None:
        captured["settings"] = settings
        captured.update(kwargs)

    monkeypatch.setattr("assistant.Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("assistant.run_sync", _fake_run_sync)

    rc = cli_main(["--simple", "--no-dashboard", "--dashboard-port", "9001"])
    assert rc == 0
    assert captured["use_agent"] is False
    assert captured["enable_dashboard"] is False
    assert captured["dashboard_port"] == 9001

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--simple" in help_text
    assert "--no-dashboard" in help_text
    assert "--dashboard-host" in help_text
    assert "--dashboard-port" in help_text
    assert "--no-os-tools" in help_text
    assert "--web-only" in help_text
    assert "--user-email" in help_text

    # Verify --no-os-tools, --web-only, and --dashboard-host forwarding
    captured.clear()
    rc2 = cli_main(
        ["--web-only", "--no-os-tools", "--dashboard-host", "0.0.0.0", "--dashboard-port", "8888"]
    )
    assert rc2 == 0
    assert captured["web_only"] is True
    assert captured["dashboard_host"] == "0.0.0.0"
    assert captured["dashboard_port"] == 8888
    assert captured["settings"].enable_os_tools is False  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_langgraph_llm_rate_limit_cache_hit_and_memory_persistence(tmp_path: Any) -> None:
    from langchain_core.messages import AIMessage
    from pipecat.frames.frames import LLMTextFrame

    from assistant.agent.graph import build_agent_graph
    from assistant.memory.cache import ResponseCache
    from assistant.memory.user_memory import UserMemoryManager
    from assistant.storage.auth import AuthService
    from assistant.storage.database import AssistantDatabase
    from assistant.storage.rate_limit import RateLimiter
    from assistant.voice.pipeline import create_storage_and_memory

    settings = Settings(
        _env_file=None,
        deepgram_api_key="dg-test",
        groq_api_key="gsk-test",
        cartesia_api_key="cart-test",
        assistant_db_path=str(tmp_path / "assistant.db"),
        rate_limit_requests=3,
        rate_limit_window_secs=60,
        cache_ttl_secs=300,
        cache_max_items=32,
        default_user_email="tester@gmail.com",
    )
    bundle = create_storage_and_memory(settings)
    try:
        assert bundle.default_user.email == "tester@gmail.com"
        uid = bundle.default_user.id

        call_count = 0

        class _CountingAgent:
            async def ainvoke(self, _inputs: dict[str, Any]) -> dict[str, Any]:
                nonlocal call_count
                call_count += 1
                return {"messages": [AIMessage(content="Python is a high-level programming language.")]}

        pushed_frames: list[Any] = []

        class _Sink(FrameProcessor):
            def __init__(self) -> None:
                super().__init__(enable_direct_mode=True)

            async def process_frame(self, frame: Any, direction: FrameDirection) -> None:
                await super().process_frame(frame, direction)
                pushed_frames.append(frame)

        llm = LangGraphLLMService(
            agent=_CountingAgent(),
            rate_limiter=bundle.rate_limiter,
            response_cache=bundle.response_cache,
            memory_manager=bundle.memory_manager,
            default_user_id=uid,
            enable_direct_mode=True,
        )
        llm.link(_Sink())

        # Turn 1: cache miss -> calls agent once and populates cache + history
        await llm.process_frame(
            LLMContextFrame(LLMContext([{"role": "user", "content": "What is Python?"}])),
            FrameDirection.DOWNSTREAM,
        )
        assert call_count == 1
        assert len(bundle.memory_manager.get_history(uid, limit=10)) == 2

        # Turn 2: normalized cache hit -> skips agent (call_count stays 1!)
        await llm.process_frame(
            LLMContextFrame(LLMContext([{"role": "user", "content": "what is python"}])),
            FrameDirection.DOWNSTREAM,
        )
        assert call_count == 1
        assert bundle.response_cache.stats(uid)["hits"] == 1

        # Turn 3: allowed (3rd request within limit=3)
        await llm.process_frame(
            LLMContextFrame(LLMContext([{"role": "user", "content": "Explain recursion."}])),
            FrameDirection.DOWNSTREAM,
        )
        assert call_count == 2

        # Turn 4: exceeds rate limit (4th request in window of 3) -> skips agent & emits rate-limit notice
        pushed_frames.clear()
        await llm.process_frame(
            LLMContextFrame(LLMContext([{"role": "user", "content": "Explain closures."}])),
            FrameDirection.DOWNSTREAM,
        )
        assert call_count == 2
        spoken = "".join(f.text for f in pushed_frames if isinstance(f, LLMTextFrame))
        assert "rate limit" in spoken.lower()

        # Reset rate limit and verify run_chat_turn integrates cleanly with Dashboard /api/chat
        bundle.rate_limiter.reset(f"user:{uid}")
        chat_res = await llm.run_chat_turn(
            "What is Python?",
            user_id=uid,
            skip_rate_limit=True,
            publish_user_transcript=False,
        )
        assert chat_res["cached"] is True
        assert chat_res["published"] is True
        assert "Python is a high-level programming language." in chat_res["reply"]

        # Verify cross-thread / cross-event-loop dispatch runs on main_loop
        import asyncio
        import threading
        from assistant.voice.pipeline import make_loop_safe_chat_handler

        main_loop = asyncio.get_running_loop()
        loop_safe_handler = make_loop_safe_chat_handler(
            llm, main_loop, auth_service=bundle.auth_service
        )
        seen_loops: list[asyncio.AbstractEventLoop] = []

        orig_ainvoke = llm._agent.ainvoke

        async def _loop_recording_ainvoke(inputs: dict[str, Any]) -> dict[str, Any]:
            seen_loops.append(asyncio.get_running_loop())
            return await orig_ainvoke(inputs)

        llm._agent.ainvoke = _loop_recording_ainvoke  # type: ignore[method-assign]
        thread_result: list[dict[str, Any]] = []

        def _worker_thread() -> None:
            res = asyncio.run(loop_safe_handler(uid, "What is Go?"))
            thread_result.append(res)

        t = threading.Thread(target=_worker_thread)
        t.start()
        while t.is_alive():
            await asyncio.sleep(0.01)
        t.join()

        assert len(thread_result) == 1
        assert seen_loops == [main_loop]

        # Guest trial IDs (`guest:<trial_id>`) are ensured cleanly without SQLite FK errors.
        guest_res = await loop_safe_handler("guest:trial-abc", "What is Rust?")
        assert "Python is a high-level programming language." in guest_res["reply"]
    finally:
        bundle.close()


def test_build_mcp_capability_status_maps_sessions_and_skipped(tmp_path: Any) -> None:
    from types import SimpleNamespace
    from assistant.voice.pipeline import build_mcp_capability_status

    # 1) os_browser active + WhatsApp skipped + no auth_info -> qr_needed
    fake_mgr = SimpleNamespace(
        sessions={"os_browser": object()},
        skipped_servers={"whatsapp": "bridge offline"},
        failed_servers={"google_workspace": "auth missing"},
    )
    caps = build_mcp_capability_status(fake_mgr, bridge_dir=tmp_path)  # type: ignore[arg-type]
    assert caps["os_browser"]["status"] == "connected"
    assert caps["google_workspace"]["status"] == "offline"
    assert caps["whatsapp"]["status"] == "qr_needed"
    assert "link QR bridge" in caps["whatsapp"]["detail"]

    hub = DashboardHub()
    normalized = hub.set_capabilities(caps)
    by_id = {c["id"]: c for c in normalized}
    assert by_id["browser_apps"]["status"] == "Connected"
    assert by_id["calendar_gmail"]["status"] == "Offline"
    assert by_id["drive_youtube"]["status"] == "Offline"
    assert by_id["whatsapp"]["status"] == "QR Link Needed"

    # 2) os_browser active + creds.json present -> app_ready
    auth_dir = tmp_path / "auth_info"
    auth_dir.mkdir()
    (auth_dir / "creds.json").write_text("{}", encoding="utf-8")
    caps_linked = build_mcp_capability_status(fake_mgr, bridge_dir=tmp_path)  # type: ignore[arg-type]
    assert caps_linked["whatsapp"]["status"] == "app_ready"
    normalized_linked = hub.set_capabilities(caps_linked)
    assert next(c for c in normalized_linked if c["id"] == "whatsapp")["status"] == "App Ready"

    # 3) whatsapp session connected -> connected
    connected_mgr = SimpleNamespace(
        sessions={"os_browser": object(), "whatsapp": object()},
        skipped_servers={},
        failed_servers={},
    )
    caps_conn = build_mcp_capability_status(connected_mgr, bridge_dir=tmp_path)  # type: ignore[arg-type]
    assert caps_conn["whatsapp"]["status"] == "connected"


@pytest.mark.asyncio
async def test_maybe_start_whatsapp_bridge_auto_starts_when_linked_and_cleans_up(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import MagicMock
    from assistant.voice.pipeline import maybe_start_whatsapp_bridge, stop_whatsapp_bridge, whatsapp_bridge_context

    monkeypatch.delenv("WHATSAPP_SQLITE_DB", raising=False)
    monkeypatch.delenv("WHATSAPP_DB_PATH", raising=False)
    monkeypatch.setattr("assistant.voice.pipeline.shutil.which", lambda _cmd: "node.exe")

    # Missing node_modules / creds.json -> does NOT start
    assert maybe_start_whatsapp_bridge(bridge_dir=tmp_path, bridge_url="http://127.0.0.1:8787") is None

    (tmp_path / "index.js").write_text("console.log('hi')", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "auth_info").mkdir()
    (tmp_path / "auth_info" / "creds.json").write_text("{}", encoding="utf-8")

    # If bridge is already healthy -> does NOT spawn a duplicate process
    monkeypatch.setattr("assistant.voice.pipeline._is_whatsapp_bridge_healthy", lambda *_a, **_kw: True)
    assert maybe_start_whatsapp_bridge(bridge_dir=tmp_path, bridge_url="http://127.0.0.1:8787") is None

    # Otherwise spawns node index.js, polls health until ready, and terminates cleanly on exit
    health_checks = {"count": 0}

    def _fake_health(*_a: Any, **_kw: Any) -> bool:
        health_checks["count"] += 1
        return health_checks["count"] >= 2

    monkeypatch.setattr("assistant.voice.pipeline._is_whatsapp_bridge_healthy", _fake_health)

    fake_proc = MagicMock()
    fake_proc.poll.return_value = None
    popen_calls: list[tuple[Any, Any]] = []

    def _fake_popen(cmd: Any, **kwargs: Any) -> MagicMock:
        popen_calls.append((cmd, kwargs))
        return fake_proc

    monkeypatch.setattr("assistant.voice.pipeline.subprocess.Popen", _fake_popen)

    async with whatsapp_bridge_context(
        bridge_dir=tmp_path,
        bridge_url="http://127.0.0.1:8787",
        startup_timeout_secs=2.0,
    ) as spawned:
        assert spawned is fake_proc
        assert len(popen_calls) == 1
        assert popen_calls[0][0] == ["node.exe", "index.js"]
        assert popen_calls[0][1]["cwd"] == str(tmp_path)

    fake_proc.terminate.assert_called_once()
    fake_proc.wait.assert_called_once()
    stop_whatsapp_bridge(None)


@pytest.mark.asyncio
async def test_run_web_only_loop_wires_dashboard_and_skips_os_tools(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from contextlib import asynccontextmanager
    from unittest.mock import MagicMock

    from assistant.voice.pipeline import run_web_only_loop

    @asynccontextmanager
    async def _noop_bridge():
        yield None

    monkeypatch.setattr("assistant.voice.pipeline.whatsapp_bridge_context", _noop_bridge)
    monkeypatch.setattr("assistant.agent.graph._google_credentials_ready", lambda _r: (False, "no creds"))
    monkeypatch.setattr("assistant.agent.graph._whatsapp_bridge_ready", lambda: (False, "no bridge"))

    captured_kwargs: dict[str, Any] = {}
    fake_server = MagicMock()
    fake_thread = MagicMock()
    fake_thread.is_alive.return_value = True

    def _fake_start_server_thread(**kwargs: Any) -> tuple[Any, Any]:
        captured_kwargs.update(kwargs)
        return fake_server, fake_thread

    monkeypatch.setattr("assistant.voice.pipeline.start_server_thread", _fake_start_server_thread)

    stop_event = asyncio.Event()
    settings = Settings(
        _env_file=None,
        groq_api_key="gsk-test-key",
        assistant_db_path=str(tmp_path / "web_only.db"),
        dashboard_host="127.0.0.1",
        dashboard_port=8799,
        enable_os_tools=False,
    )
    hub = DashboardHub()

    async def _stop_soon() -> None:
        await asyncio.sleep(0.15)
        stop_event.set()

    stopper = asyncio.create_task(_stop_soon())
    await run_web_only_loop(settings, hub_instance=hub, stop_event=stop_event)
    await stopper

    assert captured_kwargs["host"] == "127.0.0.1"
    assert captured_kwargs["port"] == 8799
    assert captured_kwargs["settings"] is settings
    assert callable(captured_kwargs["chat_handler"])
    assert fake_server.should_exit is True
    caps = {c["id"]: c for c in hub.get_state()["capabilities"]}
    assert caps["browser_apps"]["status"] == "Offline"
    assert "Disabled" in caps["browser_apps"]["detail"]

