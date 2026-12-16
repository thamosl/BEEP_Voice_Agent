"""Core Pipecat voice loop with LangGraph + MCP + HITL + Telemetry + Dashboard."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, Any

import httpx
import pyaudio
from langchain_core.tools import BaseTool
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer, VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import (
    ProcessingMetricsData,
    TTFAMetricsData,
    TTFATMetricsData,
    TTFBMetricsData,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.groq.llm import GroqLLMService
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

from assistant.agent.graph import MultiServerMCPManager, build_agent_graph
from assistant.agent.hitl import HITLGuardrail
from assistant.config import SPOKEN_SYSTEM_PROMPT, Settings
from assistant.dashboard.server import DashboardHub, hub as default_dashboard_hub, start_server_thread
from assistant.memory.cache import ResponseCache
from assistant.memory.user_memory import UserMemoryManager
from assistant.storage.auth import AuthService, UserRecord
from assistant.storage.database import AssistantDatabase
from assistant.storage.rate_limit import RateLimiter
from assistant.storage.trial import TrialTracker
from assistant.telemetry import LatencyStage, TelemetryTracker
from assistant.voice.langgraph_llm import LangGraphLLMService, get_turn_user_id

if TYPE_CHECKING:
    import uvicorn


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Metadata for a local PyAudio input/output device."""

    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_sample_rate: int


def list_audio_devices() -> list[AudioDeviceInfo]:
    """Enumerate available local audio input and output devices."""
    pa = pyaudio.PyAudio()
    devices: list[AudioDeviceInfo] = []
    try:
        for idx in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(idx)
            devices.append(
                AudioDeviceInfo(
                    index=int(info["index"]),
                    name=str(info["name"]),
                    max_input_channels=int(info["maxInputChannels"]),
                    max_output_channels=int(info["maxOutputChannels"]),
                    default_sample_rate=int(info["defaultSampleRate"]),
                )
            )
    finally:
        pa.terminate()
    return devices


def _classify_metrics_stage(processor_name: str) -> LatencyStage | None:
    lower = processor_name.lower()
    if "stt" in lower or "deepgram" in lower:
        return "stt"
    if "tts" in lower or "cartesia" in lower:
        return "tts"
    if "llm" in lower or "groq" in lower or "langgraph" in lower:
        return "llm"
    return None


class TelemetryObserver(BaseObserver):
    """Pipecat observer forwarding pipeline metrics, transcripts, and status to TelemetryTracker."""

    def __init__(
        self,
        telemetry: TelemetryTracker,
        *,
        capture_transcripts: bool = False,
        capture_llm_metrics: bool = False,
    ) -> None:
        super().__init__(observe_every_push=False)
        self._telemetry = telemetry
        self._capture_transcripts = capture_transcripts
        self._capture_llm_metrics = capture_llm_metrics
        self._latest_turn_id: str | None = None
        self._assistant_chunks: list[str] = []

    def _ensure_turn_id(self) -> str:
        active = self._telemetry.active_turn_id
        if active is not None:
            self._latest_turn_id = active
            return active
        if self._latest_turn_id is None:
            self._latest_turn_id = self._telemetry.start_turn()
        return self._latest_turn_id

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame

        if isinstance(frame, UserStartedSpeakingFrame):
            self._latest_turn_id = self._telemetry.start_turn()
            await self._telemetry.set_status("listening")
            return

        if isinstance(frame, UserStoppedSpeakingFrame):
            if self._latest_turn_id is not None:
                self._telemetry.start_turn(self._latest_turn_id)
            await self._telemetry.set_status("thinking")
            return

        if isinstance(frame, BotStartedSpeakingFrame):
            await self._telemetry.set_status("speaking")
            return

        if isinstance(frame, BotStoppedSpeakingFrame):
            await self._telemetry.set_status("idle")
            return

        if isinstance(frame, TranscriptionFrame) and self._capture_transcripts:
            text = frame.text.strip()
            if text:
                turn_id = self._ensure_turn_id()
                await self._telemetry.record_transcript(
                    "user", text, turn_id=turn_id, is_final=True
                )
            return

        if isinstance(frame, LLMTextFrame) and self._capture_transcripts:
            if frame.text:
                self._assistant_chunks.append(frame.text)
            return

        if isinstance(frame, LLMFullResponseEndFrame) and self._capture_transcripts:
            full_text = "".join(self._assistant_chunks).strip()
            self._assistant_chunks.clear()
            turn_id = self._ensure_turn_id()
            if full_text:
                await self._telemetry.record_transcript(
                    "assistant", full_text, turn_id=turn_id, is_final=True
                )
            await self._telemetry.finish_turn(turn_id)
            return

        if isinstance(frame, MetricsFrame):
            await self._handle_metrics_frame(frame)

    async def _handle_metrics_frame(self, frame: MetricsFrame) -> None:
        updated_turn_id: str | None = None
        for item in frame.data:
            stage = _classify_metrics_stage(item.processor)
            if stage is None:
                continue
            if stage == "llm" and not self._capture_llm_metrics:
                continue

            duration_ms: float | None = None
            if isinstance(item, TTFAMetricsData):
                duration_ms = item.ttfa * 1000.0
            elif isinstance(item, TTFATMetricsData):
                duration_ms = item.ttfat * 1000.0
            elif isinstance(item, (TTFBMetricsData, ProcessingMetricsData)):
                duration_ms = item.value * 1000.0

            if duration_ms is None:
                continue

            turn_id = self._ensure_turn_id()
            turn = self._telemetry.record_stage_ms(turn_id, stage, duration_ms)
            turn.total_ms = round(max(turn.total_ms or 0.0, turn.sum_stages_ms()), 2)
            updated_turn_id = turn_id

        if updated_turn_id is not None:
            turn = self._telemetry.get_turn(updated_turn_id)
            if turn is not None:
                await self._telemetry.publish({"type": "latency", **turn.to_dict()})


@dataclass
class StorageMemoryBundle:
    """Initialized SQLite storage, auth, rate limiters, trial tracker, cache, and user memory."""

    db: AssistantDatabase
    auth_service: AuthService
    rate_limiter: RateLimiter
    auth_rate_limiter: RateLimiter
    trial_tracker: TrialTracker
    response_cache: ResponseCache
    memory_manager: UserMemoryManager
    default_user: UserRecord

    def close(self) -> None:
        """Close the underlying database connection."""
        self.db.close()


def create_storage_and_memory(settings: Settings) -> StorageMemoryBundle:
    """Initialize SQLite storage, auth, rate limiters, trial tracker, cache, and memory."""
    db = AssistantDatabase(settings.assistant_db_path)
    db.initialize()
    auth_service = AuthService(db, session_ttl_hours=settings.session_ttl_hours)
    rate_limiter = RateLimiter(
        db,
        max_requests=settings.rate_limit_requests,
        window_secs=settings.rate_limit_window_secs,
    )
    auth_rate_limiter = RateLimiter(
        db,
        max_requests=settings.auth_rate_limit_requests,
        window_secs=settings.auth_rate_limit_window_secs,
    )
    trial_tracker = TrialTracker(db, max_queries=settings.trial_query_limit)
    response_cache = ResponseCache(
        db,
        ttl_secs=settings.cache_ttl_secs,
        max_items=settings.cache_max_items,
    )
    memory_manager = UserMemoryManager(db)
    default_email = settings.default_user_email.strip() or "voice@local.assistant"
    default_user = auth_service.ensure_user(default_email, display_name="Voice User")
    return StorageMemoryBundle(
        db=db,
        auth_service=auth_service,
        rate_limiter=rate_limiter,
        auth_rate_limiter=auth_rate_limiter,
        trial_tracker=trial_tracker,
        response_cache=response_cache,
        memory_manager=memory_manager,
        default_user=default_user,
    )


def _build_agent_llm_service(
    settings: Settings,
    *,
    agent: Any | None = None,
    tools: Sequence[BaseTool] = (),
    mcp_manager: MultiServerMCPManager | None = None,
    guardrail: HITLGuardrail | None = None,
    telemetry: TelemetryTracker,
    rate_limiter: RateLimiter | None = None,
    response_cache: ResponseCache | None = None,
    memory_manager: UserMemoryManager | None = None,
    user_id_getter: Callable[[], str | None] | None = None,
    default_user_id: str | None = None,
) -> LangGraphLLMService:
    """Build the HITL-wrapped LangGraph agent and `LangGraphLLMService`."""
    active_guardrail = guardrail or HITLGuardrail(telemetry=telemetry)
    effective_tools = list(tools) if tools else (
        mcp_manager.tools if mcp_manager is not None else []
    )
    server_lookup = mcp_manager.tool_server_map if mcp_manager is not None else None
    active_agent = agent or build_agent_graph(
        tools=effective_tools,
        guardrail=active_guardrail,
        telemetry=telemetry,
        server_lookup=server_lookup,
        system_prompt=SPOKEN_SYSTEM_PROMPT,
        settings=settings,
        memory_manager=memory_manager,
        response_cache=response_cache,
        user_id_getter=user_id_getter,
    )
    return LangGraphLLMService(
        agent=active_agent,
        guardrail=active_guardrail,
        telemetry=telemetry,
        rate_limiter=rate_limiter,
        response_cache=response_cache,
        memory_manager=memory_manager,
        user_id_getter=user_id_getter,
        default_user_id=default_user_id,
        model=settings.groq_model,
        system_instruction=SPOKEN_SYSTEM_PROMPT,
    )


def build_voice_pipeline(
    settings: Settings,
    *,
    use_agent: bool = True,
    agent: Any | None = None,
    tools: Sequence[BaseTool] = (),
    mcp_manager: MultiServerMCPManager | None = None,
    guardrail: HITLGuardrail | None = None,
    telemetry: TelemetryTracker | None = None,
    dashboard_hub: DashboardHub | None = None,
    rate_limiter: RateLimiter | None = None,
    response_cache: ResponseCache | None = None,
    memory_manager: UserMemoryManager | None = None,
    user_id_getter: Callable[[], str | None] | None = None,
    default_user_id: str | None = None,
) -> tuple[Pipeline, PipelineWorker]:
    """Build the Pipecat Pipeline and PipelineWorker for local voice chat."""
    settings.validate_voice_keys()

    active_telemetry = telemetry or TelemetryTracker()
    if dashboard_hub is not None:
        active_telemetry.subscribe(dashboard_hub.apublish)

    effective_user_id_getter = user_id_getter
    if effective_user_id_getter is None and (
        dashboard_hub is not None or default_user_id is not None
    ):

        def _resolve_active_user() -> str | None:
            turn_uid = get_turn_user_id()
            if turn_uid:
                return turn_uid
            if dashboard_hub is not None and dashboard_hub.active_user_id:
                return dashboard_hub.active_user_id
            return default_user_id

        effective_user_id_getter = _resolve_active_user

    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=settings.audio_in_sample_rate,
            audio_out_sample_rate=settings.audio_out_sample_rate,
            input_device_index=settings.input_device_index,
            output_device_index=settings.output_device_index,
        )
    )

    stt = DeepgramSTTService(
        api_key=settings.deepgram_api_key,
        settings=DeepgramSTTService.Settings(
            model=settings.deepgram_model,
            language="en",
            smart_format=True,
            interim_results=True,
        ),
    )

    if use_agent:
        llm: GroqLLMService | LangGraphLLMService = _build_agent_llm_service(
            settings,
            agent=agent,
            tools=tools,
            mcp_manager=mcp_manager,
            guardrail=guardrail,
            telemetry=active_telemetry,
            rate_limiter=rate_limiter,
            response_cache=response_cache,
            memory_manager=memory_manager,
            user_id_getter=effective_user_id_getter,
            default_user_id=default_user_id,
        )
    else:
        llm = GroqLLMService(
            api_key=settings.groq_api_key,
            settings=GroqLLMService.Settings(
                model=settings.groq_model,
                temperature=0.4,
            ),
        )

    tts = CartesiaTTSService(
        api_key=settings.cartesia_api_key,
        settings=CartesiaTTSService.Settings(
            model=settings.cartesia_model,
            voice=settings.cartesia_voice_id,
        ),
    )

    context = LLMContext([{"role": "system", "content": SPOKEN_SYSTEM_PROMPT}])
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(
                sample_rate=settings.audio_in_sample_rate,
                params=VADParams(
                    confidence=0.75,
                    start_secs=0.25,
                    stop_secs=0.45,
                    min_volume=0.65,
                ),
            ),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    observer = TelemetryObserver(
        active_telemetry,
        capture_transcripts=not use_agent,
        capture_llm_metrics=not use_agent,
    )

    worker = PipelineWorker(
        pipeline,
        observers=[observer],
        params=PipelineParams(
            audio_in_sample_rate=settings.audio_in_sample_rate,
            audio_out_sample_rate=settings.audio_out_sample_rate,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )
    return pipeline, worker


DEFAULT_WHATSAPP_BRIDGE_DIR = (
    Path(__file__).resolve().parents[1] / "bridges" / "whatsapp_node"
)


def _is_whatsapp_bridge_healthy(bridge_url: str, *, timeout: float = 0.5) -> bool:
    try:
        resp = httpx.get(f"{bridge_url.rstrip('/')}/health", timeout=timeout)
        return resp.status_code < 500
    except Exception:
        return False


def maybe_start_whatsapp_bridge(
    *,
    bridge_dir: Path | None = None,
    bridge_url: str | None = None,
    startup_timeout_secs: float = 4.0,
    poll_interval_secs: float = 0.2,
) -> subprocess.Popen[bytes] | None:
    """Auto-start the local Node WhatsApp bridge if already linked and not yet running."""
    for env_key in ("WHATSAPP_SQLITE_DB", "WHATSAPP_DB_PATH"):
        db_path = os.environ.get(env_key)
        if db_path and Path(db_path).exists():
            return None

    target_url = (
        bridge_url
        or os.environ.get("WHATSAPP_BRIDGE_URL", "http://127.0.0.1:8787")
    ).rstrip("/")
    if _is_whatsapp_bridge_healthy(target_url, timeout=0.5):
        return None

    target_dir = bridge_dir or DEFAULT_WHATSAPP_BRIDGE_DIR
    node_exe = shutil.which("node")
    if not node_exe:
        return None
    if not (target_dir / "index.js").is_file():
        return None
    if not (target_dir / "node_modules").is_dir():
        return None
    if not (target_dir / "auth_info" / "creds.json").is_file():
        return None

    logger.info(f"Auto-starting linked WhatsApp Node bridge from {target_dir}...")
    proc = subprocess.Popen(
        [node_exe, "index.js"],
        cwd=str(target_dir),
        shell=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    end_time = time.monotonic() + max(0.0, startup_timeout_secs)
    while True:
        if proc.poll() is not None:
            logger.warning(
                f"WhatsApp Node bridge exited early with code {proc.returncode}."
            )
            return None
        if _is_whatsapp_bridge_healthy(target_url, timeout=0.5):
            logger.info(f"WhatsApp Node bridge healthy at {target_url}.")
            return proc
        if time.monotonic() >= end_time:
            logger.warning(
                f"WhatsApp Node bridge did not become healthy at {target_url} within "
                f"{startup_timeout_secs:.1f}s."
            )
            return proc
        time.sleep(poll_interval_secs)


def stop_whatsapp_bridge(proc: subprocess.Popen[bytes] | None) -> None:
    """Terminate an auto-started WhatsApp bridge process cleanly."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
    except Exception as exc:
        logger.debug(f"Error stopping WhatsApp Node bridge: {exc}")


@asynccontextmanager
async def whatsapp_bridge_context(
    *,
    bridge_dir: Path | None = None,
    bridge_url: str | None = None,
    startup_timeout_secs: float = 4.0,
):
    """Async context manager that starts a linked WhatsApp bridge if needed and stops it on exit."""
    proc = await asyncio.to_thread(
        maybe_start_whatsapp_bridge,
        bridge_dir=bridge_dir,
        bridge_url=bridge_url,
        startup_timeout_secs=startup_timeout_secs,
    )
    try:
        yield proc
    finally:
        await asyncio.to_thread(stop_whatsapp_bridge, proc)


def build_mcp_capability_status(
    mcp_manager: MultiServerMCPManager | None,
    *,
    bridge_dir: Path | None = None,
) -> dict[str, dict[str, str]]:
    """Compute DashboardHub capability badge statuses and details from MCP server state."""
    if mcp_manager is None:
        return {
            "os_browser": {"status": "offline", "detail": "Browser & app tools offline"},
            "google_workspace": {"status": "offline", "detail": "Calendar, Gmail, Drive & YouTube offline"},
            "whatsapp": {"status": "offline", "detail": "WhatsApp bridge offline"},
        }

    os_active = "os_browser" in mcp_manager.sessions
    gw_active = "google_workspace" in mcp_manager.sessions
    wa_active = "whatsapp" in mcp_manager.sessions

    if "os_browser" in mcp_manager.skipped_servers and "Disabled" in mcp_manager.skipped_servers["os_browser"]:
        os_entry = {"status": "offline", "detail": "Disabled (ENABLE_OS_TOOLS=false)"}
    else:
        os_entry = (
            {"status": "connected", "detail": "Web search & local apps"}
            if os_active
            else {"status": "offline", "detail": "Browser & app tools unavailable"}
        )

    if gw_active:
        gw_entry = {"status": "connected", "detail": "Calendar, Gmail, Drive & YouTube"}
    elif "google_workspace" in mcp_manager.skipped_servers or "google_workspace" in mcp_manager.failed_servers:
        gw_entry = {"status": "offline", "detail": "Connect Google credentials to enable"}
    else:
        gw_entry = {"status": "ready", "detail": "Calendar, Gmail, Drive & YouTube"}

    target_dir = bridge_dir or DEFAULT_WHATSAPP_BRIDGE_DIR
    creds_linked = (target_dir / "auth_info" / "creds.json").is_file()
    if wa_active:
        wa_entry = {"status": "connected", "detail": "Chats, contacts & messaging"}
    elif os_active:
        if creds_linked:
            wa_entry = {
                "status": "app_ready",
                "detail": "App open works; start WhatsApp bridge for chat read/send",
            }
        else:
            wa_entry = {
                "status": "qr_needed",
                "detail": "App open works; link QR bridge for chat read/send",
            }
    else:
        wa_entry = {"status": "offline", "detail": "WhatsApp bridge offline"}

    return {
        "os_browser": os_entry,
        "google_workspace": gw_entry,
        "whatsapp": wa_entry,
    }


def make_loop_safe_chat_handler(
    langgraph_llm: LangGraphLLMService,
    main_loop: asyncio.AbstractEventLoop,
    *,
    auth_service: AuthService | None = None,
) -> Callable[[str | None, str], Awaitable[dict[str, Any]]]:
    """Wrap `langgraph_llm.run_chat_turn` so Uvicorn's worker thread dispatches onto `main_loop`."""

    async def _wired_chat(uid: str | None, msg: str) -> dict[str, Any]:
        resolved_uid = uid
        if resolved_uid and resolved_uid.startswith("guest:") and auth_service is not None:
            trial_suffix = resolved_uid.split(":", 1)[1].strip() or "guest"
            resolved_uid = auth_service.ensure_user(
                f"trial-{trial_suffix}@trial.local",
                display_name="Guest",
            ).id
        coro = langgraph_llm.run_chat_turn(
            msg,
            user_id=resolved_uid,
            skip_rate_limit=True,
            publish_user_transcript=False,
        )
        if asyncio.get_running_loop() is main_loop:
            return await coro
        return await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(coro, main_loop)
        )

    return _wired_chat


async def run_voice_loop(
    settings: Settings | None = None,
    *,
    use_agent: bool = True,
    enable_dashboard: bool = True,
    dashboard_host: str | None = None,
    dashboard_port: int | None = None,
) -> None:
    """Start the local voice loop (with MCP agent, HITL, DB/memory/cache, and optional dashboard)."""
    active_settings = settings or Settings()
    active_settings.validate_voice_keys()
    resolved_host = dashboard_host or active_settings.dashboard_host
    resolved_port = (
        dashboard_port if dashboard_port is not None else active_settings.dashboard_port
    )

    main_loop = asyncio.get_running_loop()
    storage_bundle = create_storage_and_memory(active_settings)
    telemetry = TelemetryTracker()
    dashboard_server: uvicorn.Server | None = None
    active_hub: DashboardHub | None = None
    unsub_dashboard: Callable[[], None] | None = None

    chat_handler_holder: list[Callable[[str | None, str], Awaitable[dict[str, Any]]] | None] = [None]

    async def _dashboard_chat_handler(uid: str | None, message: str) -> dict[str, Any]:
        handler = chat_handler_holder[0]
        if handler is not None:
            return await handler(uid, message)
        return {
            "reply": "Assistant is still starting up. Please try again in a moment.",
            "cached": False,
        }

    def _resolve_active_user() -> str | None:
        turn_uid = get_turn_user_id()
        if turn_uid:
            return turn_uid
        if active_hub is not None and active_hub.active_user_id:
            return active_hub.active_user_id
        return storage_bundle.default_user.id

    if enable_dashboard:
        active_hub = default_dashboard_hub
        unsub_dashboard = telemetry.subscribe(active_hub.apublish)
        dashboard_server, _ = start_server_thread(
            host=resolved_host,
            port=resolved_port,
            hub_instance=active_hub,
            db=storage_bundle.db,
            auth_service=storage_bundle.auth_service,
            rate_limiter=storage_bundle.rate_limiter,
            auth_rate_limiter=storage_bundle.auth_rate_limiter,
            trial_tracker=storage_bundle.trial_tracker,
            response_cache=storage_bundle.response_cache,
            memory_manager=storage_bundle.memory_manager,
            chat_handler=_dashboard_chat_handler if use_agent else None,
            settings=active_settings,
        )
        logger.info(f"Live dashboard running at http://{resolved_host}:{resolved_port}")

    runner = PipelineRunner(handle_sigint=True)
    try:
        if use_agent:
            async with whatsapp_bridge_context():
                async with MultiServerMCPManager(
                    enable_os_tools=active_settings.enable_os_tools
                ) as mcp_manager:
                    if active_hub is not None:
                        active_hub.set_capabilities(build_mcp_capability_status(mcp_manager))
                    guardrail = HITLGuardrail(telemetry=telemetry)
                    pipeline, worker = build_voice_pipeline(
                        active_settings,
                        use_agent=True,
                        mcp_manager=mcp_manager,
                        guardrail=guardrail,
                        telemetry=telemetry,
                        rate_limiter=storage_bundle.rate_limiter,
                        response_cache=storage_bundle.response_cache,
                        memory_manager=storage_bundle.memory_manager,
                        user_id_getter=_resolve_active_user,
                        default_user_id=storage_bundle.default_user.id,
                    )
                    langgraph_llm = next(
                        (p for p in pipeline.processors if isinstance(p, LangGraphLLMService)),
                        None,
                    )
                    if langgraph_llm is not None:
                        chat_handler_holder[0] = make_loop_safe_chat_handler(
                            langgraph_llm,
                            main_loop,
                            auth_service=storage_bundle.auth_service,
                        )

                    logger.info(
                        f"Voice agent ready (Groq={active_settings.groq_model}, "
                        f"Deepgram={active_settings.deepgram_model}, "
                        f"Cartesia={active_settings.cartesia_model}, "
                        f"MCP servers={list(mcp_manager.sessions)}, "
                        f"os_tools={active_settings.enable_os_tools}, "
                        f"default_user={storage_bundle.default_user.email}). "
                        "Speak into your microphone (Ctrl+C to stop)..."
                    )
                    await runner.run(worker)
        else:
            if active_hub is not None:
                active_hub.set_capabilities(build_mcp_capability_status(None))
            _, worker = build_voice_pipeline(
                active_settings,
                use_agent=False,
                telemetry=telemetry,
            )
            logger.info(
                f"Simple voice loop ready (Groq model={active_settings.groq_model}, "
                f"Deepgram={active_settings.deepgram_model}, "
                f"Cartesia={active_settings.cartesia_model}). "
                "Speak into your microphone (Ctrl+C to stop)..."
            )
            await runner.run(worker)
    finally:
        chat_handler_holder[0] = None
        if unsub_dashboard is not None:
            unsub_dashboard()
        if dashboard_server is not None:
            dashboard_server.should_exit = True
        storage_bundle.close()


async def run_web_only_loop(
    settings: Settings | None = None,
    *,
    use_agent: bool = True,
    dashboard_host: str | None = None,
    dashboard_port: int | None = None,
    hub_instance: DashboardHub | None = None,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Run the web dashboard + LangGraph/MCP agent without local audio hardware."""
    active_settings = settings or Settings()
    if use_agent and (
        not active_settings.groq_api_key
        or active_settings.groq_api_key.startswith("your_")
    ):
        raise ValueError(
            "Missing GROQ_API_KEY in .env for web-only agent mode. "
            "Copy .env.example to .env and set GROQ_API_KEY."
        )

    resolved_host = dashboard_host or active_settings.dashboard_host
    resolved_port = (
        dashboard_port if dashboard_port is not None else active_settings.dashboard_port
    )

    main_loop = asyncio.get_running_loop()
    storage_bundle = create_storage_and_memory(active_settings)
    telemetry = TelemetryTracker()
    active_hub = hub_instance or default_dashboard_hub
    unsub_dashboard = telemetry.subscribe(active_hub.apublish)
    dashboard_server: uvicorn.Server | None = None
    chat_handler_holder: list[Callable[[str | None, str], Awaitable[dict[str, Any]]] | None] = [None]

    async def _dashboard_chat_handler(uid: str | None, message: str) -> dict[str, Any]:
        handler = chat_handler_holder[0]
        if handler is not None:
            return await handler(uid, message)
        return {
            "reply": "Assistant is still starting up. Please try again in a moment.",
            "cached": False,
        }

    def _resolve_active_user() -> str | None:
        turn_uid = get_turn_user_id()
        if turn_uid:
            return turn_uid
        if active_hub.active_user_id:
            return active_hub.active_user_id
        return storage_bundle.default_user.id

    try:
        dashboard_server, server_thread = start_server_thread(
            host=resolved_host,
            port=resolved_port,
            hub_instance=active_hub,
            db=storage_bundle.db,
            auth_service=storage_bundle.auth_service,
            rate_limiter=storage_bundle.rate_limiter,
            auth_rate_limiter=storage_bundle.auth_rate_limiter,
            trial_tracker=storage_bundle.trial_tracker,
            response_cache=storage_bundle.response_cache,
            memory_manager=storage_bundle.memory_manager,
            chat_handler=_dashboard_chat_handler if use_agent else None,
            settings=active_settings,
        )
        logger.info(f"Web-only dashboard running at http://{resolved_host}:{resolved_port}")

        async def _wait_until_stopped() -> None:
            while not (stop_event is not None and stop_event.is_set()):
                if not server_thread.is_alive():
                    break
                await asyncio.sleep(0.2)

        if use_agent:
            async with whatsapp_bridge_context():
                async with MultiServerMCPManager(
                    enable_os_tools=active_settings.enable_os_tools
                ) as mcp_manager:
                    active_hub.set_capabilities(build_mcp_capability_status(mcp_manager))
                    guardrail = HITLGuardrail(telemetry=telemetry)
                    langgraph_llm = _build_agent_llm_service(
                        active_settings,
                        mcp_manager=mcp_manager,
                        guardrail=guardrail,
                        telemetry=telemetry,
                        rate_limiter=storage_bundle.rate_limiter,
                        response_cache=storage_bundle.response_cache,
                        memory_manager=storage_bundle.memory_manager,
                        user_id_getter=_resolve_active_user,
                        default_user_id=storage_bundle.default_user.id,
                    )
                    chat_handler_holder[0] = make_loop_safe_chat_handler(
                        langgraph_llm,
                        main_loop,
                        auth_service=storage_bundle.auth_service,
                    )
                    logger.info(
                        f"Web-only agent ready (Groq={active_settings.groq_model}, "
                        f"MCP servers={list(mcp_manager.sessions)}, "
                        f"os_tools={active_settings.enable_os_tools})."
                    )
                    await _wait_until_stopped()
        else:
            active_hub.set_capabilities(build_mcp_capability_status(None))
            await _wait_until_stopped()
    finally:
        chat_handler_holder[0] = None
        unsub_dashboard()
        if dashboard_server is not None:
            dashboard_server.should_exit = True
        storage_bundle.close()


def run_sync(
    settings: Settings | None = None,
    *,
    use_agent: bool = True,
    enable_dashboard: bool = True,
    dashboard_host: str | None = None,
    dashboard_port: int | None = None,
    web_only: bool = False,
) -> None:
    """Synchronous entrypoint wrapper for running the voice or web-only loop."""
    try:
        if web_only:
            asyncio.run(
                run_web_only_loop(
                    settings,
                    use_agent=use_agent,
                    dashboard_host=dashboard_host,
                    dashboard_port=dashboard_port,
                )
            )
        else:
            asyncio.run(
                run_voice_loop(
                    settings,
                    use_agent=use_agent,
                    enable_dashboard=enable_dashboard,
                    dashboard_host=dashboard_host,
                    dashboard_port=dashboard_port,
                )
            )
    except KeyboardInterrupt:
        logger.info("Assistant stopped by user.")
