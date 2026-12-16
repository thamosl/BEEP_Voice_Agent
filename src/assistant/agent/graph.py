"""Multi-server MCP stdio client manager and LangGraph ChatGroq agent."""

from __future__ import annotations

import asyncio
from datetime import datetime
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_groq import ChatGroq
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from loguru import logger
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from assistant.agent.hitl import HITLGuardrail, wrap_tools_with_hitl
from assistant.config import SPOKEN_SYSTEM_PROMPT, Settings
from assistant.telemetry import TelemetryTracker

if TYPE_CHECKING:
    from assistant.memory.cache import ResponseCache
    from assistant.memory.user_memory import UserMemoryManager

PROJECT_ROOT = Path(__file__).resolve().parents[3]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", flags=re.IGNORECASE | re.DOTALL)

HITL_SYSTEM_ADDON = (
    "Tool & Safety Rules:\n"
    "1) Always call an available tool to perform calendar, email, Drive, YouTube, "
    "WhatsApp, or browser actions. Never guess or fabricate tool outputs.\n"
    "2) NEVER claim to have scheduled an event, sent a message, read emails/events/files, "
    "or opened an app/URL unless you actually invoked a tool in this turn and observed its result.\n"
    "3) To open desktop or web apps (such as WhatsApp, YouTube, Calendar, Gmail, Drive, "
    "Chrome, Notepad, Calculator, or VS Code), call launch_app or open_url.\n"
    "4) If no tool is available in your tool list for a requested integration, tell the user "
    "clearly that the integration is not connected right now.\n"
    "5) When a write tool (such as create_event, send_message, or send_email) returns "
    "CONFIRMATION_REQUIRED, do NOT claim the action succeeded and do NOT call the tool again. "
    "Briefly state the pending action in plain spoken text (no markdown or asterisks) and ask "
    "the user to say 'Yes, confirm' to proceed or 'Cancel' to abort."
)


def strip_think_tags(text: str) -> str:
    """Remove any `<think>...</think>` reasoning blocks so they are never spoken."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _find_google_credential_paths(project_root: Path) -> tuple[Path | None, Path | None]:
    """Locate Google OAuth credentials.json and token.json (including common folder typo)."""
    creds_override = os.environ.get("GOOGLE_CREDENTIALS_PATH")
    token_override = os.environ.get("GOOGLE_TOKEN_PATH")

    cred_candidates = [
        Path(creds_override) if creds_override else None,
        project_root / "config" / "credentials" / "credentials.json",
        Path("config/credentials/credentials.json"),
        project_root / "config" / "credintials" / "credentials.json",
        Path("config/credintials/credentials.json"),
    ]
    token_candidates = [
        Path(token_override) if token_override else None,
        project_root / "config" / "credentials" / "token.json",
        Path("config/credentials/token.json"),
        project_root / "config" / "credintials" / "token.json",
        Path("config/credintials/token.json"),
    ]
    found_cred = next((p for p in cred_candidates if p is not None and p.exists()), None)
    found_token = next((p for p in token_candidates if p is not None and p.exists()), None)
    return found_cred, found_token


def _google_credentials_ready(project_root: Path) -> tuple[bool, str]:
    """Check whether Google OAuth credentials or cached token exist."""
    found_cred, found_token = _find_google_credential_paths(project_root)
    if found_cred is not None:
        return True, f"Found credentials at {found_cred}"
    if found_token is not None:
        return True, f"Found cached token at {found_token}"
    return (
        False,
        "Missing Google OAuth credentials (config/credentials/credentials.json or token.json).",
    )


def _whatsapp_bridge_ready() -> tuple[bool, str]:
    """Check whether a local WhatsApp bridge HTTP endpoint or SQLite DB is available."""
    for env_key in ("WHATSAPP_SQLITE_DB", "WHATSAPP_DB_PATH"):
        db_path = os.environ.get(env_key)
        if db_path and Path(db_path).exists():
            return True, f"Found WhatsApp SQLite DB at {db_path}"

    bridge_url = os.environ.get("WHATSAPP_BRIDGE_URL", "http://127.0.0.1:8787").rstrip("/")
    try:
        resp = httpx.get(f"{bridge_url}/health", timeout=0.5)
        if resp.status_code < 500:
            return True, f"WhatsApp bridge reachable at {bridge_url}"
    except Exception as exc:
        return False, f"WhatsApp bridge not reachable at {bridge_url}: {exc}"
    return False, f"WhatsApp bridge unhealthy at {bridge_url}"


@dataclass
class MCPServerConfig:
    """Configuration for launching a single MCP stdio server."""

    name: str
    command: str
    args: list[str]
    env: dict[str, str] | None = None
    cwd: str | Path | None = None
    readiness_check: Callable[[], tuple[bool, str]] | None = None
    init_timeout_secs: float = 15.0


def default_mcp_server_configs(
    project_root: Path | None = None,
    *,
    use_uv: bool = False,
    enable_os_tools: bool = True,
) -> list[MCPServerConfig]:
    """Build default stdio configs for os_browser, google_workspace, and whatsapp MCP servers."""
    root = project_root or PROJECT_ROOT

    def _cmd_args(module: str) -> tuple[str, list[str]]:
        if use_uv:
            return "uv", ["run", "--no-sync", "python", "-m", module]
        return sys.executable, ["-m", module]

    os_cmd, os_args = _cmd_args("assistant.mcp_servers.os_browser")
    gw_cmd, gw_args = _cmd_args("assistant.mcp_servers.google_workspace")
    wa_cmd, wa_args = _cmd_args("assistant.mcp_servers.whatsapp")

    gw_env: dict[str, str] = {}
    found_cred, found_token = _find_google_credential_paths(root)
    if found_cred is not None and "GOOGLE_CREDENTIALS_PATH" not in os.environ:
        gw_env["GOOGLE_CREDENTIALS_PATH"] = str(found_cred)
        if found_token is None and "GOOGLE_TOKEN_PATH" not in os.environ:
            gw_env["GOOGLE_TOKEN_PATH"] = str(found_cred.parent / "token.json")
    elif found_token is not None and "GOOGLE_TOKEN_PATH" not in os.environ:
        gw_env["GOOGLE_TOKEN_PATH"] = str(found_token)

    os_readiness: Callable[[], tuple[bool, str]] | None = (
        None
        if enable_os_tools
        else (lambda: (False, "Disabled by enable_os_tools=False"))
    )

    return [
        MCPServerConfig(
            name="os_browser",
            command=os_cmd,
            args=os_args,
            cwd=root,
            readiness_check=os_readiness,
        ),
        MCPServerConfig(
            name="google_workspace",
            command=gw_cmd,
            args=gw_args,
            env=gw_env or None,
            cwd=root,
            readiness_check=lambda: _google_credentials_ready(root),
        ),
        MCPServerConfig(
            name="whatsapp",
            command=wa_cmd,
            args=wa_args,
            cwd=root,
            readiness_check=_whatsapp_bridge_ready,
        ),
    ]


class MultiServerMCPManager:
    """Manages stdio MCP server subprocesses and sessions via AsyncExitStack."""

    def __init__(
        self,
        configs: Sequence[MCPServerConfig] | None = None,
        *,
        skip_unready: bool = True,
        enable_os_tools: bool = True,
    ) -> None:
        self._enable_os_tools = enable_os_tools
        self.configs: list[MCPServerConfig] = (
            list(configs)
            if configs is not None
            else default_mcp_server_configs(enable_os_tools=enable_os_tools)
        )
        self._skip_unready = skip_unready
        self._stack = AsyncExitStack()
        self._sessions: dict[str, ClientSession] = {}
        self._tools: list[BaseTool] = []
        self._tool_server_map: dict[str, str] = {}
        self._skipped_servers: dict[str, str] = {}
        self._failed_servers: dict[str, str] = {}
        self._connected = False

    @property
    def sessions(self) -> dict[str, ClientSession]:
        """Active initialized MCP ClientSession instances keyed by server name."""
        return dict(self._sessions)

    @property
    def tools(self) -> list[BaseTool]:
        """All LangChain tools loaded from connected MCP servers."""
        return list(self._tools)

    @property
    def tool_server_map(self) -> dict[str, str]:
        """Mapping from tool name to originating MCP server name."""
        return dict(self._tool_server_map)

    @property
    def skipped_servers(self) -> dict[str, str]:
        """Servers skipped due to failed readiness checks, mapped to reason."""
        return dict(self._skipped_servers)

    @property
    def failed_servers(self) -> dict[str, str]:
        """Servers that failed during startup/handshake, mapped to error text."""
        return dict(self._failed_servers)

    async def connect(self) -> list[BaseTool]:
        """Start ready MCP servers over stdio, initialize sessions, and load tools."""
        if self._connected:
            return self.tools

        for cfg in self.configs:
            if not self._enable_os_tools and cfg.name == "os_browser":
                reason = "Disabled by enable_os_tools=False"
                logger.info(f"Skipping MCP server '{cfg.name}': {reason}")
                self._skipped_servers[cfg.name] = reason
                continue

            if self._skip_unready and cfg.readiness_check is not None:
                try:
                    ready, reason = cfg.readiness_check()
                except Exception as exc:
                    ready, reason = False, f"Readiness check error: {exc}"
                if not ready:
                    logger.warning(f"Skipping MCP server '{cfg.name}': {reason}")
                    self._skipped_servers[cfg.name] = reason
                    continue

            server_stack = AsyncExitStack()
            try:
                merged_env = dict(os.environ)
                if cfg.env:
                    merged_env.update(cfg.env)

                params = StdioServerParameters(
                    command=cfg.command,
                    args=list(cfg.args),
                    env=merged_env,
                    cwd=str(cfg.cwd) if cfg.cwd is not None else None,
                )
                read_stream, write_stream = await server_stack.enter_async_context(
                    stdio_client(params)
                )
                session = await server_stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                await asyncio.wait_for(session.initialize(), timeout=cfg.init_timeout_secs)
                server_tools = await load_mcp_tools(
                    session,
                    server_name=cfg.name,
                    tool_name_prefix=False,
                )
                await self._stack.enter_async_context(server_stack)
            except Exception as exc:
                logger.warning(f"Failed to connect MCP server '{cfg.name}': {exc}")
                self._failed_servers[cfg.name] = str(exc)
                try:
                    await server_stack.aclose()
                except Exception as close_exc:
                    logger.debug(
                        f"Error cleaning up failed MCP server '{cfg.name}': {close_exc}"
                    )
                continue

            self._sessions[cfg.name] = session
            self._tools.extend(server_tools)
            for tool in server_tools:
                self._tool_server_map[tool.name] = cfg.name
            logger.info(
                f"Connected MCP server '{cfg.name}' with {len(server_tools)} tool(s): "
                f"{[t.name for t in server_tools]}"
            )

        self._connected = True
        return self.tools

    async def close(self) -> None:
        """Close all active MCP stdio sessions and subprocesses."""
        try:
            await self._stack.aclose()
        finally:
            self._sessions.clear()
            self._tools.clear()
            self._tool_server_map.clear()
            self._connected = False

    async def __aenter__(self) -> MultiServerMCPManager:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


def build_chat_groq(
    settings: Settings | None = None,
    *,
    model: str | None = None,
    temperature: float = 0.2,
    reasoning_format: Literal["parsed", "raw", "hidden"] | None = "hidden",
    reasoning_effort: str | None = None,
    streaming: bool = True,
) -> ChatGroq:
    """Create a configured ChatGroq model that suppresses spoken reasoning tokens."""
    active_settings = settings or Settings()
    selected_model = model or active_settings.groq_model

    kwargs: dict[str, Any] = {
        "model": selected_model,
        "temperature": temperature,
        "streaming": streaming,
    }
    if active_settings.groq_api_key:
        kwargs["api_key"] = active_settings.groq_api_key
    if reasoning_format is not None:
        kwargs["reasoning_format"] = reasoning_format
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    elif any(tag in selected_model.lower() for tag in ("qwen", "gpt-oss")):
        kwargs["reasoning_effort"] = "low"

    return ChatGroq(**kwargs)


def build_agent_graph(
    *,
    model: BaseChatModel | None = None,
    tools: Sequence[BaseTool] = (),
    guardrail: HITLGuardrail | None = None,
    telemetry: TelemetryTracker | None = None,
    server_lookup: Mapping[str, str] | None = None,
    system_prompt: str = SPOKEN_SYSTEM_PROMPT,
    settings: Settings | None = None,
    memory_manager: UserMemoryManager | None = None,
    response_cache: ResponseCache | None = None,
    user_id_getter: Callable[[], str | None] | None = None,
) -> CompiledStateGraph:
    """Compile a LangGraph ReAct agent with ChatGroq, HITL-wrapped tools, and optional user memory."""
    active_model = model or build_chat_groq(settings)
    active_guardrail = guardrail or HITLGuardrail(telemetry=telemetry)

    effective_server_lookup: dict[str, str] = dict(server_lookup or {})
    all_tools: list[BaseTool] = list(tools)
    existing_names = {t.name for t in all_tools}

    if memory_manager is not None and user_id_getter is not None:
        from assistant.memory.user_memory import build_memory_tools

        for mem_tool in build_memory_tools(memory_manager, user_id_getter):
            if mem_tool.name not in existing_names:
                all_tools.append(mem_tool)
                existing_names.add(mem_tool.name)
                effective_server_lookup.setdefault(mem_tool.name, "user_memory")

    wrapped_tools: list[BaseTool] = []
    tools_to_wrap: list[BaseTool] = []
    for tool in all_tools:
        if (tool.metadata or {}).get("_hitl_wrapped"):
            wrapped_tools.append(tool)
        else:
            tools_to_wrap.append(tool)

    if tools_to_wrap:
        wrapped_tools.extend(
            wrap_tools_with_hitl(
                tools_to_wrap,
                active_guardrail,
                telemetry=telemetry,
                server_lookup=effective_server_lookup,
            )
        )

    effective_prompt = f"{system_prompt.strip()}\n\n{HITL_SYSTEM_ADDON}".strip()
    bound_model = (
        active_model.bind_tools(wrapped_tools) if wrapped_tools else active_model
    )

    def _latest_user_query(msgs: Sequence[BaseMessage]) -> str:
        for msg in reversed(msgs):
            if isinstance(msg, HumanMessage):
                return str(msg.content)
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content", ""))
        return ""

    async def call_model(state: MessagesState) -> dict[str, list[BaseMessage]]:
        messages = list(state["messages"])
        now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
        tool_names = ", ".join(t.name for t in wrapped_tools) if wrapped_tools else "none"
        runtime_context = f"Current local date/time: {now_str}. Available tools: {tool_names}."

        user_memory_context = ""
        if memory_manager is not None and user_id_getter is not None:
            active_uid = user_id_getter()
            if active_uid:
                latest_query = _latest_user_query(messages)
                user_memory_context = memory_manager.build_user_context_prompt(
                    active_uid, latest_query
                )

        if not messages or not isinstance(messages[0], SystemMessage):
            sys_parts = [effective_prompt, runtime_context]
            if user_memory_context:
                sys_parts.append(user_memory_context)
            messages = [
                SystemMessage(content="\n\n".join(p for p in sys_parts if p)),
                *messages,
            ]
        else:
            base_sys = str(messages[0].content).strip()
            parts = [base_sys]
            if "Tool & Safety Rules:" not in base_sys:
                parts.append(HITL_SYSTEM_ADDON)
            parts.append(runtime_context)
            if user_memory_context:
                parts.append(user_memory_context)
            messages[0] = SystemMessage(content="\n\n".join(p for p in parts if p))

        response = await bound_model.ainvoke(messages)
        if isinstance(response, AIMessage) and isinstance(response.content, str):
            cleaned = strip_think_tags(response.content)
            if cleaned != response.content:
                response = response.model_copy(update={"content": cleaned})
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model)
    builder.add_edge(START, "agent")

    if wrapped_tools:
        builder.add_node("tools", ToolNode(wrapped_tools))
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")
    else:
        builder.add_edge("agent", END)

    return builder.compile()


@dataclass
class AssistantAgentBundle:
    """Container holding the compiled LangGraph agent, MCP manager, HITL, and telemetry."""

    graph: CompiledStateGraph
    mcp_manager: MultiServerMCPManager
    guardrail: HITLGuardrail
    telemetry: TelemetryTracker
    tools: list[BaseTool] = field(default_factory=list)
    memory_manager: UserMemoryManager | None = None
    response_cache: ResponseCache | None = None
    user_id_getter: Callable[[], str | None] | None = None

    async def aclose(self) -> None:
        """Shut down all managed MCP subprocesses."""
        await self.mcp_manager.close()


async def create_assistant_agent(
    settings: Settings | None = None,
    *,
    mcp_configs: Sequence[MCPServerConfig] | None = None,
    guardrail: HITLGuardrail | None = None,
    telemetry: TelemetryTracker | None = None,
    model: BaseChatModel | None = None,
    system_prompt: str = SPOKEN_SYSTEM_PROMPT,
    skip_unready_servers: bool = True,
    enable_os_tools: bool | None = None,
    memory_manager: UserMemoryManager | None = None,
    response_cache: ResponseCache | None = None,
    user_id_getter: Callable[[], str | None] | None = None,
) -> AssistantAgentBundle:
    """Connect MCP servers, wrap tools with HITL, and compile the LangGraph agent."""
    active_telemetry = telemetry or TelemetryTracker()
    active_guardrail = guardrail or HITLGuardrail(telemetry=active_telemetry)
    os_enabled = (
        enable_os_tools
        if enable_os_tools is not None
        else (settings.enable_os_tools if settings is not None else True)
    )
    manager = MultiServerMCPManager(
        mcp_configs,
        skip_unready=skip_unready_servers,
        enable_os_tools=os_enabled,
    )
    raw_tools = await manager.connect()

    all_raw_tools: list[BaseTool] = list(raw_tools)
    server_lookup = dict(manager.tool_server_map)
    if memory_manager is not None and user_id_getter is not None:
        from assistant.memory.user_memory import build_memory_tools

        existing = {t.name for t in all_raw_tools}
        for mem_tool in build_memory_tools(memory_manager, user_id_getter):
            if mem_tool.name not in existing:
                all_raw_tools.append(mem_tool)
                server_lookup[mem_tool.name] = "user_memory"

    wrapped_tools = wrap_tools_with_hitl(
        all_raw_tools,
        active_guardrail,
        telemetry=active_telemetry,
        server_lookup=server_lookup,
    )
    graph = build_agent_graph(
        model=model,
        tools=wrapped_tools,
        guardrail=active_guardrail,
        telemetry=active_telemetry,
        server_lookup=server_lookup,
        system_prompt=system_prompt,
        settings=settings,
        memory_manager=memory_manager,
        response_cache=response_cache,
        user_id_getter=user_id_getter,
    )
    return AssistantAgentBundle(
        graph=graph,
        mcp_manager=manager,
        guardrail=active_guardrail,
        telemetry=active_telemetry,
        tools=wrapped_tools,
        memory_manager=memory_manager,
        response_cache=response_cache,
        user_id_getter=user_id_getter,
    )
