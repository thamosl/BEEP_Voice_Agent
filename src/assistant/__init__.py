"""CLI entry point for the voice assistant."""

from __future__ import annotations

import argparse
import sys

from loguru import logger

from assistant.config import Settings
from assistant.voice.pipeline import list_audio_devices, run_sync


def _configure_logging(verbose: bool) -> None:
    """Configure loguru stderr formatting."""
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if verbose else "INFO")


def _print_devices() -> None:
    """Print available local audio input/output devices."""
    devices = list_audio_devices()
    if not devices:
        print("No audio devices detected.")
        return
    for dev in devices:
        roles = []
        if dev.max_input_channels > 0:
            roles.append(f"in:{dev.max_input_channels}ch")
        if dev.max_output_channels > 0:
            roles.append(f"out:{dev.max_output_channels}ch")
        role_str = ", ".join(roles) or "no-channels"
        print(f"[{dev.index}] {dev.name} ({role_str}, {dev.default_sample_rate}Hz)")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the voice assistant."""
    parser = argparse.ArgumentParser(description="Local Pipecat + Groq + MCP voice assistant")
    parser.add_argument(
        "--simple",
        action="store_true",
        help="Run direct GroqLLMService voice chat without LangGraph or MCP tools",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Disable the local FastAPI live telemetry dashboard server",
    )
    parser.add_argument(
        "--dashboard-host",
        type=str,
        default=None,
        help="Host interface for the local FastAPI dashboard (default: Settings.dashboard_host / 127.0.0.1)",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=None,
        help="Port for the local FastAPI telemetry dashboard (default: Settings.dashboard_port / 8765)",
    )
    parser.add_argument(
        "--no-os-tools",
        action="store_true",
        help="Disable OS & browser MCP tools (recommended when sharing a public tunnel)",
    )
    parser.add_argument(
        "--web-only",
        action="store_true",
        help="Run the web dashboard + LangGraph/MCP agent without local microphone/speaker hardware",
    )
    parser.add_argument(
        "--user-email",
        type=str,
        default=None,
        help="Default user email for voice memory and preferences",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List local microphone/speaker device indices and exit",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the assistant CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    if args.list_devices:
        _print_devices()
        return 0

    settings = Settings()
    if args.user_email:
        settings.default_user_email = args.user_email.strip()
    if args.no_os_tools:
        settings.enable_os_tools = False
    if args.dashboard_host:
        settings.dashboard_host = args.dashboard_host.strip()
    if args.dashboard_port is not None:
        settings.dashboard_port = args.dashboard_port

    try:
        run_sync(
            settings,
            use_agent=not args.simple,
            enable_dashboard=not args.no_dashboard,
            dashboard_host=settings.dashboard_host,
            dashboard_port=settings.dashboard_port,
            web_only=args.web_only,
        )
    except ValueError as exc:
        logger.error(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
