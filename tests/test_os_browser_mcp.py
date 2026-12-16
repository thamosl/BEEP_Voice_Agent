"""Unit tests for the OS & Browser FastMCP stdio server."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlparse

import pytest

from assistant.mcp_servers import os_browser


class TestOpenUrl:
    def test_opens_valid_https_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_open = MagicMock(return_value=True)
        monkeypatch.setattr(os_browser.webbrowser, "open", mock_open)

        result = os_browser.open_url("  https://example.com/docs?page=1  ")

        mock_open.assert_called_once_with("https://example.com/docs?page=1")
        assert result == "Opened URL in browser: https://example.com/docs?page=1"

    def test_opens_valid_http_url_case_insensitive_scheme(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_open = MagicMock(return_value=True)
        monkeypatch.setattr(os_browser.webbrowser, "open", mock_open)

        result = os_browser.open_url("HTTP://localhost:8080/health")

        mock_open.assert_called_once_with("HTTP://localhost:8080/health")
        assert "Opened URL" in result

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "   ",
            "file:///C:/Windows/System32/drivers/etc/hosts",
            "javascript:alert(1)",
            "JAVASCRIPT:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "ftp://example.com/file.txt",
            "ms-settings:windowsupdate",
            "example.com",
            "https://",
            "http://example.com/\nLocation: evil",
        ],
    )
    def test_rejects_unsafe_or_invalid_urls(
        self, monkeypatch: pytest.MonkeyPatch, bad_url: str
    ) -> None:
        mock_open = MagicMock(return_value=True)
        monkeypatch.setattr(os_browser.webbrowser, "open", mock_open)

        result = os_browser.open_url(bad_url)

        mock_open.assert_not_called()
        assert result.startswith("Error:")

    def test_reports_when_browser_returns_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_open = MagicMock(return_value=False)
        monkeypatch.setattr(os_browser.webbrowser, "open", mock_open)

        result = os_browser.open_url("https://example.com")

        mock_open.assert_called_once_with("https://example.com")
        assert result.startswith("Error:")


class TestSearchWeb:
    def test_builds_encoded_google_search_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_open = MagicMock(return_value=True)
        monkeypatch.setattr(os_browser.webbrowser, "open", mock_open)

        result = os_browser.search_web("python asyncio & fastmcp")

        assert result.startswith("Opened URL in browser: ")
        mock_open.assert_called_once()
        opened_url = mock_open.call_args.args[0]
        parsed = urlparse(opened_url)
        assert parsed.scheme == "https"
        assert parsed.netloc == "www.google.com"
        assert parsed.path == "/search"
        assert parse_qs(parsed.query) == {"q": ["python asyncio & fastmcp"]}

    def test_supports_optional_site_filter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_open = MagicMock(return_value=True)
        monkeypatch.setattr(os_browser.webbrowser, "open", mock_open)

        os_browser.search_web("fastmcp stdio", site="https://github.com/")

        opened_url = mock_open.call_args.args[0]
        parsed = urlparse(opened_url)
        assert parse_qs(parsed.query) == {"q": ["fastmcp stdio site:github.com"]}

    def test_calls_open_url_helper(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_open_url = MagicMock(return_value="Opened via mock")
        monkeypatch.setattr(os_browser, "open_url", mock_open_url)

        result = os_browser.search_web("weather bangalore")

        assert result == "Opened via mock"
        mock_open_url.assert_called_once_with(
            "https://www.google.com/search?q=weather+bangalore"
        )

    def test_rejects_empty_query(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_open = MagicMock(return_value=True)
        monkeypatch.setattr(os_browser.webbrowser, "open", mock_open)

        result = os_browser.search_web("   ")

        mock_open.assert_not_called()
        assert result.startswith("Error:")


class TestLaunchApp:
    @pytest.mark.parametrize(
        "app_name",
        ["chrome", "notepad", "calculator", "vscode", "explorer", "terminal"],
    )
    def test_launches_allowlisted_apps_without_shell(
        self, monkeypatch: pytest.MonkeyPatch, app_name: str
    ) -> None:
        mock_popen = MagicMock()
        monkeypatch.setattr(os_browser.subprocess, "Popen", mock_popen)
        monkeypatch.setattr(
            os_browser, "_resolve_app_executable", lambda candidates: candidates[0]
        )

        result = os_browser.launch_app(f"  {app_name.upper()}  ")

        assert result == f"Launched application: {app_name}"
        mock_popen.assert_called_once_with(
            [os_browser.ALLOWED_APPS[app_name][0]],
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    @pytest.mark.parametrize(
        "disallowed_app",
        [
            "",
            "   ",
            "cmd",
            "powershell",
            "regedit",
            "notepad.exe & calc.exe",
            "../notepad",
        ],
    )
    def test_rejects_non_allowlisted_apps(
        self, monkeypatch: pytest.MonkeyPatch, disallowed_app: str
    ) -> None:
        mock_popen = MagicMock()
        monkeypatch.setattr(os_browser.subprocess, "Popen", mock_popen)

        result = os_browser.launch_app(disallowed_app)

        mock_popen.assert_not_called()
        assert result.startswith("Error:")

    def test_handles_missing_executable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_popen = MagicMock(side_effect=FileNotFoundError("not found"))
        monkeypatch.setattr(os_browser.subprocess, "Popen", mock_popen)

        result = os_browser.launch_app("chrome")

        assert result.startswith("Error:")
        assert "not found" in result.lower()

    def test_handles_os_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_popen = MagicMock(side_effect=OSError("access denied"))
        monkeypatch.setattr(os_browser.subprocess, "Popen", mock_popen)

        result = os_browser.launch_app("notepad")

        assert result.startswith("Error:")
        assert "access denied" in result.lower()

    def test_resolve_app_executable_prefers_which_and_expands_env_paths(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        fake_exe = tmp_path / "chrome.exe"
        fake_exe.write_text("", encoding="utf-8")
        monkeypatch.setenv("CUSTOM_APP_DIR", str(tmp_path))
        monkeypatch.setattr(os_browser.shutil, "which", lambda _: None)

        resolved = os_browser._resolve_app_executable(
            ("chrome.exe", r"%CUSTOM_APP_DIR%\chrome.exe")
        )
        assert resolved == str(fake_exe)

        monkeypatch.setattr(
            os_browser.shutil, "which", lambda name: rf"C:\Windows\System32\{name}"
        )
        assert os_browser._resolve_app_executable(("notepad.exe",)) == (
            r"C:\Windows\System32\notepad.exe"
        )

    @pytest.mark.parametrize(
        ("app_input", "expected_url"),
        [
            ("youtube", "https://www.youtube.com"),
            ("calendar", "https://calendar.google.com"),
            ("Google Calendar", "https://calendar.google.com"),
            ("gmail", "https://mail.google.com"),
            ("drive", "https://drive.google.com"),
            ("instagram", "https://www.instagram.com"),
        ],
    )
    def test_launches_web_apps_via_open_url(
        self, monkeypatch: pytest.MonkeyPatch, app_input: str, expected_url: str
    ) -> None:
        mock_open = MagicMock(return_value=True)
        monkeypatch.setattr(os_browser.webbrowser, "open", mock_open)

        result = os_browser.launch_app(app_input)

        mock_open.assert_called_once_with(expected_url)
        assert result == f"Opened URL in browser: {expected_url}"

    def test_launches_whatsapp_store_app_when_installed_and_falls_back_to_web(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_popen = MagicMock()
        mock_open = MagicMock(return_value=True)
        monkeypatch.setattr(os_browser.subprocess, "Popen", mock_popen)
        monkeypatch.setattr(os_browser.webbrowser, "open", mock_open)

        monkeypatch.setattr(
            os_browser,
            "_resolve_store_app_aumid",
            lambda prefix, aumid: aumid,
        )
        res_desktop = os_browser.launch_app("whatsapp")
        assert res_desktop == "Launched application: whatsapp"
        mock_popen.assert_called_once_with(
            ["explorer.exe", r"shell:AppsFolder\5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"],
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        mock_open.assert_not_called()

        monkeypatch.setattr(
            os_browser,
            "_resolve_store_app_aumid",
            lambda prefix, aumid: None,
        )
        res_web = os_browser.launch_app("WhatsApp Web")
        assert res_web == "Opened URL in browser: https://web.whatsapp.com"
        mock_open.assert_called_once_with("https://web.whatsapp.com")


@pytest.mark.asyncio
async def test_fastmcp_registers_expected_tools() -> None:
    tools = await os_browser.mcp.list_tools()
    tool_names = {tool.name for tool in tools}
    assert tool_names == {"open_url", "search_web", "launch_app"}
