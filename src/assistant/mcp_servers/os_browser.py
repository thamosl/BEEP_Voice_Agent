"""OS and Browser FastMCP stdio server providing safe URL, web search, and app launch tools."""

from __future__ import annotations

import os
import shutil
import subprocess
import webbrowser
from pathlib import Path
from urllib.parse import urlencode, urlparse

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("os-browser")

ALLOWED_URL_SCHEMES = frozenset({"http", "https"})

# Strict allowlist mapping friendly names to safe Windows executable candidates.
ALLOWED_APPS: dict[str, tuple[str, ...]] = {
    "chrome": (
        "chrome.exe",
        r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
        r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
        r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
    ),
    "notepad": ("notepad.exe",),
    "calculator": ("calc.exe",),
    "vscode": (
        "Code.exe",
        r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe",
        r"%ProgramFiles%\Microsoft VS Code\Code.exe",
        "code.cmd",
    ),
    "explorer": ("explorer.exe",),
    "terminal": ("wt.exe", "powershell.exe", "cmd.exe"),
    "edge": (
        "msedge.exe",
        r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
        r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe",
    ),
}

# Friendly aliases normalized to canonical desktop or web app keys.
APP_ALIASES: dict[str, str] = {
    "google chrome": "chrome",
    "microsoft edge": "edge",
    "ms edge": "edge",
    "vs code": "vscode",
    "visual studio code": "vscode",
    "calc": "calculator",
    "file explorer": "explorer",
    "windows terminal": "terminal",
    "google calendar": "calendar",
    "google drive": "drive",
    "mail": "gmail",
    "google mail": "gmail",
    "whatsapp desktop": "whatsapp",
    "whatsapp web": "whatsapp",
}

# Allowlisted Windows Store / MSIX desktop apps: app -> (package_dir_prefix, AUMID).
STORE_APP_IDS: dict[str, tuple[str, str]] = {
    "whatsapp": ("5319275A.WhatsAppDesktop", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"),
    "spotify": ("SpotifyAB.SpotifyMusic", "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"),
}

# Allowlisted web app URLs opened in the default browser via open_url().
WEB_APP_URLS: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "calendar": "https://calendar.google.com",
    "gmail": "https://mail.google.com",
    "drive": "https://drive.google.com",
    "whatsapp": "https://web.whatsapp.com",
    "spotify": "https://open.spotify.com",
    "instagram": "https://www.instagram.com",
    "github": "https://github.com",
}


def _resolve_app_executable(candidates: tuple[str, ...]) -> str:
    """Resolve the first available executable from a static allowlist tuple."""
    for candidate in candidates:
        expanded = os.path.expandvars(candidate)
        if "%" in expanded:
            continue
        if os.path.sep in expanded or (os.path.altsep and os.path.altsep in expanded):
            if os.path.isfile(expanded):
                return expanded
            continue
        resolved = shutil.which(expanded)
        if resolved:
            return resolved
    return candidates[0]


@mcp.tool()
def open_url(url: str) -> str:
    """Validate an http/https URL and open it in the default web browser."""
    cleaned = url.strip()
    if not cleaned:
        return "Error: URL cannot be empty."
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        return "Error: URL contains invalid control characters."

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_URL_SCHEMES:
        display_scheme = scheme or "missing"
        return (
            f"Error: Invalid URL scheme '{display_scheme}'. "
            "Only http and https URLs are allowed."
        )
    if not parsed.netloc:
        return "Error: URL must include a valid host."

    opened = webbrowser.open(cleaned)
    if not opened:
        return f"Error: Browser did not open URL: {cleaned}"
    return f"Opened URL in browser: {cleaned}"


@mcp.tool()
def search_web(query: str, site: str | None = None) -> str:
    """Build a URL-encoded Google search URL (with optional site filter) and open it."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return "Error: Search query cannot be empty."

    search_term = cleaned_query
    if site is not None:
        cleaned_site = site.strip()
        if cleaned_site:
            cleaned_site = (
                cleaned_site.removeprefix("https://")
                .removeprefix("http://")
                .strip("/")
            )
            if cleaned_site:
                search_term = f"{cleaned_query} site:{cleaned_site}"

    encoded_params = urlencode({"q": search_term})
    search_url = f"https://www.google.com/search?{encoded_params}"
    return open_url(search_url)


def _resolve_store_app_aumid(package_prefix: str, aumid: str) -> str | None:
    """Return the Store AUMID if the corresponding Windows package is installed."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        return None
    packages_dir = Path(local_app_data) / "Packages"
    if not packages_dir.is_dir():
        return None
    for entry in packages_dir.iterdir():
        if entry.name.startswith(package_prefix):
            return aumid
    return None


@mcp.tool()
def launch_app(app_name: str) -> str:
    """Launch an allowlisted desktop or web app (e.g. chrome, whatsapp, youtube, calendar, gmail, drive)."""
    normalized = app_name.strip().lower()
    normalized = APP_ALIASES.get(normalized, normalized)

    candidates = ALLOWED_APPS.get(normalized)
    if candidates is not None:
        executable = _resolve_app_executable(candidates)
        try:
            subprocess.Popen(
                [executable],
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            return f"Error: Application '{normalized}' executable '{executable}' was not found."
        except OSError as exc:
            return f"Error: Failed to launch '{normalized}': {exc}"
        return f"Launched application: {normalized}"

    store_entry = STORE_APP_IDS.get(normalized)
    if store_entry is not None:
        aumid = _resolve_store_app_aumid(*store_entry)
        if aumid is not None:
            try:
                subprocess.Popen(
                    ["explorer.exe", f"shell:AppsFolder\\{aumid}"],
                    shell=False,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return f"Launched application: {normalized}"
            except OSError:
                pass

    web_url = WEB_APP_URLS.get(normalized)
    if web_url is not None:
        return open_url(web_url)

    all_allowed = sorted(set(ALLOWED_APPS) | set(STORE_APP_IDS) | set(WEB_APP_URLS))
    allowed = ", ".join(all_allowed)
    return (
        f"Error: Application '{app_name}' is not allowed. "
        f"Allowed applications: {allowed}."
    )


def main() -> None:
    """Run the OS & Browser MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
