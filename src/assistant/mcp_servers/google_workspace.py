"""Gmail, Google Calendar, Google Drive, and YouTube FastMCP stdio server."""

from __future__ import annotations

import base64
import contextlib
import html
import os
import re
import sys
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from mcp.server.fastmcp import FastMCP

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/youtube.readonly",
]

DEFAULT_TIMEZONE = "Asia/Kolkata"
MAX_BODY_CHARS = 8000

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CREDENTIALS_PATH = Path("config/credentials/credentials.json")
FALLBACK_CREDENTIALS_PATH = Path("config/credintials/credentials.json")
DEFAULT_TOKEN_PATH = Path("config/credentials/token.json")

_DRIVE_EXPORT_MIME_MAP = {
    "application/vnd.google-apps.document": "text/plain",
    "application/vnd.google-apps.spreadsheet": "text/csv",
    "application/vnd.google-apps.presentation": "text/plain",
}

_TEXT_MIME_EXACT = {
    "application/json",
    "application/xml",
    "application/javascript",
    "application/x-yaml",
    "application/csv",
}

_DRIVE_OPERATOR_RE = re.compile(
    r"\b(?:contains|in\s+parents|mimeType|trashed)\b|=",
    flags=re.IGNORECASE,
)

mcp = FastMCP("google-workspace")


def _resolve_path(env_var: str, default_rel: Path) -> Path:
    """Resolve credential/token path from env override, CWD, or project root."""
    override = os.environ.get(env_var)
    if override:
        return Path(override)
    if default_rel.exists():
        return default_rel
    project_candidate = PROJECT_ROOT / default_rel
    if project_candidate.exists():
        return project_candidate
    if default_rel.parent.exists():
        return default_rel
    if project_candidate.parent.exists():
        return project_candidate
    return default_rel


def get_credentials(
    credentials_path: Path | None = None,
    token_path: Path | None = None,
) -> Credentials:
    """Load, refresh, or run OAuth2 Desktop flow for Google Workspace credentials."""
    creds_file = credentials_path
    if creds_file is None:
        creds_file = _resolve_path("GOOGLE_CREDENTIALS_PATH", DEFAULT_CREDENTIALS_PATH)
        if not creds_file.exists() and not os.environ.get("GOOGLE_CREDENTIALS_PATH"):
            typo_candidate = _resolve_path(
                "GOOGLE_CREDENTIALS_PATH", FALLBACK_CREDENTIALS_PATH
            )
            if typo_candidate.exists():
                creds_file = typo_candidate
    token_file = token_path or _resolve_path("GOOGLE_TOKEN_PATH", DEFAULT_TOKEN_PATH)

    creds: Credentials | None = None
    if token_file.exists():
        # Do not pass SCOPES here so the token retains its actual granted scopes on disk.
        creds = Credentials.from_authorized_user_file(str(token_file))
        if not creds.has_scopes(SCOPES):
            creds = None

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except RefreshError:
                creds = None

        if not creds or not creds.valid:
            if not creds_file.exists():
                raise FileNotFoundError(
                    f"Missing Google OAuth client credentials at '{creds_file}'. "
                    "Follow docs/google_oauth_setup.md to create a Desktop OAuth2 client "
                    "and save it to config/credentials/credentials.json."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(creds_file), SCOPES)
            # Redirect stdout to stderr so browser-auth prompts never corrupt MCP stdio JSON-RPC.
            with contextlib.redirect_stdout(sys.stderr):
                creds = flow.run_local_server(port=0)

        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(creds.to_json(), encoding="utf-8")

    return creds


def get_gmail_service() -> Any:
    """Build an authenticated Gmail v1 API client."""
    return build("gmail", "v1", credentials=get_credentials(), cache_discovery=False)


def get_calendar_service() -> Any:
    """Build an authenticated Google Calendar v3 API client."""
    return build("calendar", "v3", credentials=get_credentials(), cache_discovery=False)


def get_drive_service() -> Any:
    """Build an authenticated Google Drive v3 API client."""
    return build("drive", "v3", credentials=get_credentials(), cache_discovery=False)


def get_youtube_service() -> Any:
    """Build an authenticated YouTube Data v3 API client."""
    return build("youtube", "v3", credentials=get_credentials(), cache_discovery=False)


def _resolve_timezone(tz_name: str) -> tzinfo:
    """Resolve an IANA timezone name with safe Windows fallbacks for common zones."""
    cleaned = tz_name.strip()
    try:
        return ZoneInfo(cleaned)
    except ZoneInfoNotFoundError as exc:
        if cleaned == "Asia/Kolkata":
            return timezone(timedelta(hours=5, minutes=30), name="Asia/Kolkata")
        if cleaned in ("UTC", "Etc/UTC"):
            return timezone.utc
        raise ValueError(f"Unknown or unavailable timezone: '{tz_name}'.") from exc


def _parse_date_range(
    date_range: str,
    tz_name: str = DEFAULT_TIMEZONE,
    *,
    now: datetime | None = None,
) -> tuple[str, str]:
    """Convert a date_range string into RFC3339 (timeMin, timeMax) bounds."""
    tz = _resolve_timezone(tz_name)
    current = now.astimezone(tz) if now is not None else datetime.now(tz)
    today = current.date()
    normalized = date_range.strip().lower()

    if normalized == "today":
        start_date = today
        end_date = today
    elif normalized == "tomorrow":
        start_date = today + timedelta(days=1)
        end_date = start_date
    elif normalized == "this week":
        start_date = today - timedelta(days=today.weekday())
        end_date = start_date + timedelta(days=6)
    elif ":" in normalized:
        parts = date_range.strip().split(":", maxsplit=1)
        try:
            start_date = date.fromisoformat(parts[0].strip())
            end_date = date.fromisoformat(parts[1].strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid date range '{date_range}'. Expected 'YYYY-MM-DD:YYYY-MM-DD'."
            ) from exc
        if end_date < start_date:
            raise ValueError(
                f"Invalid date range '{date_range}': end date must be on or after start date."
            )
    else:
        raise ValueError(
            f"Unsupported date_range '{date_range}'. "
            "Use 'today', 'tomorrow', 'this week', or 'YYYY-MM-DD:YYYY-MM-DD'."
        )

    time_min = datetime.combine(start_date, time.min, tzinfo=tz).isoformat()
    time_max = datetime.combine(end_date, time.max, tzinfo=tz).isoformat()
    return time_min, time_max


def _decode_base64url(data: str) -> str:
    """Decode base64url-encoded Gmail message payload bytes to UTF-8 text."""
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii")).decode(
        "utf-8", errors="replace"
    )


def _strip_html(raw_html: str) -> str:
    """Convert HTML email content to readable plain text."""
    without_blocks = re.sub(
        r"<(script|style)\b[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    without_tags = re.sub(r"<[^>]+>", " ", without_blocks)
    unescaped = html.unescape(without_tags)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", unescaped)).strip()


def _truncate_text(text: str, limit: int = MAX_BODY_CHARS) -> str:
    """Truncate long document or email content cleanly for voice context."""
    if len(text) > limit:
        return text[:limit] + "\n\n[Truncated]"
    return text


def _extract_email_body(payload: dict[str, Any]) -> str:
    """Recursively extract text/plain (or stripped text/html) from a Gmail payload."""
    plain_parts: list[str] = []
    html_parts: list[str] = []

    def _walk(part: dict[str, Any]) -> None:
        mime_type = str(part.get("mimeType", "")).lower()
        body_data = part.get("body", {}).get("data")
        if body_data:
            decoded = _decode_base64url(body_data)
            if mime_type == "text/plain":
                plain_parts.append(decoded)
            elif mime_type == "text/html":
                html_parts.append(decoded)
            elif not mime_type.startswith("multipart/"):
                plain_parts.append(decoded)

        for child in part.get("parts", []) or []:
            _walk(child)

    _walk(payload)

    text = "\n\n".join(p.strip() for p in plain_parts if p.strip())
    if not text and html_parts:
        text = _strip_html("\n\n".join(html_parts))

    return _truncate_text(text)


def _headers_map(headers: list[dict[str, str]] | None) -> dict[str, str]:
    """Convert Gmail header list to a case-insensitive lookup dict."""
    return {
        str(h.get("name", "")).lower(): str(h.get("value", ""))
        for h in (headers or [])
    }


def _build_drive_query(query: str) -> str:
    """Build a Google Drive v3 search query from plain text or raw Drive syntax."""
    cleaned = query.strip()
    if not cleaned:
        return "trashed = false"
    if _DRIVE_OPERATOR_RE.search(cleaned):
        if "trashed" in cleaned.lower():
            return cleaned
        return f"({cleaned}) and trashed = false"
    escaped = cleaned.replace("\\", "\\\\").replace("'", "\\'")
    return f"(name contains '{escaped}' or fullText contains '{escaped}') and trashed = false"


@mcp.tool()
def search_emails(query: str, max_results: int = 10) -> str:
    """Search Gmail messages matching a query string and return summaries."""
    if not query or not query.strip():
        return "Error: Search query cannot be empty."
    if max_results < 1:
        return "Error: max_results must be at least 1."

    clamped_max = min(max_results, 100)
    try:
        service = get_gmail_service()
        response = (
            service.users()
            .messages()
            .list(userId="me", q=query.strip(), maxResults=clamped_max)
            .execute()
        )
        messages = response.get("messages", [])
        if not messages:
            return f"No emails found matching query: {query}"

        lines: list[str] = [f"Found {len(messages)} email(s) for '{query}':"]
        for item in messages:
            msg_id = item["id"]
            detail = (
                service.users()
                .messages()
                .get(
                    userId="me",
                    id=msg_id,
                    format="metadata",
                    metadataHeaders=["From", "Subject", "Date"],
                )
                .execute()
            )
            hdrs = _headers_map(detail.get("payload", {}).get("headers"))
            subject = hdrs.get("subject", "(No Subject)")
            sender = hdrs.get("from", "Unknown")
            date_str = hdrs.get("date", "")
            snippet = html.unescape(detail.get("snippet", "")).strip()
            lines.append(
                f"- ID: {msg_id} | Subject: {subject} | From: {sender} | "
                f"Date: {date_str} | Snippet: {snippet}"
            )
        return "\n".join(lines)
    except (FileNotFoundError, HttpError, ValueError, RuntimeError) as exc:
        return f"Error searching emails: {exc}"


@mcp.tool()
def get_email_body(email_id: str) -> str:
    """Fetch full headers and decoded body text for a Gmail message ID."""
    if not email_id or not email_id.strip():
        return "Error: email_id cannot be empty."

    try:
        service = get_gmail_service()
        message = (
            service.users()
            .messages()
            .get(userId="me", id=email_id.strip(), format="full")
            .execute()
        )
        payload = message.get("payload", {})
        hdrs = _headers_map(payload.get("headers"))
        body = _extract_email_body(payload) or html.unescape(
            message.get("snippet", "")
        ).strip()

        return "\n".join(
            [
                f"ID: {message.get('id', email_id)}",
                f"Subject: {hdrs.get('subject', '(No Subject)')}",
                f"From: {hdrs.get('from', 'Unknown')}",
                f"To: {hdrs.get('to', '')}",
                f"Date: {hdrs.get('date', '')}",
                "",
                body or "(Empty email body)",
            ]
        )
    except (FileNotFoundError, HttpError, ValueError, RuntimeError) as exc:
        return f"Error reading email '{email_id}': {exc}"


@mcp.tool()
def list_events(date_range: str = "today", timezone: str = DEFAULT_TIMEZONE) -> str:
    """List Google Calendar events for 'today', 'tomorrow', 'this week', or 'YYYY-MM-DD:YYYY-MM-DD'."""
    try:
        time_min, time_max = _parse_date_range(date_range, timezone)
        service = get_calendar_service()
        response = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=time_min,
                timeMax=time_max,
                singleEvents=True,
                orderBy="startTime",
                timeZone=timezone,
            )
            .execute()
        )
        events = response.get("items", [])
        if not events:
            return f"No calendar events found for '{date_range}' ({timezone})."

        lines: list[str] = [
            f"Found {len(events)} event(s) for '{date_range}' ({timezone}):"
        ]
        for ev in events:
            summary = ev.get("summary", "(Untitled event)")
            start = ev.get("start", {}).get("dateTime") or ev.get("start", {}).get(
                "date", ""
            )
            end = ev.get("end", {}).get("dateTime") or ev.get("end", {}).get("date", "")
            location = ev.get("location", "")
            line = f"- {summary} | {start} to {end} | ID: {ev.get('id', '')}"
            if location:
                line += f" | Location: {location}"
            lines.append(line)
        return "\n".join(lines)
    except (FileNotFoundError, HttpError, ValueError, RuntimeError) as exc:
        return f"Error listing calendar events: {exc}"


@mcp.tool()
def create_event(
    summary: str,
    start_iso: str,
    end_iso: str,
    description: str = "",
    attendees: list[str] | None = None,
) -> str:
    """Create a Google Calendar event on the primary calendar."""
    if not summary or not summary.strip():
        return "Error: Event summary cannot be empty."

    try:
        start_dt = datetime.fromisoformat(start_iso.strip())
        end_dt = datetime.fromisoformat(end_iso.strip())
    except ValueError as exc:
        return f"Error: Invalid ISO datetime format ({exc})."

    default_tz = _resolve_timezone(DEFAULT_TIMEZONE)
    start_naive = start_dt.tzinfo is None
    end_naive = end_dt.tzinfo is None
    if start_naive:
        start_dt = start_dt.replace(tzinfo=default_tz)
    if end_naive:
        end_dt = end_dt.replace(tzinfo=default_tz)

    if end_dt <= start_dt:
        return "Error: Event end time must be after start time."

    event_body: dict[str, Any] = {
        "summary": summary.strip(),
        "start": {"dateTime": start_dt.isoformat()},
        "end": {"dateTime": end_dt.isoformat()},
    }
    if start_naive:
        event_body["start"]["timeZone"] = DEFAULT_TIMEZONE
    if end_naive:
        event_body["end"]["timeZone"] = DEFAULT_TIMEZONE
    if description and description.strip():
        event_body["description"] = description.strip()
    if attendees:
        cleaned_attendees = [
            {"email": email.strip()} for email in attendees if email and email.strip()
        ]
        if cleaned_attendees:
            event_body["attendees"] = cleaned_attendees

    try:
        service = get_calendar_service()
        created = (
            service.events().insert(calendarId="primary", body=event_body).execute()
        )
        return (
            f"Created event '{created.get('summary', summary.strip())}' "
            f"from {start_dt.isoformat()} to {end_dt.isoformat()} "
            f"(ID: {created.get('id', 'unknown')})."
        )
    except (FileNotFoundError, HttpError, ValueError, RuntimeError) as exc:
        return f"Error creating calendar event: {exc}"


@mcp.tool()
def search_drive_files(query: str = "", max_results: int = 10) -> str:
    """Search or list Google Drive files by name or Drive query."""
    if max_results < 1:
        return "Error: max_results must be at least 1."

    clamped_max = min(max_results, 100)
    drive_query = _build_drive_query(query)
    try:
        service = get_drive_service()
        response = (
            service.files()
            .list(
                q=drive_query,
                pageSize=clamped_max,
                orderBy="modifiedTime desc",
                fields="files(id, name, mimeType, modifiedTime, webViewLink)",
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
            )
            .execute()
        )
        files = response.get("files", [])
        if not files:
            label = f"matching '{query}'" if query.strip() else "in Google Drive"
            return f"No Drive files found {label}."

        lines: list[str] = [f"Found {len(files)} Drive file(s):"]
        for item in files:
            name = item.get("name", "(Untitled)")
            file_id = item.get("id", "")
            mime_type = item.get("mimeType", "unknown")
            modified = item.get("modifiedTime", "")
            link = item.get("webViewLink", "")
            line = (
                f"- {name} | ID: {file_id} | Type: {mime_type} | "
                f"Modified: {modified}"
            )
            if link:
                line += f" | Link: {link}"
            lines.append(line)
        return "\n".join(lines)
    except (FileNotFoundError, HttpError, ValueError, RuntimeError) as exc:
        return f"Error searching Google Drive: {exc}"


@mcp.tool()
def read_drive_file(file_id: str) -> str:
    """Read a Google Doc/Sheet/Slide or plain-text file from Google Drive."""
    if not file_id or not file_id.strip():
        return "Error: file_id cannot be empty."

    cleaned_id = file_id.strip()
    try:
        service = get_drive_service()
        meta = (
            service.files()
            .get(
                fileId=cleaned_id,
                fields="id, name, mimeType, webViewLink",
                supportsAllDrives=True,
            )
            .execute()
        )
        name = meta.get("name", cleaned_id)
        mime_type = str(meta.get("mimeType", ""))
        link = meta.get("webViewLink", "")

        export_mime = _DRIVE_EXPORT_MIME_MAP.get(mime_type)
        if export_mime:
            raw_content = (
                service.files()
                .export(fileId=cleaned_id, mimeType=export_mime)
                .execute()
            )
        elif mime_type.startswith("text/") or mime_type in _TEXT_MIME_EXACT:
            raw_content = (
                service.files()
                .get_media(fileId=cleaned_id, supportsAllDrives=True)
                .execute()
            )
        else:
            extra = f" Link: {link}" if link else ""
            return (
                f"Cannot read Drive file '{name}' (ID: {cleaned_id}) as plain text "
                f"because its MIME type is '{mime_type}'.{extra}"
            )

        if isinstance(raw_content, bytes):
            text = raw_content.decode("utf-8", errors="replace")
        else:
            text = str(raw_content)

        body = _truncate_text(text.strip())
        return "\n".join(
            [
                f"File: {name}",
                f"ID: {meta.get('id', cleaned_id)}",
                f"Type: {mime_type}",
                "",
                body or "(Empty file)",
            ]
        )
    except (FileNotFoundError, HttpError, ValueError, RuntimeError) as exc:
        return f"Error reading Drive file '{cleaned_id}': {exc}"


@mcp.tool()
def search_youtube(query: str, max_results: int = 5) -> str:
    """Search YouTube videos by keyword and return titles, channels, and URLs."""
    if not query or not query.strip():
        return "Error: YouTube search query cannot be empty."
    if max_results < 1:
        return "Error: max_results must be at least 1."

    clamped_max = min(max_results, 50)
    try:
        service = get_youtube_service()
        response = (
            service.search()
            .list(
                part="snippet",
                q=query.strip(),
                type="video",
                maxResults=clamped_max,
            )
            .execute()
        )
        items = response.get("items", [])
        if not items:
            return f"No YouTube videos found for '{query}'."

        lines: list[str] = [f"Found {len(items)} YouTube video(s) for '{query}':"]
        for item in items:
            video_id = item.get("id", {}).get("videoId", "")
            snippet = item.get("snippet", {})
            title = html.unescape(snippet.get("title", "(Untitled)"))
            channel = html.unescape(snippet.get("channelTitle", "Unknown"))
            url = f"https://www.youtube.com/watch?v={video_id}" if video_id else ""
            lines.append(
                f"- {title} | Channel: {channel} | Video ID: {video_id} | URL: {url}"
            )
        return "\n".join(lines)
    except (FileNotFoundError, HttpError, ValueError, RuntimeError) as exc:
        return f"Error searching YouTube: {exc}"


@mcp.tool()
def list_my_youtube_playlists(max_results: int = 10) -> str:
    """List the authenticated user's YouTube playlists."""
    if max_results < 1:
        return "Error: max_results must be at least 1."

    clamped_max = min(max_results, 50)
    try:
        service = get_youtube_service()
        response = (
            service.playlists()
            .list(
                part="snippet,contentDetails",
                mine=True,
                maxResults=clamped_max,
            )
            .execute()
        )
        items = response.get("items", [])
        if not items:
            return "No YouTube playlists found for your account."

        lines: list[str] = [f"Found {len(items)} YouTube playlist(s):"]
        for item in items:
            playlist_id = item.get("id", "")
            snippet = item.get("snippet", {})
            details = item.get("contentDetails", {})
            title = html.unescape(snippet.get("title", "(Untitled playlist)"))
            count = details.get("itemCount", 0)
            url = (
                f"https://www.youtube.com/playlist?list={playlist_id}"
                if playlist_id
                else ""
            )
            lines.append(
                f"- {title} | Videos: {count} | ID: {playlist_id} | URL: {url}"
            )
        return "\n".join(lines)
    except (FileNotFoundError, HttpError, ValueError, RuntimeError) as exc:
        return f"Error listing YouTube playlists: {exc}"


def main() -> None:
    """Run the Google Workspace MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
