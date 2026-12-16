"""Unit tests for the Gmail, Google Calendar, Drive, and YouTube FastMCP server."""

from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from assistant.mcp_servers import google_workspace as gw


def _encode_b64url(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")


def test_missing_credentials_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    creds_path = tmp_path / "missing" / "credentials.json"
    token_path = tmp_path / "missing" / "token.json"
    monkeypatch.setenv("GOOGLE_CREDENTIALS_PATH", str(creds_path))
    monkeypatch.setenv("GOOGLE_TOKEN_PATH", str(token_path))

    with pytest.raises(FileNotFoundError, match="credentials.json"):
        gw.get_credentials()


def test_search_emails_returns_clear_message_when_credentials_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_CREDENTIALS_PATH", str(tmp_path / "credentials.json"))
    monkeypatch.setenv("GOOGLE_TOKEN_PATH", str(tmp_path / "token.json"))

    result = gw.search_emails("from:boss@example.com")
    assert "Error searching emails" in result
    assert "credentials.json" in result


def test_get_credentials_refreshes_expired_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token_path = tmp_path / "token.json"
    token_path.write_text('{"token": "old"}', encoding="utf-8")
    creds_path = tmp_path / "credentials.json"
    creds_path.write_text("{}", encoding="utf-8")

    fake_creds = MagicMock()
    fake_creds.valid = False
    fake_creds.expired = True
    fake_creds.refresh_token = "refresh-123"
    fake_creds.has_scopes.return_value = True
    fake_creds.to_json.return_value = json.dumps({"token": "refreshed"})

    def _do_refresh(_request: object) -> None:
        fake_creds.valid = True
        fake_creds.expired = False

    fake_creds.refresh.side_effect = _do_refresh
    monkeypatch.setattr(
        gw.Credentials,
        "from_authorized_user_file",
        staticmethod(lambda *_args, **_kwargs: fake_creds),
    )

    result = gw.get_credentials(credentials_path=creds_path, token_path=token_path)
    assert result is fake_creds
    fake_creds.has_scopes.assert_called_once_with(gw.SCOPES)
    fake_creds.refresh.assert_called_once()
    assert json.loads(token_path.read_text(encoding="utf-8"))["token"] == "refreshed"


def test_get_credentials_reauthorizes_when_token_lacks_new_scopes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token_path = tmp_path / "token.json"
    token_path.write_text(
        json.dumps(
            {
                "token": "old-token",
                "refresh_token": "old-refresh",
                "client_id": "cid",
                "client_secret": "csec",
                "scopes": [
                    "https://www.googleapis.com/auth/gmail.readonly",
                    "https://www.googleapis.com/auth/calendar.events",
                ],
            }
        ),
        encoding="utf-8",
    )
    creds_path = tmp_path / "credentials.json"
    creds_path.write_text('{"installed": {}}', encoding="utf-8")

    new_creds = MagicMock()
    new_creds.valid = True
    new_creds.to_json.return_value = json.dumps(
        {"token": "upgraded-token", "scopes": gw.SCOPES}
    )

    fake_flow = MagicMock()
    fake_flow.run_local_server.return_value = new_creds

    monkeypatch.setattr(
        gw.InstalledAppFlow,
        "from_client_secrets_file",
        staticmethod(lambda *_args, **_kwargs: fake_flow),
    )

    result = gw.get_credentials(credentials_path=creds_path, token_path=token_path)
    assert result is new_creds
    fake_flow.run_local_server.assert_called_once_with(port=0)
    assert json.loads(token_path.read_text(encoding="utf-8"))["token"] == "upgraded-token"


def test_get_credentials_runs_desktop_flow_and_saves_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    creds_path = tmp_path / "credentials.json"
    creds_path.write_text('{"installed": {}}', encoding="utf-8")
    token_path = tmp_path / "nested" / "token.json"

    fake_creds = MagicMock()
    fake_creds.valid = True
    fake_creds.to_json.return_value = json.dumps({"token": "new-oauth-token"})

    fake_flow = MagicMock()
    fake_flow.run_local_server.return_value = fake_creds

    monkeypatch.setattr(
        gw.InstalledAppFlow,
        "from_client_secrets_file",
        staticmethod(lambda *_args, **_kwargs: fake_flow),
    )

    result = gw.get_credentials(credentials_path=creds_path, token_path=token_path)
    assert result is fake_creds
    fake_flow.run_local_server.assert_called_once_with(port=0)
    assert json.loads(token_path.read_text(encoding="utf-8"))["token"] == "new-oauth-token"


def test_search_emails_formats_results(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_service = MagicMock()
    list_exec = (
        mock_service.users.return_value.messages.return_value.list.return_value.execute
    )
    list_exec.return_value = {"messages": [{"id": "msg-1"}, {"id": "msg-2"}]}

    get_mock = mock_service.users.return_value.messages.return_value.get
    get_mock.side_effect = [
        SimpleNamespace(
            execute=lambda: {
                "id": "msg-1",
                "snippet": "Standup at 10am",
                "payload": {
                    "headers": [
                        {"name": "Subject", "value": "Daily Sync"},
                        {"name": "From", "value": "alice@example.com"},
                        {"name": "Date", "value": "Mon, 15 Dec 2026 09:00:00 +0530"},
                    ]
                },
            }
        ),
        SimpleNamespace(
            execute=lambda: {
                "id": "msg-2",
                "snippet": "Invoice attached",
                "payload": {
                    "headers": [
                        {"name": "Subject", "value": "Invoice #42"},
                        {"name": "From", "value": "billing@example.com"},
                        {"name": "Date", "value": "Mon, 15 Dec 2026 08:30:00 +0530"},
                    ]
                },
            }
        ),
    ]
    monkeypatch.setattr(gw, "get_gmail_service", lambda: mock_service)

    output = gw.search_emails("is:unread", max_results=5)
    assert "Found 2 email(s)" in output
    assert "msg-1" in output
    assert "Daily Sync" in output
    assert "alice@example.com" in output
    assert "Invoice #42" in output
    mock_service.users.return_value.messages.return_value.list.assert_called_once_with(
        userId="me", q="is:unread", maxResults=5
    )


def test_get_email_body_decodes_multipart_plain_and_html_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_service = MagicMock()
    get_exec = (
        mock_service.users.return_value.messages.return_value.get.return_value.execute
    )
    get_exec.return_value = {
        "id": "msg-99",
        "payload": {
            "mimeType": "multipart/alternative",
            "headers": [
                {"name": "Subject", "value": "Project Update"},
                {"name": "From", "value": "bob@example.com"},
                {"name": "To", "value": "me@example.com"},
                {"name": "Date", "value": "Mon, 15 Dec 2026 10:00:00 +0530"},
            ],
            "parts": [
                {
                    "mimeType": "text/plain",
                    "body": {"data": _encode_b64url("Hello team, release is green.")},
                },
                {
                    "mimeType": "text/html",
                    "body": {"data": _encode_b64url("<p>Hello <b>team</b></p>")},
                },
            ],
        },
    }
    monkeypatch.setattr(gw, "get_gmail_service", lambda: mock_service)

    output = gw.get_email_body("msg-99")
    assert "Subject: Project Update" in output
    assert "From: bob@example.com" in output
    assert "Hello team, release is green." in output

    html_only_payload = {
        "mimeType": "text/html",
        "body": {
            "data": _encode_b64url(
                "<html><style>p{color:red}</style><body><p>Hi &amp; Welcome!</p></body></html>"
            )
        },
    }
    assert gw._extract_email_body(html_only_payload) == "Hi & Welcome!"


def test_parse_date_range_variants() -> None:
    tz = gw._resolve_timezone("Asia/Kolkata")
    fixed_now = datetime(2026, 12, 16, 14, 30, tzinfo=tz)

    t_min, t_max = gw._parse_date_range("today", "Asia/Kolkata", now=fixed_now)
    assert t_min.startswith("2026-12-16T00:00:00")
    assert t_max.startswith("2026-12-16T23:59:59")
    assert "+05:30" in t_min

    t_min, t_max = gw._parse_date_range("tomorrow", "Asia/Kolkata", now=fixed_now)
    assert t_min.startswith("2026-12-17T00:00:00")
    assert t_max.startswith("2026-12-17T23:59:59")

    t_min, t_max = gw._parse_date_range("this week", "Asia/Kolkata", now=fixed_now)
    assert t_min.startswith("2026-12-14T00:00:00")
    assert t_max.startswith("2026-12-20T23:59:59")

    t_min, t_max = gw._parse_date_range(
        "2026-12-20:2026-12-22", "Asia/Kolkata", now=fixed_now
    )
    assert t_min.startswith("2026-12-20T00:00:00")
    assert t_max.startswith("2026-12-22T23:59:59")

    with pytest.raises(ValueError, match="Unsupported date_range"):
        gw._parse_date_range("next year", "Asia/Kolkata", now=fixed_now)

    with pytest.raises(ValueError, match="end date must be on or after start date"):
        gw._parse_date_range("2026-12-22:2026-12-20", "Asia/Kolkata", now=fixed_now)


def test_list_events_formats_calendar_events(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_service = MagicMock()
    list_exec = mock_service.events.return_value.list.return_value.execute
    list_exec.return_value = {
        "items": [
            {
                "id": "evt-1",
                "summary": "Design Review",
                "start": {"dateTime": "2026-12-15T11:00:00+05:30"},
                "end": {"dateTime": "2026-12-15T12:00:00+05:30"},
                "location": "Room 4B",
            }
        ]
    }
    monkeypatch.setattr(gw, "get_calendar_service", lambda: mock_service)

    output = gw.list_events(date_range="today", timezone="Asia/Kolkata")
    assert "Found 1 event(s)" in output
    assert "Design Review" in output
    assert "Room 4B" in output
    assert "evt-1" in output
    call_kwargs = mock_service.events.return_value.list.call_args.kwargs
    assert call_kwargs["calendarId"] == "primary"
    assert call_kwargs["singleEvents"] is True
    assert call_kwargs["timeZone"] == "Asia/Kolkata"


def test_create_event_inserts_payload_and_validates_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_service = MagicMock()
    mock_service.events.return_value.insert.return_value.execute.return_value = {
        "id": "created-evt-1",
        "summary": "Lunch with Sam",
    }
    monkeypatch.setattr(gw, "get_calendar_service", lambda: mock_service)

    output = gw.create_event(
        summary="Lunch with Sam",
        start_iso="2026-12-16T13:00:00",
        end_iso="2026-12-16T14:00:00",
        description="Discuss Q1 roadmap",
        attendees=["sam@example.com"],
    )
    assert "Created event 'Lunch with Sam'" in output
    assert "created-evt-1" in output

    call_kwargs = mock_service.events.return_value.insert.call_args.kwargs
    assert call_kwargs["calendarId"] == "primary"
    body = call_kwargs["body"]
    assert body["summary"] == "Lunch with Sam"
    assert body["description"] == "Discuss Q1 roadmap"
    assert body["attendees"] == [{"email": "sam@example.com"}]
    assert body["start"]["timeZone"] == "Asia/Kolkata"
    assert "+05:30" in body["start"]["dateTime"]

    bad_range = gw.create_event(
        summary="Invalid",
        start_iso="2026-12-16T15:00:00+05:30",
        end_iso="2026-12-16T14:00:00+05:30",
    )
    assert "end time must be after start time" in bad_range


def test_search_drive_files_formats_results(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_service = MagicMock()
    mock_service.files.return_value.list.return_value.execute.return_value = {
        "files": [
            {
                "id": "drv-1",
                "name": "Q1 Roadmap",
                "mimeType": "application/vnd.google-apps.document",
                "modifiedTime": "2026-12-15T10:00:00Z",
                "webViewLink": "https://docs.google.com/document/d/drv-1",
            }
        ]
    }
    monkeypatch.setattr(gw, "get_drive_service", lambda: mock_service)

    output = gw.search_drive_files("Roadmap's", max_results=5)
    assert "Found 1 Drive file(s)" in output
    assert "Q1 Roadmap" in output
    assert "drv-1" in output
    assert "https://docs.google.com/document/d/drv-1" in output

    call_kwargs = mock_service.files.return_value.list.call_args.kwargs
    assert call_kwargs["pageSize"] == 5
    assert "Roadmap\\'s" in call_kwargs["q"]
    assert "trashed = false" in call_kwargs["q"]


def test_read_drive_file_exports_google_doc_and_reads_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_service = MagicMock()
    mock_service.files.return_value.get.return_value.execute.return_value = {
        "id": "doc-1",
        "name": "Meeting Notes",
        "mimeType": "application/vnd.google-apps.document",
        "webViewLink": "https://docs.google.com/document/d/doc-1",
    }
    mock_service.files.return_value.export.return_value.execute.return_value = (
        b"Action items: finalize launch plan."
    )
    monkeypatch.setattr(gw, "get_drive_service", lambda: mock_service)

    output = gw.read_drive_file("doc-1")
    assert "File: Meeting Notes" in output
    assert "Action items: finalize launch plan." in output
    mock_service.files.return_value.export.assert_called_once_with(
        fileId="doc-1", mimeType="text/plain"
    )

    # Plain text file via get_media
    mock_service.files.return_value.get.return_value.execute.return_value = {
        "id": "txt-1",
        "name": "notes.txt",
        "mimeType": "text/plain",
    }
    mock_service.files.return_value.get_media.return_value.execute.return_value = (
        b"Plain text body"
    )
    txt_output = gw.read_drive_file("txt-1")
    assert "Plain text body" in txt_output

    # Binary file returns clear message
    mock_service.files.return_value.get.return_value.execute.return_value = {
        "id": "bin-1",
        "name": "photo.png",
        "mimeType": "image/png",
        "webViewLink": "https://drive.google.com/file/d/bin-1",
    }
    bin_output = gw.read_drive_file("bin-1")
    assert "Cannot read Drive file 'photo.png'" in bin_output
    assert "image/png" in bin_output


def test_search_youtube_formats_results(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_service = MagicMock()
    mock_service.search.return_value.list.return_value.execute.return_value = {
        "items": [
            {
                "id": {"videoId": "abc123"},
                "snippet": {
                    "title": "Python &amp; MCP Tutorial",
                    "channelTitle": "Dev Channel",
                },
            }
        ]
    }
    monkeypatch.setattr(gw, "get_youtube_service", lambda: mock_service)

    output = gw.search_youtube("python mcp", max_results=3)
    assert "Found 1 YouTube video(s)" in output
    assert "Python & MCP Tutorial" in output
    assert "Dev Channel" in output
    assert "https://www.youtube.com/watch?v=abc123" in output
    mock_service.search.return_value.list.assert_called_once_with(
        part="snippet", q="python mcp", type="video", maxResults=3
    )


def test_list_my_youtube_playlists_formats_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_service = MagicMock()
    mock_service.playlists.return_value.list.return_value.execute.return_value = {
        "items": [
            {
                "id": "PL123",
                "snippet": {"title": "Watch &amp; Learn"},
                "contentDetails": {"itemCount": 14},
            }
        ]
    }
    monkeypatch.setattr(gw, "get_youtube_service", lambda: mock_service)

    output = gw.list_my_youtube_playlists(max_results=5)
    assert "Found 1 YouTube playlist(s)" in output
    assert "Watch & Learn" in output
    assert "Videos: 14" in output
    assert "https://www.youtube.com/playlist?list=PL123" in output
    mock_service.playlists.return_value.list.assert_called_once_with(
        part="snippet,contentDetails", mine=True, maxResults=5
    )
