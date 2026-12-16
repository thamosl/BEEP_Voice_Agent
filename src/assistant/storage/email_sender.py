"""Optional stdlib SMTP helper for sending email verification OTP codes."""

from __future__ import annotations

import smtplib
from email.message import EmailMessage
from typing import Any

from loguru import logger


def _setting_value(settings: Any, key: str, default: Any = "") -> Any:
    if settings is None:
        return default
    if isinstance(settings, dict):
        return settings.get(key, default)
    return getattr(settings, key, default)


def send_verification_email(
    to_email: str,
    code: str,
    settings: Any = None,
) -> bool:
    """Send a 6-digit verification code via SMTP when configured.

    Returns ``True`` if the email was delivered via SMTP, or ``False`` cleanly when
    SMTP is not configured (allowing local mode to fall back gracefully).
    """
    smtp_host = str(_setting_value(settings, "smtp_host", "") or "").strip()
    if not smtp_host or not to_email or not code:
        return False

    smtp_port = int(_setting_value(settings, "smtp_port", 587) or 587)
    smtp_user = str(_setting_value(settings, "smtp_user", "") or "").strip()
    smtp_password = str(_setting_value(settings, "smtp_password", "") or "")
    smtp_from = (
        str(_setting_value(settings, "smtp_from", "") or "").strip()
        or smtp_user
        or "noreply@assistant.local"
    )

    msg = EmailMessage()
    msg["Subject"] = "Your Assistant verification code"
    msg["From"] = smtp_from
    msg["To"] = to_email.strip()
    msg.set_content(
        f"Your 6-digit verification code is: {code.strip()}\n\n"
        "This code expires in 15 minutes. If you did not request this, you can ignore this email.\n"
    )

    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=10) as client:
                if smtp_user:
                    client.login(smtp_user, smtp_password)
                client.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as client:
                client.ehlo()
                if client.has_extn("starttls"):
                    client.starttls()
                    client.ehlo()
                if smtp_user:
                    client.login(smtp_user, smtp_password)
                client.send_message(msg)
        return True
    except Exception as exc:
        logger.warning("Failed to send verification email to {}: {}", to_email, exc)
        return False
