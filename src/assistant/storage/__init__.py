"""SQLite database, authentication, trial tracking, email OTP, and rate limiting storage."""

from assistant.storage.auth import (
    AuthError,
    AuthService,
    DuplicateUserError,
    EmailNotVerifiedError,
    InvalidCredentialsError,
    InvalidEmailError,
    InvalidVerificationCodeError,
    UserRecord,
    WeakPasswordError,
)
from assistant.storage.database import AssistantDatabase
from assistant.storage.email_sender import send_verification_email
from assistant.storage.rate_limit import RateLimitResult, RateLimiter
from assistant.storage.trial import TrialStatus, TrialTracker

__all__ = [
    "AssistantDatabase",
    "AuthError",
    "AuthService",
    "DuplicateUserError",
    "EmailNotVerifiedError",
    "InvalidCredentialsError",
    "InvalidEmailError",
    "InvalidVerificationCodeError",
    "RateLimitResult",
    "RateLimiter",
    "TrialStatus",
    "TrialTracker",
    "UserRecord",
    "WeakPasswordError",
    "send_verification_email",
]
