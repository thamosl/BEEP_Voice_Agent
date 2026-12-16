"""User registration, salted PBKDF2 password hashing, email OTP verification, and Google/session auth."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import time
import uuid
from dataclasses import dataclass
from typing import Any

from assistant.storage.database import AssistantDatabase

_EMAIL_RE = re.compile(
    r"^[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+$"
)
_GMAIL_DOMAINS = frozenset({"gmail.com", "googlemail.com"})
_GMAIL_LOCAL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.]*[a-z0-9])?$")

_HASH_ALGORITHM = "pbkdf2_sha256"
_DEFAULT_ITERATIONS = 200_000
_MIN_PASSWORD_LENGTH = 8
_DEFAULT_OTP_TTL_SECS = 900  # 15 minutes


class AuthError(ValueError):
    """Base error for authentication and user registration failures."""


class InvalidEmailError(AuthError):
    """Raised when an email address fails validation."""


class WeakPasswordError(AuthError):
    """Raised when a password does not satisfy minimum strength rules."""


class DuplicateUserError(AuthError):
    """Raised when attempting to register an already existing email."""


class InvalidCredentialsError(AuthError):
    """Raised when login credentials are invalid or the account is inactive."""


class EmailNotVerifiedError(AuthError):
    """Raised when password login is attempted before email verification completes."""


class InvalidVerificationCodeError(AuthError):
    """Raised when an email OTP verification code is missing, wrong, or expired."""


@dataclass(frozen=True, slots=True)
class UserRecord:
    """Public representation of an authenticated user (never includes password hash)."""

    id: str
    email: str
    display_name: str
    created_at: float
    last_login_at: float | None = None
    is_active: bool = True
    email_verified: bool = False
    auth_provider: str = "password"

    def to_dict(self) -> dict[str, Any]:
        """Serialize user record to a JSON-safe dictionary."""
        return {
            "id": self.id,
            "email": self.email,
            "display_name": self.display_name,
            "created_at": self.created_at,
            "last_login_at": self.last_login_at,
            "is_active": self.is_active,
            "email_verified": self.email_verified,
            "auth_provider": self.auth_provider,
        }


def normalize_email(email: str) -> str:
    """Strip whitespace and lowercase an email address."""
    return (email or "").strip().lower()


def validate_email(email: str) -> str:
    """Validate and normalize an email address (including Gmail local-part rules)."""
    normalized = normalize_email(email)
    if not normalized or len(normalized) > 254 or ".." in normalized:
        raise InvalidEmailError("Please provide a valid email address.")
    if not _EMAIL_RE.fullmatch(normalized):
        raise InvalidEmailError("Please provide a valid email address.")

    local, domain = normalized.split("@", 1)
    if not local or local.startswith(".") or local.endswith("."):
        raise InvalidEmailError("Please provide a valid email address.")
    if domain in _GMAIL_DOMAINS:
        base_local = local.split("+", 1)[0]
        if not base_local or not _GMAIL_LOCAL_RE.fullmatch(base_local):
            raise InvalidEmailError("Please provide a valid Gmail address.")
    return normalized


def validate_password(password: str) -> str:
    """Validate password length and non-empty content."""
    if not isinstance(password, str) or len(password) < _MIN_PASSWORD_LENGTH or not password.strip():
        raise WeakPasswordError(
            f"Password must be at least {_MIN_PASSWORD_LENGTH} characters long."
        )
    return password


def hash_password(password: str, *, iterations: int = _DEFAULT_ITERATIONS) -> str:
    """Hash a password using a random 16-byte salt and PBKDF2-HMAC-SHA256."""
    salt = secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"{_HASH_ALGORITHM}${iterations}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash using constant-time compare."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4:
        return False
    algo, iter_str, salt_hex, expected_hex = parts
    if algo != _HASH_ALGORITHM:
        return False
    try:
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    if iterations <= 0:
        return False
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(derived.hex(), expected_hex)


def _hash_otp(email: str, code: str) -> str:
    return hashlib.sha256(f"{email}:{code.strip()}".encode("utf-8")).hexdigest()


def _row_to_user(row: sqlite3.Row) -> UserRecord:
    return UserRecord(
        id=str(row["id"]),
        email=str(row["email"]),
        display_name=str(row["display_name"] or ""),
        created_at=float(row["created_at"]),
        last_login_at=float(row["last_login_at"]) if row["last_login_at"] is not None else None,
        is_active=bool(row["is_active"]),
        email_verified=bool(row["email_verified"]) if "email_verified" in row.keys() else False,
        auth_provider=str(row["auth_provider"] or "password")
        if "auth_provider" in row.keys()
        else "password",
    )


class AuthService:
    """Manages user registration, OTP email verification, Google login, and session tokens."""

    def __init__(self, db: AssistantDatabase, session_ttl_hours: int = 168) -> None:
        if session_ttl_hours <= 0:
            raise ValueError("session_ttl_hours must be positive.")
        self.db = db
        self.session_ttl_hours = int(session_ttl_hours)

    def register_user(
        self,
        email: str,
        password: str,
        display_name: str = "",
        *,
        require_verification: bool = False,
    ) -> UserRecord:
        """Create a new user account after validating email and password."""
        clean_email = validate_email(email)
        validate_password(password)
        clean_name = (display_name or "").strip()
        user_id = uuid.uuid4().hex
        now = time.time()
        pw_hash = hash_password(password)
        verified_flag = 0 if require_verification else 1

        try:
            with self.db.transaction() as conn:
                existing = conn.execute(
                    "SELECT id FROM users WHERE email = ?",
                    (clean_email,),
                ).fetchone()
                if existing is not None:
                    raise DuplicateUserError("An account with this email already exists.")
                conn.execute(
                    """
                    INSERT INTO users (
                        id, email, display_name, password_hash, created_at,
                        last_login_at, is_active, email_verified, auth_provider
                    )
                    VALUES (?, ?, ?, ?, ?, NULL, 1, ?, 'password')
                    """,
                    (user_id, clean_email, clean_name, pw_hash, now, verified_flag),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateUserError("An account with this email already exists.") from exc

        return UserRecord(
            id=user_id,
            email=clean_email,
            display_name=clean_name,
            created_at=now,
            last_login_at=None,
            is_active=True,
            email_verified=not require_verification,
            auth_provider="password",
        )

    def register_with_verification(
        self,
        email: str,
        password: str,
        display_name: str = "",
        *,
        ttl_secs: int = _DEFAULT_OTP_TTL_SECS,
    ) -> tuple[UserRecord, str]:
        """Register an unverified user and generate a 6-digit email verification OTP."""
        user = self.register_user(
            email,
            password,
            display_name=display_name,
            require_verification=True,
        )
        code = self.create_verification_code(user.email, ttl_secs=ttl_secs)
        return user, code

    def create_verification_code(
        self,
        email: str,
        *,
        ttl_secs: int = _DEFAULT_OTP_TTL_SECS,
        now: float | None = None,
    ) -> str:
        """Create and persist a fresh 6-digit verification code for an existing account."""
        if ttl_secs <= 0:
            raise ValueError("ttl_secs must be positive.")
        clean_email = validate_email(email)
        current = time.time() if now is None else float(now)
        code = f"{secrets.randbelow(1_000_000):06d}"
        code_hash = _hash_otp(clean_email, code)
        expires_at = current + float(ttl_secs)

        with self.db.transaction() as conn:
            user_row = conn.execute(
                "SELECT id, is_active FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()
            if user_row is None or not bool(user_row["is_active"]):
                raise InvalidCredentialsError("No active account found for this email.")
            conn.execute(
                "UPDATE email_verifications SET used = 1 WHERE email = ? AND used = 0",
                (clean_email,),
            )
            conn.execute(
                """
                INSERT INTO email_verifications (email, code_hash, expires_at, used, created_at)
                VALUES (?, ?, ?, 0, ?)
                """,
                (clean_email, code_hash, expires_at, current),
            )
        return code

    def verify_email_code(
        self,
        email: str,
        code: str,
        *,
        now: float | None = None,
    ) -> tuple[UserRecord, str]:
        """Verify a 6-digit email OTP, activate verification, and issue a session token."""
        clean_email = normalize_email(email)
        clean_code = (code or "").strip()
        if not clean_email or not clean_code:
            raise InvalidVerificationCodeError("Invalid or expired verification code.")

        current = time.time() if now is None else float(now)
        expected_hash = _hash_otp(clean_email, clean_code)

        with self.db.transaction() as conn:
            ver_row = conn.execute(
                """
                SELECT id, code_hash, expires_at
                FROM email_verifications
                WHERE email = ? AND used = 0
                ORDER BY id DESC
                LIMIT 1
                """,
                (clean_email,),
            ).fetchone()
            if ver_row is None:
                raise InvalidVerificationCodeError("Invalid or expired verification code.")
            if float(ver_row["expires_at"]) <= current:
                conn.execute(
                    "UPDATE email_verifications SET used = 1 WHERE id = ?",
                    (int(ver_row["id"]),),
                )
                raise InvalidVerificationCodeError("Verification code has expired.")
            if not hmac.compare_digest(expected_hash, str(ver_row["code_hash"])):
                raise InvalidVerificationCodeError("Invalid or expired verification code.")

            user_row = conn.execute(
                """
                SELECT id, email, display_name, created_at, last_login_at, is_active,
                       email_verified, auth_provider
                FROM users
                WHERE email = ? AND is_active = 1
                """,
                (clean_email,),
            ).fetchone()
            if user_row is None:
                raise InvalidCredentialsError("Account not found or inactive.")

            user_id = str(user_row["id"])
            session_now = time.time()
            conn.execute(
                "UPDATE email_verifications SET used = 1 WHERE id = ?",
                (int(ver_row["id"]),),
            )
            conn.execute(
                "UPDATE users SET email_verified = 1, last_login_at = ? WHERE id = ?",
                (session_now, user_id),
            )
            token = self._create_session_in_conn(conn, user_id, session_now)

        user = UserRecord(
            id=user_id,
            email=str(user_row["email"]),
            display_name=str(user_row["display_name"] or ""),
            created_at=float(user_row["created_at"]),
            last_login_at=session_now,
            is_active=True,
            email_verified=True,
            auth_provider=str(user_row["auth_provider"] or "password"),
        )
        return user, token

    def authenticate_user(
        self,
        email: str,
        password: str,
        *,
        require_verified: bool = True,
    ) -> tuple[UserRecord, str]:
        """Verify email and password, enforce verification if required, and return (UserRecord, token)."""
        clean_email = normalize_email(email)
        if not clean_email or not password:
            raise InvalidCredentialsError("Invalid email or password.")

        row = self.db.fetchone(
            """
            SELECT id, email, display_name, password_hash, created_at, last_login_at,
                   is_active, email_verified, auth_provider
            FROM users
            WHERE email = ?
            """,
            (clean_email,),
        )
        if row is None or not bool(row["is_active"]):
            raise InvalidCredentialsError("Invalid email or password.")
        if not verify_password(password, str(row["password_hash"])):
            raise InvalidCredentialsError("Invalid email or password.")
        if require_verified and not bool(row["email_verified"]):
            raise EmailNotVerifiedError(
                "Please verify your email address before signing in."
            )

        now = time.time()
        user_id = str(row["id"])

        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE users SET last_login_at = ? WHERE id = ?",
                (now, user_id),
            )
            token = self._create_session_in_conn(conn, user_id, now)

        user = UserRecord(
            id=user_id,
            email=str(row["email"]),
            display_name=str(row["display_name"] or ""),
            created_at=float(row["created_at"]),
            last_login_at=now,
            is_active=True,
            email_verified=bool(row["email_verified"]),
            auth_provider=str(row["auth_provider"] or "password"),
        )
        return user, token

    def authenticate_google_user(
        self,
        email: str,
        display_name: str = "",
    ) -> tuple[UserRecord, str]:
        """Upsert a Google-authenticated user (email_verified=True) and issue a session token."""
        clean_email = validate_email(email)
        clean_name = (display_name or "").strip()
        now = time.time()

        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT id, email, display_name, created_at, is_active
                FROM users
                WHERE email = ?
                """,
                (clean_email,),
            ).fetchone()

            if row is not None:
                if not bool(row["is_active"]):
                    raise InvalidCredentialsError("Account is inactive.")
                user_id = str(row["id"])
                final_name = clean_name or str(row["display_name"] or "")
                created_at = float(row["created_at"])
                conn.execute(
                    """
                    UPDATE users
                    SET display_name = ?,
                        email_verified = 1,
                        auth_provider = 'google',
                        last_login_at = ?
                    WHERE id = ?
                    """,
                    (final_name, now, user_id),
                )
            else:
                user_id = uuid.uuid4().hex
                final_name = clean_name
                created_at = now
                pw_hash = hash_password(secrets.token_urlsafe(24))
                conn.execute(
                    """
                    INSERT INTO users (
                        id, email, display_name, password_hash, created_at,
                        last_login_at, is_active, email_verified, auth_provider
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 1, 1, 'google')
                    """,
                    (user_id, clean_email, final_name, pw_hash, created_at, now),
                )

            token = self._create_session_in_conn(conn, user_id, now)

        user = UserRecord(
            id=user_id,
            email=clean_email,
            display_name=final_name,
            created_at=created_at,
            last_login_at=now,
            is_active=True,
            email_verified=True,
            auth_provider="google",
        )
        return user, token

    def get_user_by_session(self, token: str) -> UserRecord | None:
        """Resolve an active, unexpired session token to its UserRecord."""
        if not token or not isinstance(token, str):
            return None
        now = time.time()
        row = self.db.fetchone(
            """
            SELECT u.id, u.email, u.display_name, u.created_at, u.last_login_at,
                   u.is_active, u.email_verified, u.auth_provider, s.expires_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        )
        if row is None:
            return None
        if float(row["expires_at"]) <= now:
            self.db.execute("DELETE FROM sessions WHERE token = ?", (token,))
            return None
        if not bool(row["is_active"]):
            return None
        return _row_to_user(row)

    def get_user_by_id(self, user_id: str) -> UserRecord | None:
        """Fetch an active user record by ID."""
        if not user_id:
            return None
        row = self.db.fetchone(
            """
            SELECT id, email, display_name, created_at, last_login_at,
                   is_active, email_verified, auth_provider
            FROM users
            WHERE id = ? AND is_active = 1
            """,
            (user_id,),
        )
        return _row_to_user(row) if row is not None else None

    def get_user_by_email(self, email: str) -> UserRecord | None:
        """Fetch an active user record by normalized email."""
        clean_email = normalize_email(email)
        if not clean_email:
            return None
        row = self.db.fetchone(
            """
            SELECT id, email, display_name, created_at, last_login_at,
                   is_active, email_verified, auth_provider
            FROM users
            WHERE email = ? AND is_active = 1
            """,
            (clean_email,),
        )
        return _row_to_user(row) if row is not None else None

    def logout_session(self, token: str) -> bool:
        """Invalidate a session token. Returns True if a session was removed."""
        if not token:
            return False
        with self.db.transaction() as conn:
            cursor = conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            return cursor.rowcount > 0

    def ensure_user(
        self,
        email: str,
        display_name: str = "Voice User",
        password: str | None = None,
    ) -> UserRecord:
        """Return an existing active user for email, or create one for default/voice/trial usage."""
        clean_email = validate_email(email)
        existing = self.get_user_by_email(clean_email)
        if existing is not None:
            return existing

        secret_password = password if password is not None else secrets.token_urlsafe(24)
        try:
            return self.register_user(
                clean_email,
                secret_password,
                display_name=display_name,
                require_verification=False,
            )
        except DuplicateUserError:
            found = self.get_user_by_email(clean_email)
            if found is None:
                raise
            return found

    def _create_session_in_conn(
        self,
        conn: sqlite3.Connection,
        user_id: str,
        now: float,
    ) -> str:
        token = secrets.token_urlsafe(32)
        expires_at = now + self.session_ttl_hours * 3600.0
        conn.execute(
            """
            INSERT INTO sessions (token, user_id, created_at, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (token, user_id, now, expires_at),
        )
        return token
