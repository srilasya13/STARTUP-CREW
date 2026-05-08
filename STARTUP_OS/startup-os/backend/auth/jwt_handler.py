"""StartupOS — JWT Handler (stateless, standards-compliant)"""
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Optional

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def get_password_hash(password: str) -> str:
    """SHA-256 hash with server-side pepper from SECRET_KEY."""
    return hashlib.sha256((password + settings.SECRET_KEY).encode()).hexdigest()


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return get_password_hash(plain_password) == hashed_password


def create_access_token(subject: str, expires_delta: Optional[timedelta] = None) -> str:
    """Create a signed JWT access token."""
    try:
        import jwt
        expire = datetime.now(timezone.utc) + (
            expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
        )
        payload = {"sub": subject, "exp": expire, "iat": datetime.now(timezone.utc)}
        return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    except ImportError:
        import uuid
        logger.warning("PyJWT not installed — returning mock token")
        return f"mock_{subject}_{uuid.uuid4().hex[:8]}"


def decode_token(token: str) -> Optional[dict]:
    """Decode and validate a JWT. Returns payload dict or None on failure."""
    try:
        import jwt
        return jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
    except Exception as exc:
        logger.debug(f"Token decode failed: {exc}")
        return None
