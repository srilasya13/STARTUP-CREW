"""StartupOS — Authentication Routes (JWT, Pydantic-validated)"""
import uuid
import warnings
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status

from auth.jwt_handler import create_access_token, get_password_hash, verify_password
from auth.dependencies import get_current_user
from models.schemas import UserCreate, UserLogin
from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

# ---------------------------------------------------------------------------
# ⚠️  WARNING: In-memory store — data is lost on restart.
# Multi-worker deployments (uvicorn -w 4) will each have their own dict,
# so login will fail cross-worker.
# TODO: Replace with SQLAlchemy + PostgreSQL session (see database.py stub).
# ---------------------------------------------------------------------------
_USERS: dict[str, dict] = {}

# Warn loudly at import time if SECRET_KEY is still the insecure default.
if settings.SECRET_KEY == "dev-secret-key-change-in-production-32chars!!":
    warnings.warn(
        "⚠️  SECRET_KEY is set to the insecure hardcoded default. "
        "Set a strong random SECRET_KEY in your .env before deploying!",
        UserWarning,
        stacklevel=1,
    )

# Warn if no real LLM key is configured.
if not settings.OPENAI_API_KEY and not settings.ANTHROPIC_API_KEY:
    logger.warning(
        "⚠️  Neither OPENAI_API_KEY nor ANTHROPIC_API_KEY is set. "
        "All agents will use MockLLM — set credentials in .env for real AI responses."
    )


@router.post(
    "/register",
    summary="Register a new user",
    status_code=status.HTTP_201_CREATED,
)
async def register(body: UserCreate):
    """Create a new user account and return an access token."""
    email = body.email.lower()
    if email in _USERS:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

    user_id = str(uuid.uuid4())
    _USERS[email] = {
        "id": user_id,
        "email": email,
        "password": get_password_hash(body.password),
        "full_name": body.full_name,
        "company_name": body.company_name,
        "subscription_tier": "starter",
        "blueprints_used": 0,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    token = create_access_token(subject=user_id)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": user_id,
        "message": "Registration successful",
    }


@router.post("/login", summary="Login and get access token")
async def login(body: UserLogin):
    """Authenticate a user and return a JWT access token."""
    email = body.email.lower()
    user = _USERS.get(email)
    if not user or not verify_password(body.password, user["password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )
    token = create_access_token(subject=user["id"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {k: v for k, v in user.items() if k != "password"},
    }


@router.get("/me", summary="Get current user profile")
async def get_profile(current_user: dict = Depends(get_current_user)):
    """Returns the profile of the authenticated user."""
    user_id = current_user.get("sub")
    for user in _USERS.values():
        if user["id"] == user_id:
            return {k: v for k, v in user.items() if k != "password"}
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
