"""
StartupOS Configuration — Pydantic Settings
============================================
Settings are loaded from environment variables / .env file.
All sensitive fields (SECRET_KEY, API keys) should be set via .env
and never committed to version control.
"""
import os
import secrets
import warnings
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

# Insecure hardcoded default — used ONLY to detect misconfiguration.
_INSECURE_DEFAULT_KEY = "dev-secret-key-change-in-production-32chars!!"


class Settings(BaseSettings):
    # ── App ───────────────────────────────────────────────────────────────────
    APP_NAME: str = "StartupOS"
    VERSION: str = "2.0.0"
    ENVIRONMENT: str = Field(default="development")
    HOST: str = Field(default="0.0.0.0")
    PORT: int = Field(default=8000)
    DEBUG: bool = Field(default=False)

    # ── Security ──────────────────────────────────────────────────────────────
    # ⚠️  NEVER deploy with the default value below.
    # Set SECRET_KEY to a strong random string in your .env:
    #   python -c "import secrets; print(secrets.token_hex(32))"
    SECRET_KEY: str = Field(default=_INSECURE_DEFAULT_KEY)
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24   # 24 hours
    REFRESH_TOKEN_EXPIRE_DAYS: int = 30
    ALGORITHM: str = "HS256"

    # ── CORS ──────────────────────────────────────────────────────────────────
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8000",
        "http://localhost:5173",
        "https://startup-os.io",
        "https://app.startup-os.io",
    ]

    # ── LLM ───────────────────────────────────────────────────────────────────
    LLM_PROVIDER: str = Field(default="openai")   # openai | anthropic | local
    OPENAI_API_KEY: Optional[str] = Field(default=None)
    ANTHROPIC_API_KEY: Optional[str] = Field(default=None)
    LLM_MODEL: str = Field(default="gpt-4o")
    REASONING_MODEL: str = Field(default="o1-preview")
    EMBEDDING_MODEL: str = Field(default="text-embedding-3-small")
    LLM_TEMPERATURE: float = 0.7
    LLM_MAX_TOKENS: int = 4096

    # ── Database ──────────────────────────────────────────────────────────────
    # Default: SQLite for local dev (no extra infra needed).
    # Production: use postgresql+asyncpg://user:pass@host:5432/startup_os
    # NOTE: asyncpg requires async SQLAlchemy sessions (see backend/database.py).
    DATABASE_URL: str = Field(
        default="sqlite:///./startup_os.db", env="DATABASE_URL"
    )
    REDIS_URL: str = Field(default="redis://localhost:6379")

    # ── Vector Store ──────────────────────────────────────────────────────────
    VECTOR_STORE: str = Field(default="faiss")   # faiss | pinecone | chroma
    FAISS_INDEX_PATH: str = Field(default="./data/faiss_index")
    PINECONE_API_KEY: Optional[str] = Field(default=None)
    PINECONE_INDEX: Optional[str] = Field(default=None)

    # ── Knowledge Graph ───────────────────────────────────────────────────────
    NEO4J_URI: str = Field(default="bolt://localhost:7687")
    NEO4J_USER: str = Field(default="neo4j")
    NEO4J_PASSWORD: str = Field(default="password")

    # ── MCP ───────────────────────────────────────────────────────────────────
    MCP_SERVER_URL: str = Field(default="http://localhost:8001")
    MCP_ENABLED: bool = Field(default=True)

    # ── Storage ───────────────────────────────────────────────────────────────
    STORAGE_BACKEND: str = Field(default="local")   # local | s3 | gcs
    UPLOAD_DIR: str = "./uploads"
    MAX_UPLOAD_SIZE_MB: int = 50

    # ── AWS S3 ────────────────────────────────────────────────────────────────
    AWS_ACCESS_KEY_ID: Optional[str] = Field(default=None)
    AWS_SECRET_ACCESS_KEY: Optional[str] = Field(default=None)
    AWS_REGION: str = Field(default="us-east-1")
    S3_BUCKET: Optional[str] = Field(default=None)

    # ── Rate Limiting ─────────────────────────────────────────────────────────
    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_WINDOW_SECONDS: int = 60

    # ── Subscription Tiers ────────────────────────────────────────────────────
    TIER_STARTER_MONTHLY_BLUEPRINTS: int = 5
    TIER_GROWTH_MONTHLY_BLUEPRINTS: int = 50
    TIER_ENTERPRISE_MONTHLY_BLUEPRINTS: int = -1   # unlimited

    # ── Telemetry ─────────────────────────────────────────────────────────────
    SENTRY_DSN: Optional[str] = Field(default=None)
    ENABLE_TELEMETRY: bool = True

    @field_validator("SECRET_KEY", mode="after")
    @classmethod
    def _validate_secret_key(cls, v: str) -> str:
        if v == _INSECURE_DEFAULT_KEY:
            if os.getenv("ENVIRONMENT", "development") == "production":
                # Hard-fail in production — the app should not start.
                raise ValueError(
                    "SECRET_KEY must be set to a strong random value in production. "
                    "Generate one with: python -c \"import secrets; print(secrets.token_hex(32))\""
                )
            warnings.warn(
                "⚠️  SECRET_KEY is the public insecure default. "
                "Anyone can forge JWTs! Set a strong SECRET_KEY in .env.",
                UserWarning,
                stacklevel=2,
            )
        return v

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
        "extra": "ignore",
    }


settings = Settings()
