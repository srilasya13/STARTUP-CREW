"""
StartupOS — Async Database Session (SQLAlchemy + asyncpg)
==========================================================
This module wires up SQLAlchemy's async engine so that
`postgresql+asyncpg://` DATABASE_URLs work correctly.

docker-compose.yml declares:
    DATABASE_URL=postgresql+asyncpg://postgres:postgres@db:5432/startup_os

Without this module, connecting to Postgres with asyncpg will crash because
there are no async sessions and no Base metadata defined.

Usage in a route:
    from database import get_db
    from sqlalchemy.ext.asyncio import AsyncSession

    @router.get("/items")
    async def list_items(db: AsyncSession = Depends(get_db)):
        result = await db.execute(select(Item))
        return result.scalars().all()
"""

from __future__ import annotations

from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
# SQLite doesn't support asyncpg — use aiosqlite driver for local dev.
_db_url = settings.DATABASE_URL
if _db_url.startswith("sqlite:///"):
    # Swap to the aiosqlite async driver transparently.
    _db_url = _db_url.replace("sqlite:///", "sqlite+aiosqlite:///", 1)
    logger.debug(f"SQLite async driver: {_db_url}")

engine = create_async_engine(
    _db_url,
    echo=settings.DEBUG,
    pool_pre_ping=True,
    # asyncpg-specific: only relevant for Postgres
    **({} if "sqlite" in _db_url else {"pool_size": 5, "max_overflow": 10}),
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


# ---------------------------------------------------------------------------
# Base — all ORM models inherit from this
# ---------------------------------------------------------------------------
class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# FastAPI dependency
# ---------------------------------------------------------------------------
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async DB session; roll back and close on error."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# ---------------------------------------------------------------------------
# Schema bootstrap (call at startup if not using Alembic)
# ---------------------------------------------------------------------------
async def create_all_tables() -> None:
    """Create all tables defined via Base metadata (dev convenience)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("✅ Database tables created / verified.")
