"""Moteur SQLAlchemy async, factory de sessions et contexte transactionnel."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from prism.config import get_settings
from prism.logging import get_logger
from prism.models.orm import Base

log = get_logger(__name__)

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """Engine async singleton (pool de connexions partagé par le process)."""
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(
            settings.database_url,
            echo=False,
            pool_pre_ping=True,   # vérifie les connexions mortes (Postgres restart)
            pool_size=5,
            max_overflow=10,
            pool_recycle=1800,    # recycle avant les timeouts réseau intermédiaires
        )
        log.info("db_engine_created", pool_size=5, max_overflow=10)
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Factory de sessions async, liée à l'engine singleton."""
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            expire_on_commit=False,  # objets utilisables APRÈS commit (idempotence)
            autoflush=False,
        )
    return _session_factory


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Contexte transactionnel : commit au succès, rollback à l'erreur.

    Usage :
        async with session_scope() as session:
            session.add(obj)
            # commit implicite à la sortie du bloc
    """
    factory = get_session_factory()
    session = factory()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        log.exception("db_transaction_rolled_back")
        raise
    finally:
        await session.close()


async def init_models() -> None:
    """Crée les tables si absentes — réservé à la démo / tests.

    En production, le schéma est géré par Alembic (`alembic upgrade head`) ;
    cette fonction ne doit JAMAIS être appelée sur une base de prod.
    """
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    log.info("db_models_initialized")


async def dispose_engine() -> None:
    """Ferme proprement le pool de connexions (shutdown du worker/CLI)."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        log.info("db_engine_disposed")