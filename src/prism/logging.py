"""Logging structuré (structlog) partagé par tout le pipeline."""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

from prism.config import get_settings

_configured = False


def configure_logging() -> None:
    """Configure structlog + stdlib logging. Idempotent (safe à rappeler)."""
    global _configured
    if _configured:
        return

    settings = get_settings()
    level = getattr(logging, settings.log_level, logging.INFO)
    json_output = settings.log_level != "DEBUG"  # DEBUG => console lisible

    # 1. Formater les logs stdlib (sqlalchemy, httpx, ...) en JSON
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
    )

    # 2. Chaîne de processors structlog
    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True)

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        timestamper,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    renderer: Any = (
        structlog.processors.JSONRenderer()
        if json_output
        else structlog.dev.ConsoleRenderer()
    )

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # 3. Brancher le renderer sur le handler stdlib
    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
        foreign_pre_chain=shared_processors,
    )
    for handler in logging.root.handlers:
        handler.setFormatter(formatter)

    # Calmer le bruit des libs tierces
    for noisy in ("httpx", "httpcore", "asyncio", "sqlalchemy.engine"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Retourne un logger structuré nommé, lié à la config stdlib."""
    if not _configured:
        configure_logging()
    return structlog.get_logger(name)