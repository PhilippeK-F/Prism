"""Worker Redis — traitement continu des jobs d'enrichissement (file d'attente).

Pattern producteur/consommateur sur Redis (list + BLPOP), sans Celery/RQ :
  - enqueue_batch()  -> producteur : empile des jobs (CLI, cron, API).
  - run_worker()     -> consommateur : dépile et exécute un cycle par job.

Robustesse :
  - Une erreur de cycle est loggée et isolée -> le worker SURVIT.
  - Shutdown propre (SIGINT/SIGTERM) : finit le cycle courant puis libère.
  - BLPOP avec timeout -> permet de poller l'event de shutdown sans bloquer.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import signal
from dataclasses import asdict, dataclass, field
from typing import Any

import redis.asyncio as aioredis

from prism.cache.redis_cache import close_cache, get_cache
from prism.config import Settings, get_settings
from prism.db.engine import dispose_engine
from prism.llm.base import LLMClient
from prism.logging import configure_logging, get_logger
from prism.pipeline import build_client, run_enrichment_cycle

log = get_logger(__name__)

# Nom de la file Redis (namespace Prism).
QUEUE_NAME = "prism:queue:enrich"


@dataclass(slots=True)
class EnrichJob:
    """Job d'enrichissement empilé dans la file Redis."""

    batch_size: int | None = None
    re_enrich_stale_hours: int | None = None
    concurrency: int = 4

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> "EnrichJob":
        data: dict[str, Any] = json.loads(raw)
        return cls(**data)


# ────────────────────────────────────────────────────────────────
# Producteur
# ────────────────────────────────────────────────────────────────
async def enqueue_batch(
    job: EnrichJob,
    *,
    redis_url: str | None = None,
) -> int:
    """Empile un job dans la file Redis. Retourne la taille de la file."""
    settings = get_settings()
    client = aioredis.from_url(
        redis_url or settings.redis_url, decode_responses=True
    )
    try:
        length = await client.rpush(QUEUE_NAME, job.to_json())
        log.info("job_enqueued", queue=QUEUE_NAME, queue_length=length)
        return int(length)
    finally:
        await client.aclose()


# ────────────────────────────────────────────────────────────────
# Consommateur
# ────────────────────────────────────────────────────────────────
class EnrichmentWorker:
    """Worker consommant la file et exécutant un cycle par job."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._stop = asyncio.Event()
        self._client: LLMClient | None = None
        self._redis: aioredis.Redis | None = None
        self._processed = 0
        self._failed = 0

    def request_stop(self) -> None:
        """Signal de shutdown (appelé par les handlers de signaux)."""
        log.info("worker_stop_requested")
        self._stop.set()

    async def _setup(self) -> None:
        self._client = build_client(self._settings)
        get_cache()  # ouvre le singleton de cache
        self._redis = aioredis.from_url(
            self._settings.redis_url, decode_responses=True
        )

    async def _teardown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
        if self._redis is not None:
            await self._redis.aclose()
        await close_cache()
        await dispose_engine()

    def _install_signal_handlers(self, loop: asyncio.AbstractEventLoop) -> None:
        """Branche SIGINT/SIGTERM sur request_stop (portable POSIX)."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, self.request_stop)

    async def _run_one_cycle(self, job: EnrichJob) -> None:
        """Exécute UN cycle ; toute exception est isolée (le worker survit)."""
        try:
            assert self._client is not None
            await run_enrichment_cycle(
                batch_size=job.batch_size,
                re_enrich_stale_hours=job.re_enrich_stale_hours,
                concurrency=job.concurrency,
                client=self._client,
                cache=get_cache(),
                settings=self._settings,
            )
            self._processed += 1
        except Exception as exc:  # noqa: BLE001 — le worker ne doit jamais mourir
            self._failed += 1
            log.exception("worker_cycle_failed", error=str(exc))

    async def run(self) -> None:
        """Boucle principale : BLPOP -> cycle -> repeat, jusqu'au stop."""
        configure_logging()
        loop = asyncio.get_running_loop()
        self._install_signal_handlers(loop)
        await self._setup()
        log.info("worker_started", queue=QUEUE_NAME)

        try:
            while not self._stop.is_set():
                # BLPOP avec timeout court -> peut vérifier le stop régulièrement.
                popped = await self._redis.blpop(QUEUE_NAME, timeout=2)
                if popped is None:
                    continue  # timeout, rien dans la file
                _queue, raw = popped
                try:
                    job = EnrichJob.from_json(raw)
                except (json.JSONDecodeError, TypeError) as exc:
                    log.warning("worker_bad_job_discarded", error=str(exc), raw=raw[:120])
                    continue
                await self._run_one_cycle(job)
        finally:
            log.info(
                "worker_stopping",
                processed=self._processed,
                failed=self._failed,
            )
            await self._teardown()


async def run_worker() -> None:
    """Point d'entrée async du worker (appelé par la CLI `prism worker`)."""
    await EnrichmentWorker().run()


def main() -> None:
    """Point d'entrée sync (`prism worker`)."""
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()