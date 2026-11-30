"""CLI Prism — orchestration des cycles d'enrichissement (Typer).

Responsabilités : configurer le logging, gérer le cycle de vie des ressources
partagées (client LLM + cache Redis), et appeler run_enrichment_cycle().
Aucune logique métier ici (elle vit dans pipeline/).
"""

from __future__ import annotations

import asyncio
from typing import Annotated

import typer

from prism.config import get_settings
from prism.logging import configure_logging, get_logger

app = typer.Typer(
    name="prism",
    help="Pipeline d'enrichissement de données structurées via LLM.",
    no_args_is_help=True,
)
log = get_logger(__name__)


def _run_async(coro) -> None:
    """Bridge sync->async (Typer appelle des fonctions sync)."""
    asyncio.run(coro)


@app.callback()
def _main_callback(
    log_level: Annotated[
        str | None,
        typer.Option("--log-level", help="DEBUG, INFO, WARNING, ERROR."),
    ] = None,
) -> None:
    """Initialise le logging structuré pour toute la session CLI."""
    if log_level:
        # Override env avant construction des Settings.
        import os

        os.environ["LOG_LEVEL"] = log_level
    configure_logging()


@app.command()
def run(
    batch_size: Annotated[
        int | None, typer.Option("--batch-size", help="Nb de lignes par cycle.")
    ] = None,
    concurrency: Annotated[
        int, typer.Option("--concurrency", help="Appels LLM simultanés.")
    ] = 4,
    stale_hours: Annotated[
        int | None,
        typer.Option(
            "--re-enrich-stale-hours",
            help="Ré-enrichir aussi les lignes plus vieilles que N heures.",
        ),
    ] = None,
    loops: Annotated[
        int, typer.Option("--loops", help="Nb de cycles consécutifs (0 = infini).")
    ] = 1,
) -> None:
    """Exécute un (ou plusieurs) cycle(s) d'enrichissement."""
    _run_async(_run_cycle(batch_size, concurrency, stale_hours, loops))


async def _run_cycle(
    batch_size: int | None,
    concurrency: int,
    stale_hours: int | None,
    loops: int,
) -> None:
    """Boucle de cycles avec ressources partagées (client + cache réutilisés)."""
    # Imports différés : évitent d'importer DB/LLM pour `prism --help`.
    from prism.cache.redis_cache import close_cache, get_cache
    from prism.db.engine import dispose_engine
    from prism.llm.base import LLMClient
    from prism.pipeline import build_client, run_enrichment_cycle

    settings = get_settings()
    client: LLMClient = build_client(settings)
    cache = get_cache()

    total_written = 0
    total_cost = 0.0
    cycle_no = 0
    try:
        while True:
            cycle_no += 1
            report = await run_enrichment_cycle(
                batch_size=batch_size,
                re_enrich_stale_hours=stale_hours,
                concurrency=concurrency,
                client=client,
                cache=cache,
                settings=settings,
            )
            if report.load:
                total_written += report.load.written
            total_cost += report.estimated_cost_usd

            if report.fetched == 0:
                typer.echo("Aucune ligne pending — terminaison anticipée.")
                break
            if loops and cycle_no >= loops:
                break
    finally:
        # Shutdown propre des ressources partagées (ordre inverse).
        await client.aclose()
        await close_cache()
        await dispose_engine()

    typer.echo(
        f"\n✅ Terminé — {cycle_no} cycle(s), {total_written} enrichissement(s) "
        f"écrit(s), coût estimé ≈ ${total_cost:.4f}."
    )


@app.command()
def status() -> None:
    """Affiche l'état de la base (pending / enrichis) et la config active."""
    _run_async(_status())


async def _status() -> None:
    from sqlalchemy import func, select

    from prism.db.engine import dispose_engine, session_scope
    from prism.models.orm import Product, EnrichmentLog

    settings = get_settings()
    typer.echo(f"Provider : {settings.llm_provider} ({settings.active_model})")
    typer.echo(f"Batch    : {settings.batch_size} | Cache TTL : {settings.cache_ttl_seconds}s\n")

    try:
        async with session_scope() as session:
            pending = (
                await session.execute(
                    select(func.count()).select_from(Product).where(
                        Product.enriched_at.is_(None)
                    )
                )
            ).scalar_one()
            enriched = (
                await session.execute(
                    select(func.count()).select_from(Product).where(
                        Product.enriched_at.isnot(None)
                    )
                )
            ).scalar_one()
            logs = (
                await session.execute(select(func.count()).select_from(EnrichmentLog))
            ).scalar_one()
        typer.echo(f"Produits pending   : {pending}")
        typer.echo(f"Produits enrichis  : {enriched}")
        typer.echo(f"Versions (logs)    : {logs}")
    except Exception as exc:  # noqa: BLE001 — diagnostic CLI
        typer.secho(f"⚠️  Base inaccessible : {exc}", fg=typer.colors.RED)
    finally:
        await dispose_engine()


@app.command("clear-cache")
def clear_cache_cmd(
    confirm: Annotated[
        bool, typer.Option("--yes", help="Confirmer sans demande interactive.")
    ] = False,
) -> None:
    """Vide le cache Redis Prism (namespace `prism:enrich:*`)."""
    _run_async(_clear_cache(confirm))


async def _clear_cache(confirm: bool) -> None:
    import redis.asyncio as aioredis

    from prism.cache.redis_cache import _KEY_PREFIX, close_cache, get_cache
    from prism.config import get_settings

    settings = get_settings()
    if not confirm:
        typer.confirm(
            f"Vider tout le cache Redis ({_KEY_PREFIX}:*) ?", abort=True
        )
    try:
        # get_cache() ouvre un client ; on l'utilise pour scanner le namespace.
        cache = get_cache()
        client = aioredis.from_url(settings.redis_url, decode_responses=True)
        deleted = 0
        async for key in client.scan_iter(match=f"{_KEY_PREFIX}:*", count=500):
            await client.delete(key)
            deleted += 1
        await client.aclose()
        await close_cache()
        typer.secho(f"🗑️  {deleted} clé(s) de cache supprimée(s).", fg=typer.colors.GREEN)
    except Exception as exc:  # noqa: BLE001
        typer.secho(f"⚠️  Redis inaccessible : {exc}", fg=typer.colors.RED)


@app.command()
def seed(
    rows: Annotated[
        int, typer.Option("--rows", help="Nb de fiches produits à insérer.")
    ] = 100,
) -> None:
    """Insère des fiches produits incomplètes de démonstration."""
    _run_async(_seed(rows))


async def _seed(rows: int) -> None:
    from prism.seed import seed_products  # noqa: PLC0415

    from prism.db.engine import dispose_engine, init_models, session_scope

    try:
        await init_models()  # crée les tables si absentes (démo)
        async with session_scope() as session:
            inserted = await seed_products(session, count=rows)
        typer.secho(f"🌱 {inserted} fiche(s) insérée(s).", fg=typer.colors.GREEN)
    except Exception as exc:  # noqa: BLE001
        typer.secho(f"⚠️  Seed impossible : {exc}", fg=typer.colors.RED)
    finally:
        await dispose_engine()


if __name__ == "__main__":
    app()