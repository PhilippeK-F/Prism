"""Orchestration du cycle d'enrichissement : ingestion -> cache -> LLM -> load.

run_enrichment_cycle() est le point d'entrée unique, appelé par cli.py et
worker.py. Tout le cycle vit dans UN seul session_scope -> batch atomique.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from prism.cache.redis_cache import EnrichmentCache, get_cache
from prism.config import Settings, get_settings
from prism.db.engine import session_scope
from prism.llm.base import LLMClient
from prism.logging import get_logger
from prism.pipeline.enrichment import EnrichmentOutcome, enrich_batch
from prism.pipeline.ingestion import fetch_ingestion_items, partition_by_cache
from prism.pipeline.loading import LoadSummary, load_batch

log = get_logger(__name__)

# Prix indicatifs USD / 1M tokens (à MAINTENIR ; source : tarifs publics).
# Utilisé uniquement pour une ESTIMATION de coût dans le rapport.
MODEL_PRICING: dict[str, tuple[float, float]] = {
    # (input_per_1M, output_per_1M)
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    # ollama/* : coût monétaire ~0 (local) -> non listé = coût 0.
}


@dataclass(slots=True)
class CycleReport:
    """Bilan complet d'un cycle d'enrichissement (observabilité + coûts)."""

    cycle_id: str
    batch_size: int
    fetched: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    enrich_success: int = 0
    enrich_failed: int = 0
    load: LoadSummary | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0

    @property
    def hit_rate(self) -> float:
        return round(self.cache_hits / self.fetched, 3) if self.fetched else 0.0

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "batch_size": self.batch_size,
            "fetched": self.fetched,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "enrich_success": self.enrich_success,
            "enrich_failed": self.enrich_failed,
            "written": self.load.written if self.load else 0,
            "skipped_unchanged": self.load.skipped_unchanged if self.load else 0,
            "hit_rate": self.hit_rate,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
        }


def build_client(settings: Settings | None = None) -> LLMClient:
    """Fabrique le client LLM selon le provider actif (seul point de couplage).

    Le reste du pipeline ne dépend QUE de LLMClient (base.py).
    """
    settings = settings or get_settings()
    if settings.llm_provider == "openai":
        from prism.llm.openai_client import OpenAIClient

        return OpenAIClient(settings)
    from prism.llm.ollama_client import OllamaClient

    return OllamaClient(settings)


def _estimate_cost(model: str, in_tokens: int, out_tokens: int) -> float:
    """Estimation USD à partir de MODEL_PRICING (0 si modèle non listé/local)."""
    pricing = MODEL_PRICING.get(model)
    if not pricing:
        return 0.0
    in_price, out_price = pricing
    return (in_tokens / 1_000_000) * in_price + (out_tokens / 1_000_000) * out_price


async def run_enrichment_cycle(
    *,
    batch_size: int | None = None,
    re_enrich_stale_hours: int | None = None,
    concurrency: int = 4,
    client: LLMClient | None = None,
    cache: EnrichmentCache | None = None,
    settings: Settings | None = None,
) -> CycleReport:
    """Exécute UN cycle complet d'enrichissement (batch atomique).

    Séquence dans un unique session_scope :
      1. ingestion  -> items pending + clés de cache.
      2. cache      -> partition MGET (hits / misses).
      3. enrichment -> LLM sur les misses (retry + correction).
      4. loading    -> écriture versionnée (LLM + cache), idempotente.

    Le client LLM est créé et fermé ici si non fourni (cycle autonome).
    """
    settings = settings or get_settings()
    size = batch_size or settings.batch_size
    cache = cache or get_cache()

    report = CycleReport(cycle_id="", batch_size=size)
    owns_client = client is None
    if owns_client:
        client = build_client(settings)

    async with session_scope() as session:
        # 1. Ingestion
        items = await fetch_ingestion_items(
            session,
            batch_size=size,
            re_enrich_stale_hours=re_enrich_stale_hours,
            cache=cache,
        )
        report.fetched = len(items)
        report.cycle_id = f"c{items[0].product.id if items else 0}-{len(items)}"

        if not items:
            log.info("cycle_nothing_to_enrich", batch_size=size)
            if owns_client:
                await client.aclose()
            return report

        # 2. Partition cache (MGET groupé)
        cached, to_enrich = await partition_by_cache(items, cache)
        report.cache_hits = len(cached)
        report.cache_misses = len(to_enrich)

        # 3. Enrichissement LLM (misses uniquement)
        outcomes: list[EnrichmentOutcome] = []
        if to_enrich:
            outcomes = await enrich_batch(
                client, to_enrich, cache, settings=settings, concurrency=concurrency
            )
            report.enrich_success = sum(1 for o in outcomes if o.ok)
            report.enrich_failed = sum(1 for o in outcomes if not o.ok)
            # Agrégat de coût (tokens mesurés sur les appels LLM réels).
            for o in outcomes:
                if o.ok and o.result:
                    report.input_tokens += o.result.input_tokens or 0
                    report.output_tokens += o.result.output_tokens or 0
            report.estimated_cost_usd = _estimate_cost(
                settings.active_model, report.input_tokens, report.output_tokens
            )

        # 4. Chargement (LLM + cache), idempotent, versionné
        report.load = await load_batch(
            session, outcomes=outcomes, cached=cached, settings=settings
        )

    # Commit effectué à la sortie du session_scope (batch atomique).
    if owns_client:
        await client.aclose()

    log.info("cycle_done", **report.to_log_dict())
    return report