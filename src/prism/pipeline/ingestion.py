"""Ingestion : sélection des lignes à enrichir + pré-filtrage cache (MGET).

Responsabilités strictes (aucun appel LLM, aucune écriture) :
  1. fetch_pending()       -> produits à traiter (repository).
  2. build items           -> (product, input_payload, cache_key) pré-calculés.
  3. partition_by_cache    -> 1 seul MGET Redis sépare hits / misses.

Le pré-filtrage cache est LE levier coût du batch : une entrée déjà enrichie
(pour ce prompt_version + model) ne consomme aucun token.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from prism.cache.redis_cache import EnrichmentCache
from prism.config import get_settings
from prism.db.repository import fetch_pending
from prism.llm.prompts import PROMPT_VERSION
from prism.logging import get_logger
from prism.models.orm import Product

log = get_logger(__name__)


@dataclass(slots=True)
class IngestionItem:
    """Unité de travail prête pour l'étape d'enrichissement.

    `cache_key` est pré-calculée à l'ingestion pour permettre un MGET groupé
    et réutilisée telle quelle par enrichment.py (pas de re-hash).
    """

    product: Product
    input_payload: dict[str, Any]
    cache_key: str


async def fetch_ingestion_items(
    session: AsyncSession,
    *,
    batch_size: int | None = None,
    re_enrich_stale_hours: int | None = None,
    cache: EnrichmentCache,
) -> list[IngestionItem]:
    """Sélectionne les produits pending et prépare leurs work items.

    La clé de cache encode (input, PROMPT_VERSION, model) : identique à celle
    utilisée par enrichment.py -> cohérence pré-filtrage / lecture.
    """
    settings = get_settings()
    size = batch_size or settings.batch_size
    model = settings.active_model

    products = await fetch_pending(
        session, size, re_enrich_stale_hours=re_enrich_stale_hours
    )

    items: list[IngestionItem] = []
    for product in products:
        payload = product.input_payload()
        key = cache.make_key(payload, PROMPT_VERSION, model)
        items.append(
            IngestionItem(product=product, input_payload=payload, cache_key=key)
        )

    log.info(
        "ingestion_prepared",
        requested=size,
        fetched=len(items),
        stale_hours=re_enrich_stale_hours,
    )
    return items


async def partition_by_cache(
    items: list[IngestionItem],
    cache: EnrichmentCache,
) -> tuple[list[tuple[IngestionItem, dict[str, Any]]], list[IngestionItem]]:
    """Sépare les items via UN seul MGET Redis (optimisation aller-retours).

    Retourne (cached, to_enrich) :
      - cached    : [(item, résultat_validé_en_cache)] -> écrits sans LLM.
      - to_enrich : items à envoyer au LLM (cache miss).

    Fail-open : si Redis est indisponible, tout part en to_enrich (le cache
    n'est qu'une optimisation, jamais un bloqueur).
    """
    if not items:
        return [], []

    keys = [item.cache_key for item in items]
    cached_values = await cache.mget(keys)  # liste alignée, None = miss

    cached: list[tuple[IngestionItem, dict[str, Any]]] = []
    to_enrich: list[IngestionItem] = []
    for item, value in zip(items, cached_values, strict=True):
        if value is not None:
            cached.append((item, value))
        else:
            to_enrich.append(item)

    log.info(
        "cache_partition",
        total=len(items),
        hits=len(cached),
        misses=len(to_enrich),
        hit_rate=round(len(cached) / len(items), 3) if items else 0.0,
    )
    return cached, to_enrich