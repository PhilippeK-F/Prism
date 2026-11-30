"""Couche d'accès aux données : ingestion, idempotence d'import, versioning."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from prism.logging import get_logger
from prism.models.orm import EnrichmentLog, Product
from prism.models.schemas import ProductEnrichment

log = get_logger(__name__)


@dataclass(slots=True)
class EnrichmentMeta:
    """Métadonnées techniques d'un appel LLM (traçabilité + coût)."""

    provider: str
    model: str
    prompt_version: str
    cache_hit: bool = False
    latency_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


async def fetch_pending(
    session: AsyncSession,
    batch_size: int,
    *,
    re_enrich_stale_hours: int | None = None,
) -> list[Product]:
    """Sélectionne les produits à enrichir (ingestion).

    Par défaut : uniquement les jamais-enrichis (`enriched_at IS NULL`).
    Si `re_enrich_stale_hours` fourni : inclut aussi les enrichissements
    plus vieux que ce seuil (stratégie de rafraîchissement périodique).
    """
    stmt = select(Product).where(Product.enriched_at.is_(None))

    if re_enrich_stale_hours is not None:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=re_enrich_stale_hours)
        stmt = select(Product).where(
            (Product.enriched_at.is_(None)) | (Product.enriched_at < cutoff)
        )

    stmt = stmt.order_by(Product.id).limit(batch_size)
    result = await session.execute(stmt)
    rows = list(result.scalars().all())
    log.debug("fetch_pending", count=len(rows), stale_hours=re_enrich_stale_hours)
    return rows


async def upsert_product(
    session: AsyncSession,
    *,
    external_id: str,
    name: str,
    brand: str | None = None,
    raw_description: str | None = None,
    price: float | None = None,
    attributes: dict[str, Any] | None = None,
) -> int:
    """Insère ou met à jour une fiche par `external_id` — import idempotent.

    Utilise ON CONFLICT (Postgres) : un même import rejoué ne crée jamais
    de doublon. Retourne l'id de la ligne (nouvelle ou existante).
    """
    stmt = pg_insert(Product).values(
        external_id=external_id,
        name=name,
        brand=brand,
        raw_description=raw_description,
        price=price,
        attributes=attributes or {},
    )
    # En cas de doublon : on rafraîchit les champs d'entrée, PAS les enrichis.
    stmt = stmt.on_conflict_do_update(
        index_elements=["external_id"],
        set_={
            "name": stmt.excluded.name,
            "brand": stmt.excluded.brand,
            "raw_description": stmt.excluded.raw_description,
            "price": stmt.excluded.price,
            "attributes": stmt.excluded.attributes,
        },
    )
    await session.execute(stmt)

    # Relire l'id (Postgres ne retourne pas la clé via ON CONFLICT simple).
    res = await session.execute(
        select(Product.id).where(Product.external_id == external_id)
    )
    product_id = res.scalar_one()
    log.debug("upsert_product", external_id=external_id, product_id=product_id)
    return product_id


async def write_enrichment(
    session: AsyncSession,
    product: Product,
    enrichment: ProductEnrichment,
    meta: EnrichmentMeta,
) -> EnrichmentLog:
    """Écrit un enrichissement avec versioning append-only.

    Séquence (dans la transaction du batch appelant) :
      1. Fige le snapshot courant du produit -> `previous_*` du nouveau log.
      2. Bascule tout ancien log `is_current=True` en `False`.
      3. Insère le nouveau log `is_current=True`.
      4. Projette les nouvelles valeurs sur `Product.current_*` + `enriched_at`.
    Ne commite PAS : laisse le `session_scope()` du batch décider.
    """
    # 1. Snapshot des valeurs courantes AVANT mutation.
    previous = product.current_snapshot()

    # 2. Déclasser l'ancienne version courante.
    await session.execute(
        update(EnrichmentLog)
        .where(EnrichmentLog.product_id == product.id)
        .where(EnrichmentLog.is_current.is_(True))
        .values(is_current=False)
    )

    # 3. Insérer la nouvelle version.
    payload = enrichment.model_dump(mode="json")
    new_log = EnrichmentLog(
        product_id=product.id,
        description=payload["description"],
        category=payload["category"],
        keywords=payload["keywords"],
        summary=payload["summary"],
        confidence=payload["confidence"],
        status=payload["status"],
        grounded_fields=payload["grounded_fields"],
        reasoning=payload["reasoning"],
        previous_description=previous["description"],
        previous_category=previous["category"],
        previous_keywords=previous["keywords"],
        previous_summary=previous["summary"],
        provider=meta.provider,
        model=meta.model,
        prompt_version=meta.prompt_version,
        cache_hit=meta.cache_hit,
        latency_ms=meta.latency_ms,
        input_tokens=meta.input_tokens,
        output_tokens=meta.output_tokens,
        is_current=True,
    )
    session.add(new_log)

    # 4. Projeter sur les valeurs courantes du produit.
    product.current_description = payload["description"]
    product.current_category = payload["category"]
    product.current_keywords = payload["keywords"]
    product.current_summary = payload["summary"]
    product.current_confidence = payload["confidence"]
    product.current_status = payload["status"]
    product.enriched_at = datetime.now(timezone.utc)

    await session.flush()  # assigne new_log.id sans committer
    log.info(
        "enrichment_written",
        product_id=product.id,
        external_id=product.external_id,
        status=payload["status"],
        confidence=payload["confidence"],
        cache_hit=meta.cache_hit,
    )
    return new_log


async def get_current_enrichment(
    session: AsyncSession,
    product_id: int,
) -> EnrichmentLog | None:
    """Retourne la version courante d'un produit (lecture d'audit)."""
    res = await session.execute(
        select(EnrichmentLog)
        .where(EnrichmentLog.product_id == product_id)
        .where(EnrichmentLog.is_current.is_(True))
        .limit(1)
    )
    return res.scalar_one_or_none()


async def rollback_to_previous(
    session: AsyncSession,
    product_id: int,
) -> bool:
    """Restaure la version précédente (flip `is_current` + restore `current_*`).

    Démo du bénéfice du versioning append-only : un rollback ne requiert
    aucune recréation de données, juste une bascule. Retourne False si
    aucune version antérieure n'existe.
    """
    current = await get_current_enrichment(session, product_id)
    if current is None:
        return False

    # La version précédente = le log le plus récent parmi les non-courants.
    res = await session.execute(
        select(EnrichmentLog)
        .where(EnrichmentLog.product_id == product_id)
        .where(EnrichmentLog.is_current.is_(False))
        .order_by(EnrichmentLog.created_at.desc())
        .limit(1)
    )
    previous = res.scalar_one_or_none()
    if previous is None:
        log.warning("rollback_no_previous", product_id=product_id)
        return False

    current.is_current = False
    previous.is_current = True

    product = await session.get(Product, product_id)
    if product is not None:
        product.current_description = previous.description
        product.current_category = previous.category
        product.current_keywords = previous.keywords
        product.current_summary = previous.summary
        product.current_confidence = previous.confidence
        product.current_status = previous.status
        product.enriched_at = previous.created_at

    await session.flush()
    log.info("rollback_done", product_id=product_id, restored_log_id=previous.id)
    return True