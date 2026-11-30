"""Chargement : écriture en base des enrichissements (LLM + cache) + versioning.

Reçoit deux flux :
  - outcomes   : succès LLM frais (EnrichmentOutcome.ok).
  - cached     : hits cache (dict déjà validés) -> re-coercés puis écrits.

Garde-fous :
  - Revalidation des hits cache par ProductEnrichment (durcissement PROMPT_VERSION).
  - Idempotence d'écriture : skip si les valeurs courantes sont inchangées
    -> un re-run du même batch ne duplique jamais l'historique.
  - Atomicité : ne commite jamais (le session_scope du batch décide).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from prism.config import Settings, get_settings
from prism.db.repository import EnrichmentMeta, write_enrichment
from prism.logging import get_logger
from prism.models.orm import Product
from prism.models.schemas import ProductEnrichment
from prism.pipeline.enrichment import EnrichmentOutcome
from prism.pipeline.ingestion import IngestionItem

log = get_logger(__name__)


@dataclass(slots=True)
class LoadSummary:
    """Bilan d'un chargement de batch (observabilité + tests)."""

    written: int = 0
    skipped_unchanged: int = 0
    cache_hits: int = 0
    failed: int = 0
    invalid_cache: int = 0

    @property
    def total_processed(self) -> int:
        return self.written + self.skipped_unchanged + self.failed + self.invalid_cache


def _values_unchanged(product: Product, enrichment: ProductEnrichment) -> bool:
    """Vrai si les valeurs courantes du produit égalent déjà la nouvelle sortie.

    Base de l'idempotence d'écriture : on n'ajoute un log d'historique que si
    le contenu change réellement. Un re-run sur données stables = 0 écriture.
    """
    return (
        product.current_description == enrichment.description
        and product.current_category == enrichment.category
        and (product.current_keywords or []) == enrichment.keywords
        and product.current_summary == enrichment.summary
        and product.current_confidence == enrichment.confidence
        and product.current_status == enrichment.status.value
    )


def _meta_for_cache_hit(
    settings: Settings,
    item: IngestionItem,
) -> EnrichmentMeta:
    """Meta d'un hit cache : provider/model connus, latence/tokens non mesurés."""
    return EnrichmentMeta(
        provider=settings.llm_provider,
        model=settings.active_model,
        prompt_version=_prompt_version(),
        cache_hit=True,
        latency_ms=None,
        input_tokens=None,
        output_tokens=None,
    )


def _prompt_version() -> str:
    # Import local pour éviter tout cycle d'import module-level.
    from prism.llm.prompts import PROMPT_VERSION

    return PROMPT_VERSION


async def load_batch(
    session: AsyncSession,
    *,
    outcomes: list[EnrichmentOutcome],
    cached: list[tuple[IngestionItem, dict[str, Any]]],
    settings: Settings | None = None,
) -> LoadSummary:
    """Écrit en base tous les enrichissements valides d'un batch.

    Les outcomes en échec (error != None) sont loggés puis ignorés : ils ne
    bloquent jamais l'écriture des lignes saines (pas de fail-fast).
    """
    settings = settings or get_settings()
    summary = LoadSummary()

    # ── 1. Succès LLM frais ──
    for outcome in outcomes:
        if not outcome.ok or outcome.enrichment is None or outcome.meta is None:
            summary.failed += 1
            log.warning(
                "load_skip_failed_outcome",
                external_id=outcome.item.product.external_id,
                error=outcome.error,
            )
            continue

        product = outcome.item.product
        enrichment = outcome.enrichment

        if _values_unchanged(product, enrichment):
            summary.skipped_unchanged += 1
            log.debug("load_skip_unchanged", external_id=product.external_id)
            continue

        await write_enrichment(session, product, enrichment, outcome.meta)
        summary.written += 1

    # ── 2. Hits cache (dict déjà validés -> re-coercés) ──
    for item, cached_data in cached:
        try:
            enrichment = ProductEnrichment.model_validate(cached_data)
        except ValidationError as exc:
            summary.invalid_cache += 1
            log.warning(
                "load_invalid_cache_rejected",
                external_id=item.product.external_id,
                error=str(exc)[:200],
            )
            continue

        product = item.product
        if _values_unchanged(product, enrichment):
            summary.skipped_unchanged += 1
            summary.cache_hits += 1
            continue

        meta = _meta_for_cache_hit(settings, item)
        await write_enrichment(session, product, enrichment, meta)
        summary.written += 1
        summary.cache_hits += 1

    log.info(
        "load_batch_done",
        written=summary.written,
        skipped_unchanged=summary.skipped_unchanged,
        cache_hits=summary.cache_hits,
        failed=summary.failed,
        invalid_cache=summary.invalid_cache,
    )
    return summary