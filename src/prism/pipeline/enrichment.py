"""Enrichissement : orchestration LLM -> parse -> validation -> correction.

Deux mécanismes de résilience distincts :
  - RETRY (tenacity) : erreurs transitoires (rate limit, timeout, 5xx).
    On retente la MEME requête avec backoff exponentiel.
  - CORRECTION : réponse invalide (JSON/Pydantic/sémantique). On re-ask
    UNE fois en injectant le feedback d'erreur dans le prompt user.

Ne commite jamais, n'écrit jamais en cache si invalide. L'idempotence vient
de temperature=0.0 + cache : même entrée -> même sortie.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_fixed,
)

from prism.cache.redis_cache import EnrichmentCache
from prism.config import Settings, get_settings
from prism.db.repository import EnrichmentMeta
from prism.llm.base import (
    LLMClient,
    LLMError,
    LLMRateLimitError,
    LLMResponseInvalidError,
    LLMResult,
    LLMTransientError,
)
from prism.llm.prompts import PROMPT_VERSION, build_prompts
from prism.llm.prompts.few_shot_examples import render_few_shot_block  # noqa: F401
from prism.llm.response_parser import parse_into_model
from prism.logging import get_logger
from prism.models.schemas import ProductEnrichment, to_llm_json_schema
from prism.pipeline.ingestion import IngestionItem
from prism.pipeline.validation import validate_enrichment

log = get_logger(__name__)

# Schéma calculé UNE fois (immuable) : réutilisé par tous les appels.
_ENRICHMENT_SCHEMA: dict[str, Any] = to_llm_json_schema(ProductEnrichment)


@dataclass(slots=True)
class EnrichmentOutcome:
    """Résultat d'un enrichissement (succès ou échec terminal).

    `enrichment`/`result`/`meta` renseignés si succès (cache_hit=False).
    `cache_hit=True` : succès issu du cache (dict déjà validé).
    `error` : raison d'échec terminal (retry + correction épuisés).
    """

    item: IngestionItem
    enrichment: ProductEnrichment | None = None
    result: LLMResult | None = None
    meta: EnrichmentMeta | None = None
    cache_hit: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.enrichment is not None


def _retrying(settings: Settings):
    """Politique de retry tenacity : transitoires uniquement, backoff informé."""
    return AsyncRetrying(
        retry=retry_if_exception_type(LLMTransientError),
        stop=stop_after_attempt(settings.max_retries + 1),
        wait=_adaptive_wait,
        reraise=True,
    )


async def _adaptive_wait(retry_state) -> float:
    """Backoff exponentiel, mais respecte Retry-After si rate-limit.

    tenacity passe l'exception via retry_state.outcome ; on la lit pour
    honorer un Retry-After serveur plus long que notre backoff calculé.
    """
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(exc, LLMRateLimitError) and exc.retry_after:
        return max(1.0, float(exc.retry_after))
    base = get_settings().retry_backoff_base
    return wait_exponential(multiplier=base, min=1, max=60)(retry_state)


async def _call_llm(
    client: LLMClient,
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> LLMResult:
    """Appel LLM unique avec retry transitoire (tenacity)."""
    async for attempt in _retrying(settings):
        with attempt:
            return await client.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                json_schema=_ENRICHMENT_SCHEMA,
                temperature=0.0,
            )
    # Inatteint : reraise=True lève la dernière exception.
    raise LLMTransientError("retry épuisé")  # pragma: no cover


async def _attempt_enrichment(
    client: LLMClient,
    item: IngestionItem,
    settings: Settings,
    *,
    feedback: str | None = None,
) -> tuple[ProductEnrichment, LLMResult]:
    """Un cycle : prompt -> LLM -> parse -> validation Pydantic + sémantique.

    Lève LLMResponseInvalidError si la sortie est structurellement ou
    sémantiquement invalide (route vers la correction, pas le retry).
    """
    system_prompt, user_prompt = build_prompts(item.input_payload)
    if feedback:
        user_prompt += f"\n\nATTENTION — ta réponse précédente était invalide :\n{feedback}\nCorrige et renvoie un JSON strictement conforme."

    result = await _call_llm(client, system_prompt, user_prompt, settings)
    enrichment = parse_into_model(result.content, ProductEnrichment)

    validation = validate_enrichment(item.input_payload, enrichment)
    if not validation.ok:
        reasons = "; ".join(i.message for i in validation.issues if i.severity.value == "error")
        raise LLMResponseInvalidError(f"Validation sémantique : {reasons}")

    return enrichment, result


async def enrich_item(
    client: LLMClient,
    item: IngestionItem,
    cache: EnrichmentCache,
    *,
    settings: Settings | None = None,
    max_corrections: int = 1,
) -> EnrichmentOutcome:
    """Enrichit UN item avec retry (transitoire) + correction (invalide).

    Séquence :
      1. Tentative initiale (retry interne sur transitoires).
      2. Si invalide -> re-ask avec feedback, jusqu'à max_corrections.
      3. Succès -> écrit en cache. Échec -> EnrichmentOutcome(error=...).
    """
    settings = settings or get_settings()
    feedback: str | None = None
    last_error = "inconnu"

    for correction_round in range(max_corrections + 1):
        try:
            enrichment, result = await _attempt_enrichment(
                client, item, settings, feedback=feedback
            )
        except LLMResponseInvalidError as exc:
            last_error = str(exc)
            feedback = last_error  # injectée au prochain round
            log.warning(
                "enrichment_invalid_retry_correction",
                external_id=item.product.external_id,
                round=correction_round,
                error=last_error,
            )
            continue
        except LLMError as exc:
            # Transitoire épuisé (reraise de tenacity) ou erreur non classée.
            last_error = str(exc)
            log.error(
                "enrichment_transient_exhausted",
                external_id=item.product.external_id,
                error=last_error,
            )
            return EnrichmentOutcome(item=item, error=last_error)

        meta = EnrichmentMeta(
            provider=result.provider,
            model=result.model,
            prompt_version=PROMPT_VERSION,
            cache_hit=False,
            latency_ms=result.latency_ms,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
        )
        # Écriture cache : uniquement les succès validés.
        await cache.set(item.cache_key, enrichment.model_dump(mode="json"))
        log.info(
            "enrichment_success",
            external_id=item.product.external_id,
            status=enrichment.status.value,
            confidence=enrichment.confidence,
            corrections=correction_round,
            latency_ms=result.latency_ms,
        )
        return EnrichmentOutcome(
            item=item, enrichment=enrichment, result=result, meta=meta
        )

    log.error(
        "enrichment_failed_terminal",
        external_id=item.product.external_id,
        error=last_error,
        corrections=max_corrections,
    )
    return EnrichmentOutcome(item=item, error=last_error)


async def enrich_batch(
    client: LLMClient,
    items: list[IngestionItem],
    cache: EnrichmentCache,
    *,
    settings: Settings | None = None,
    concurrency: int = 4,
) -> list[EnrichmentOutcome]:
    """Enrichit une liste d'items avec concurrence bornée (sémaphore).

    La concurrence masque la latence LLM sans saturer le quota (rate limit) :
    sémaphore = N appels simultanés max. Chaque item est indépendant
    (idempotence + cache par item).
    """
    settings = settings or get_settings()
    if not items:
        return []

    semaphore = asyncio.Semaphore(concurrency)

    async def _guarded(item: IngestionItem) -> EnrichmentOutcome:
        async with semaphore:
            return await enrich_item(client, item, cache, settings=settings)

    outcomes = await asyncio.gather(*(_guarded(i) for i in items))
    ok = sum(1 for o in outcomes if o.ok)
    log.info(
        "enrich_batch_done",
        total=len(items),
        success=ok,
        failed=len(items) - ok,
        concurrency=concurrency,
    )
    return list(outcomes)