"""Cache Redis async pour dédupliquer les appels LLM (contrôle des coûts).

Garanties :
  - Clé déterministe = sha256(input_canonique + prompt_version + model).
  - Fail-open : toute erreur Redis est loggée puis traitée comme un MISS
    (le pipeline continue, juste sans cache). Jamais bloquant.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import Any

import redis.asyncio as aioredis

from prism.config import get_settings
from prism.logging import get_logger

log = get_logger(__name__)

# Préfixe d'espace de noms : évite les collisions avec d'autres apps du Redis.
_KEY_PREFIX = "prism:enrich:v1"


def _canonical_hash(payload: dict[str, Any]) -> str:
    """Hash SHA-256 déterministe d'un dict (ordre des clés normalisé).

    Sans `sort_keys`, deux dicts identiques mais d'ordre différent
    produiraient des clés différentes -> cache inefficace.
    """
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,  # tolère datetime/Decimal dans attributes
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class EnrichmentCache:
    """Cache Redis async pour les résultats d'enrichissement."""

    def __init__(self, client: aioredis.Redis | None, *, enabled: bool = True) -> None:
        self._client = client
        self._enabled = enabled and client is not None
        settings = get_settings()
        self._ttl = settings.cache_ttl_seconds

    # ── Fabrique de clé ───────────────────────────────────────
    def make_key(
        self,
        input_payload: dict[str, Any],
        prompt_version: str,
        model: str,
    ) -> str:
        """Construit la clé de cache complète et déterministe.

        La clé encode TOUT ce qui invalide un résultat :
          - l'entrée (input) -> données différentes = résultat différent
          - prompt_version   -> un prompt modifié rend le cache obsolète
          - model            -> llama3 != gpt-4o, ne jamais mélanger
        """
        material = {
            "input": input_payload,
            "prompt_version": prompt_version,
            "model": model,
        }
        digest = _canonical_hash(material)
        return f"{_KEY_PREFIX}:{digest}"

    # ── Opérations primitives (fail-open) ─────────────────────
    async def get(self, key: str) -> dict[str, Any] | None:
        """Lit une entrée. Retourne None (miss) sur erreur Redis."""
        if not self._enabled:
            return None
        try:
            raw = await self._client.get(key)
            if raw is None:
                return None
            data = json.loads(raw)
            log.debug("cache_hit", key=key[: len(_KEY_PREFIX) + 12])
            return data
        except Exception as exc:  # noqa: BLE001 — fail-open volontaire
            log.warning("cache_get_error", error=str(exc), key=key[:32])
            return None

    async def set(self, key: str, value: dict[str, Any]) -> None:
        """Écrit une entrée avec TTL. Silencieux sur erreur Redis."""
        if not self._enabled:
            return
        try:
            await self._client.set(key, json.dumps(value, default=str), ex=self._ttl)
            log.debug("cache_set", key=key[: len(_KEY_PREFIX) + 12], ttl=self._ttl)
        except Exception as exc:  # noqa: BLE001 — fail-open volontaire
            log.warning("cache_set_error", error=str(exc), key=key[:32])

    async def mget(self, keys: list[str]) -> list[dict[str, Any] | None]:
        """Lecture groupée (1 aller-retour). Fail-open : liste de None si erreur.

        Retourne une liste alignée sur `keys` (None = miss). Un MGET évite
        N allers-retours Redis sur un batch -> latence d'ingestion quasi nulle.
        """
        if not self._enabled or not keys:
            return [None] * len(keys)
        try:
            raw_values = await self._client.mget(keys)
            out: list[dict[str, Any] | None] = []
            for raw in raw_values:
                if raw is None:
                    out.append(None)
                else:
                    try:
                        out.append(json.loads(raw))
                    except (json.JSONDecodeError, TypeError):
                        out.append(None)  # entrée corrompue -> traitée comme miss
            return out
        except Exception as exc:  # noqa: BLE001 — fail-open volontaire
            log.warning("cache_mget_error", error=str(exc), n_keys=len(keys))
            return [None] * len(keys)

    # ── Helper de haut niveau ─────────────────────────────────
    async def get_or_compute(
        self,
        input_payload: dict[str, Any],
        prompt_version: str,
        model: str,
        compute: Callable[[], Awaitable[dict[str, Any]]],
    ) -> tuple[dict[str, Any], bool]:
        """Pattern hit/miss : renvoie (résultat, cache_hit).

        `compute` est un callable async appelé UNIQUEMENT en cas de miss.
        C'est le point d'injection de l'appel LLM réel dans le pipeline.
        """
        key = self.make_key(input_payload, prompt_version, model)
        cached = await self.get(key)
        if cached is not None:
            return cached, True
        result = await compute()
        await self.set(key, result)
        return result, False

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()


_cache: EnrichmentCache | None = None


def get_cache() -> EnrichmentCache:
    """Singleton de cache. Si Redis est injoignable, cache désactivé (fail-open)."""
    global _cache
    if _cache is None:
        settings = get_settings()
        try:
            client = aioredis.from_url(
                settings.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            _cache = EnrichmentCache(client, enabled=True)
            log.info("cache_enabled", redis_url=_mask_url(settings.redis_url))
        except Exception as exc:  # noqa: BLE001
            log.warning("cache_disabled_unreachable", error=str(exc))
            _cache = EnrichmentCache(None, enabled=False)
    return _cache


async def close_cache() -> None:
    global _cache
    if _cache is not None:
        await _cache.close()
        _cache = None


def _mask_url(url: str) -> str:
    """Masque le mot de passe d'une URL Redis pour les logs."""
    if "@" in url:
        scheme, rest = url.split("://", 1)
        _, host = rest.rsplit("@", 1)
        return f"{scheme}://***@{host}"
    return url