"""Interface abstraite des clients LLM + taxonomie d'erreurs pour le retry.

Le pipeline ne dépend QUE de LLMClient (et LLMResult). OpenAI et Ollama
implémentent cette interface ; le reste du code ignore le provider réel.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


# ────────────────────────────────────────────────────────────────
# Résultat normalisé d'un appel LLM
# ────────────────────────────────────────────────────────────────
@dataclass(slots=True)
class LLMResult:
    """Sortie brute d'un appel LLM, prête à parser puis à tracer.

    `content` : la chaîne JSON renvoyée par le modèle (non validée ici).
    Les compteurs alimentent directement `EnrichmentMeta` (coût + latence).
    """

    content: str
    model: str
    provider: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None

    @property
    def total_tokens(self) -> int | None:
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens


# ────────────────────────────────────────────────────────────────
# Taxonomie d'erreurs — pilote la stratégie de retry (tenacity)
# ────────────────────────────────────────────────────────────────
class LLMError(Exception):
    """Erreur de base du LLM. Non retryable par défaut."""


class LLMTransientError(LLMError):
    """Erreur transitoire, RETRYABLE (rate limit, timeout, 5xx, réseau)."""


class LLMRateLimitError(LLMTransientError):
    """HTTP 429 / quota dépassé. Retry avec backoff + respect de Retry-After."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMTimeoutError(LLMTransientError):
    """Timeout client ou serveur. Retryable."""


class LLMServerError(LLMTransientError):
    """HTTP 5xx fournisseur. Retryable (panne amont temporaire)."""


class LLMResponseInvalidError(LLMError):
    """Réponse obtenue mais inexploitable (JSON absent/malformé). NON retryable :
    retenter la même requête reproduira probablement la même sortie invalide.
    On route vers une correction ciblée ou un échec, pas une boucle de retry."""


# ────────────────────────────────────────────────────────────────
# Contrat commun aux clients
# ────────────────────────────────────────────────────────────────
class LLMClient(ABC):
    """Interface unique d'un client LLM à sortie structurée."""

    #: Identifiant de provider (ex. "openai", "ollama") — tracé dans EnrichmentMeta.
    provider: str

    @property
    @abstractmethod
    def model(self) -> str:
        """Nom du modèle actif (ex. "gpt-4o-mini", "llama3.1:8b")."""

    @abstractmethod
    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResult:
        """Génère une réponse JSON conforme à `json_schema`.

        Implémentation attendue :
          - OpenAI : mode `response_format` strict (structured outputs).
          - Ollama : `format=json` + prompt rappelant le schéma.
        Doit lever les erreurs typées (LLMRateLimitError, ...) — JAMAIS
        laisser remonter une exception brute du SDK.
        """

    @abstractmethod
    async def aclose(self) -> None:
        """Libère les ressources (httpx client, connexion SDK)."""

    async def __aenter__(self) -> "LLMClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()