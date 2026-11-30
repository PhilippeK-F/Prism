"""Client LLM Ollama (local) via l'API REST /api/chat — sortie JSON par schéma.

Ollama accepte un JSON Schema complet dans le champ `format` (structured
output natif depuis v0.4). On réutilise le schéma Pydantic déjà rendu strict,
identique à celui envoyé à OpenAI -> contrat unique sur les deux providers.

httpx n'a pas de retry interne : le retry reste piloté par tenacity.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from prism.config import Settings, get_settings
from prism.llm.base import (
    LLMClient,
    LLMRateLimitError,
    LLMResponseInvalidError,
    LLMResult,
    LLMServerError,
    LLMTimeoutError,
    LLMTransientError,
)
from prism.logging import get_logger

log = get_logger(__name__)


class OllamaClient(LLMClient):
    """Client async Ollama à sortie JSON contrainte par schéma."""

    provider = "ollama"

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._base_url = self._settings.ollama_base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(self._settings.llm_timeout),
        )

    @property
    def model(self) -> str:
        return self._settings.ollama_model

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResult:
        started = time.perf_counter()
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            # Structured output : le schéma JSON lui-même pilote la génération.
            "format": json_schema,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        try:
            response = await self._client.post("/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Timeout Ollama : {exc}") from exc
        except httpx.ConnectError as exc:
            raise LLMTransientError(f"Connexion Ollama impossible : {exc}") from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            body = self._safe_body(exc.response)
            if status == 429:
                raise LLMRateLimitError(f"Ollama 429 : {body}") from exc
            if status >= 500:
                raise LLMServerError(f"Ollama HTTP {status} : {body}") from exc
            raise LLMResponseInvalidError(f"Ollama HTTP {status} : {body}") from exc
        except httpx.HTTPError as exc:
            raise LLMTransientError(f"Erreur HTTP Ollama : {exc}") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)

        content = self._extract_content(data)
        if content is None:
            raise LLMResponseInvalidError(
                "Réponse Ollama sans contenu exploitable."
            )

        result = LLMResult(
            content=content,
            model=self.model,
            provider=self.provider,
            latency_ms=latency_ms,
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
        )
        log.debug(
            "ollama_call_ok",
            model=self.model,
            latency_ms=latency_ms,
            in_tokens=result.input_tokens,
            out_tokens=result.output_tokens,
        )
        return result

    async def aclose(self) -> None:
        await self._client.aclose()

    # ── Helpers d'extraction / traduction ─────────────────────
    @staticmethod
    def _extract_content(data: dict[str, Any]) -> str | None:
        message = data.get("message") or {}
        content = message.get("content")
        return content if isinstance(content, str) and content.strip() else None

    @staticmethod
    def _safe_body(response: httpx.Response) -> str:
        try:
            return response.text[:200]
        except Exception:  # noqa: BLE001
            return "<unlisible>"