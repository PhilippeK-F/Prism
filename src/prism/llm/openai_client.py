"""Client LLM OpenAI — mode structured outputs (JSON schema strict).

Points clés :
  - retry interne du SDK DESACTIVÉ (max_retries=0) : le retry est piloté
    par tenacity dans enrichment.py, sinon on double-compte les appels.
  - Traduction systématique des erreurs SDK en erreurs typées Prism
    (le pipeline ne dépend jamais d'exceptions openai.* en dur).
"""

from __future__ import annotations

import time
from typing import Any

import openai
from openai import AsyncOpenAI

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


class OpenAIClient(LLMClient):
    """Client async OpenAI à sortie JSON contrainte par schéma."""

    provider = "openai"

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        # max_retries=0 : on reprend la main sur le retry (tenacity).
        self._client = AsyncOpenAI(
            api_key=self._settings.openai_api_key,
            timeout=self._settings.llm_timeout,
            max_retries=0,
        )

    @property
    def model(self) -> str:
        return self._settings.openai_model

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
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "product_enrichment",
                        "strict": True,
                        "schema": json_schema,
                    },
                },
            )
        except openai.RateLimitError as exc:
            raise LLMRateLimitError(
                self._extract_message(exc),
                retry_after=self._extract_retry_after(exc),
            ) from exc
        except openai.APITimeoutError as exc:
            raise LLMTimeoutError(self._extract_message(exc)) from exc
        except openai.APIConnectionError as exc:
            raise LLMTransientError(self._extract_message(exc)) from exc
        except openai.APIStatusError as exc:
            status = exc.status_code
            if status >= 500:
                raise LLMServerError(self._extract_message(exc)) from exc
            # 4xx hors rate-limit (ex. 400 schéma invalide) : non retryable.
            raise LLMResponseInvalidError(
                f"OpenAI HTTP {status} : {self._extract_message(exc)}"
            ) from exc

        latency_ms = int((time.perf_counter() - started) * 1000)

        content = self._extract_content(response)
        if content is None:
            raise LLMResponseInvalidError(
                "Réponse OpenAI sans contenu exploitable (content=None)."
            )

        usage = getattr(response, "usage", None)
        result = LLMResult(
            content=content,
            model=self.model,
            provider=self.provider,
            latency_ms=latency_ms,
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
        )
        log.debug(
            "openai_call_ok",
            model=self.model,
            latency_ms=latency_ms,
            in_tokens=result.input_tokens,
            out_tokens=result.output_tokens,
        )
        return result

    async def aclose(self) -> None:
        await self._client.close()

    # ── Helpers de traduction / extraction ────────────────────
    @staticmethod
    def _extract_message(exc: openai.APIError) -> str:
        """Message lisible depuis une exception SDK, sans stack-trace brute."""
        msg = getattr(exc, "message", None) or str(exc)
        return str(msg)[:300]

    @staticmethod
    def _extract_retry_after(exc: openai.RateLimitError) -> float | None:
        """Lit l'en-tête Retry-After (secondes) si présent dans la réponse."""
        response = getattr(exc, "response", None)
        if response is None:
            return None
        headers = getattr(response, "headers", {})
        raw = headers.get("retry-after") or headers.get("x-ratelimit-reset-requests")
        if raw is None:
            return None
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _extract_content(response: Any) -> str | None:
        try:
            return response.choices[0].message.content
        except (AttributeError, IndexError):
            return None