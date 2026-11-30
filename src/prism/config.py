"""Configuration centralisée de Prism, chargée depuis l'environnement / .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["openai", "ollama"]


class Settings(BaseSettings):
    """Paramètres globaux du pipeline, typés et validés au démarrage."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────
    llm_provider: LLMProvider = Field(default="openai")
    openai_api_key: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.1:8b")
    llm_timeout: int = Field(default=30, gt=0)

    # ── PostgreSQL ───────────────────────────────────────────
    database_url: str = Field(
        default="postgresql+asyncpg://prism:prism@localhost:5432/prism"
    )

    # ── Redis ────────────────────────────────────────────────
    redis_url: str = Field(default="redis://localhost:6379/0")
    cache_ttl_seconds: int = Field(default=86_400, gt=0)

    # ── Pipeline ─────────────────────────────────────────────
    batch_size: int = Field(default=25, gt=0)
    max_retries: int = Field(default=3, ge=0)
    retry_backoff_base: float = Field(default=2.0, gt=0)

    # ── Observabilité ────────────────────────────────────────
    log_level: str = Field(default="INFO")

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        normalized = value.upper()
        if normalized not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"log_level invalide : {value!r}")
        return normalized

    @model_validator(mode="after")
    def _check_provider_credentials(self) -> "Settings":
        if self.llm_provider == "openai" and not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY est requis quand LLM_PROVIDER=openai"
            )
        return self

    @property
    def active_model(self) -> str:
        """Modèle LLM effectivement utilisé selon le provider actif."""
        return self.openai_model if self.llm_provider == "openai" else self.ollama_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton de configuration (chargé une seule fois par process)."""
    return Settings()  # type: ignore[call-arg]