"""Modèles SQLAlchemy ORM — table produit (valeurs courantes) + historique append-only."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base déclarative commune à tous les modèles ORM."""


class Product(Base):
    """Fiche produit : champs d'entrée bruts + valeurs enrichies courantes.

    Le flag `enriched_at` (NULL = jamais enrichi) pilote l'ingestion :
        SELECT ... WHERE enriched_at IS NULL  (ou périmé)
    Les colonnes `current_*` sont la projection dénormalisée du dernier
    EnrichmentLog `is_current=True`, pour éviter un JOIN en lecture métier.
    """

    __tablename__ = "product"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)

    # Identifiant métier externe (SKU, référence catalogue) — clé d'idempotence.
    external_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)

    # ── Champs d'entrée (source de vérité pour le grounding) ──
    name: Mapped[str] = mapped_column(String(512), nullable=False)
    brand: Mapped[str | None] = mapped_column(String(256))
    raw_description: Mapped[str | None] = mapped_column(Text)
    price: Mapped[float | None] = mapped_column(Float)
    attributes: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)

    # ── Valeurs enrichies courantes (dérivées, jamais la source) ──
    current_description: Mapped[str | None] = mapped_column(Text)
    current_category: Mapped[str | None] = mapped_column(String(64))
    current_keywords: Mapped[list[str] | None] = mapped_column(JSONB)
    current_summary: Mapped[str | None] = mapped_column(String(128))
    current_confidence: Mapped[float | None] = mapped_column(Float)
    current_status: Mapped[str | None] = mapped_column(String(16))

    # ── État du pipeline ──
    enriched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    enrichments: Mapped[list["EnrichmentLog"]] = relationship(
        back_populates="product",
        cascade="all, delete-orphan",
        order_by="EnrichmentLog.created_at.desc()",
    )

    __table_args__ = (
        # Index partiel : accélère la sélection des lignes à enrichir.
        Index(
            "ix_product_pending",
            "id",
            postgresql_where=text("enriched_at IS NULL"),
        ),
    )

    def input_payload(self) -> dict[str, Any]:
        """Extrait les champs d'entrée transmis au LLM (contrat de grounding)."""
        return {
            "name": self.name,
            "brand": self.brand,
            "raw_description": self.raw_description,
            "price": self.price,
            "attributes": self.attributes,
        }

    def current_snapshot(self) -> dict[str, Any]:
        """Instantané des valeurs enrichies courantes (pour le versioning)."""
        return {
            "description": self.current_description,
            "category": self.current_category,
            "keywords": self.current_keywords,
            "summary": self.current_summary,
            "confidence": self.current_confidence,
            "status": self.current_status,
        }


class EnrichmentLog(Base):
    """Historique immuable (append-only) de chaque enrichissement.

    Règle d'or : on n'UPDATE jamais une ligne d'historique. Pour « garder
    l'ancienne valeur », chaque nouvelle écriture fige `previous_*` (snapshot
    des valeurs courantes AVANT réécriture) et bascule l'ancienne ligne en
    `is_current=False`.
    """

    __tablename__ = "enrichment_log"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("product.id", ondelete="CASCADE"), nullable=False
    )

    # ── Valeurs générées par le LLM ──
    description: Mapped[str | None] = mapped_column(Text)
    category: Mapped[str | None] = mapped_column(String(64))
    keywords: Mapped[list[str] | None] = mapped_column(JSONB)
    summary: Mapped[str | None] = mapped_column(String(128))
    confidence: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str | None] = mapped_column(String(16))
    grounded_fields: Mapped[list[str] | None] = mapped_column(JSONB)
    reasoning: Mapped[str | None] = mapped_column(Text)

    # ── Snapshot des valeurs PRÉCÉDENTES (exigence « garder l'ancienne valeur ») ──
    previous_description: Mapped[str | None] = mapped_column(Text)
    previous_category: Mapped[str | None] = mapped_column(String(64))
    previous_keywords: Mapped[list[str] | None] = mapped_column(JSONB)
    previous_summary: Mapped[str | None] = mapped_column(String(128))

    # ── Traçabilité technique (coût, latence, reproductibilité) ──
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(32), nullable=False)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)

    is_current: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    product: Mapped["Product"] = relationship(back_populates="enrichments")

    __table_args__ = (
        # Index partiel : retrouver « la version courante » d'un produit.
        Index(
            "ix_enrichment_current",
            "product_id",
            postgresql_where=text("is_current = true"),
        ),
    )