"""Contrats Pydantic de sortie LLM — source unique de vérité du schéma.

Ce module définit ce que le LLM DOIT produire. Il sert à la fois :
  - de JSON Schema envoyé au LLM (structured outputs / function calling),
  - de validateur de la réponse reçue (anti-hallucination).
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

# ────────────────────────────────────────────────────────────────
# Constantes métier — espace fermé pour brider l'hallucination
# ────────────────────────────────────────────────────────────────
CATEGORIES = (
    "electronics",
    "home_garden",
    "apparel",
    "sports_outdoors",
    "beauty_health",
    "toys_games",
    "food_beverage",
    "office_supplies",
    "other",
)

# Seuil minimal de confiance pour accepter une réponse sans review humain.
MIN_CONFIDENCE = 0.6

# Champs d'entrée autorisés à servir de source (pour le grounding).
INPUT_FIELDS = ("name", "brand", "raw_description", "price", "attributes")


class EnrichmentStatus(str, Enum):
    """Statut de l'enrichissement produit par le LLM."""

    ENRICHED = "enriched"          # champs générés avec succès
    PARTIAL = "partial"            # certains champs non déterminables
    UNABLE = "unable"              # entrée trop pauvre pour enrichir


class ProductEnrichment(BaseModel):
    """Sortie contrainte du LLM pour une fiche produit.

    `extra="forbid"` refuse tout champ inventé par le modèle.
    Les `Field(description=...)` alimentent directement le JSON Schema
    envoyé au LLM : ils guident sa génération ET documentent le contrat.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    # ── Contenu généré ──────────────────────────────────────
    description: Annotated[
        str,
        Field(
            description=(
                "Description marchande concise et factuelle du produit, "
                "1 à 3 phrases, sans inventer de caractéristique absente "
                "de l'entrée."
            ),
            min_length=40,
            max_length=600,
        ),
    ]
    category: Annotated[
        str,
        Field(
            description=(
                "Catégorie unique parmi la liste autorisée. "
                "Utiliser 'other' si aucune ne correspond."
            ),
        ),
    ]
    keywords: Annotated[
        list[str],
        Field(
            description=(
                "5 à 8 mots-clés SEO pertinents, en minuscules, "
                "sans dupliquer le nom exact du produit."
            ),
            min_length=3,
            max_length=8,
        ),
    ]
    summary: Annotated[
        str,
        Field(
            description="Résumé ultra-court (<= 120 caractères) pour affichage liste.",
            min_length=10,
            max_length=120,
        ),
    ]

    # ── Métadonnées de fiabilité (anti-hallucination) ──────
    confidence: Annotated[
        float,
        Field(
            description=(
                "Confiance auto-évaluée [0.0-1.0] sur la justesse de la "
                "catégorie et de la description au vu des seules données "
                "d'entrée."
            ),
            ge=0.0,
            le=1.0,
        ),
    ]
    grounded_fields: Annotated[
        list[str],
        Field(
            description=(
                "Liste des champs d'entrée réellement utilisés pour produire "
                "la sortie (sous-ensemble de "
                + ", ".join(INPUT_FIELDS)
                + ")."
            ),
        ),
    ]
    status: Annotated[
        EnrichmentStatus,
        Field(description="Statut de l'enrichissement."),
    ]
    reasoning: Annotated[
        str,
        Field(
            description=(
                "Justification courte (<= 200 caractères) expliquant la "
                "catégorie retenue et les limites rencontrées."
            ),
            max_length=200,
        ),
    ]

    # ── Validations métier ──────────────────────────────────
    @field_validator("category")
    @classmethod
    def _category_in_closed_set(cls, v: str) -> str:
        normalized = v.strip().lower()
        if normalized not in CATEGORIES:
            raise ValueError(
                f"Catégorie hors espace autorisé : {v!r}. "
                f"Attendu parmi {CATEGORIES}."
            )
        return normalized

    @field_validator("keywords")
    @classmethod
    def _normalize_keywords(cls, v: list[str]) -> list[str]:
        cleaned = [k.strip().lower() for k in v if k and k.strip()]
        # Dédoublonnage préservant l'ordre
        seen: set[str] = set()
        unique = [k for k in cleaned if not (k in seen or seen.add(k))]
        if not unique:
            raise ValueError("Au moins un mot-clé non vide est requis.")
        return unique

    @model_validator(mode="after")
    def _coherence_status_confidence(self) -> "ProductEnrichment":
        # Un statut UNABLE doit avoir une confiance basse et peu de contenu.
        if self.status == EnrichmentStatus.UNABLE and self.confidence > 0.4:
            raise ValueError(
                "Incohérence : status=unable mais confidence trop élevée "
                f"({self.confidence})."
            )
        # Un enrichissement complet doit dépasser le seuil de confiance.
        if (
            self.status == EnrichmentStatus.ENRICHED
            and self.confidence < MIN_CONFIDENCE
        ):
            raise ValueError(
                f"status=enriched exige confidence >= {MIN_CONFIDENCE}, "
                f"reçu {self.confidence}."
            )
        return self


class BatchEnrichmentResponse(BaseModel):
    """Enveloppe pour un appel LLM batché (N produits -> N sorties).

    Le LLM renvoie une liste indexée par `row_id` pour permettre le
    ré-association robuste après traitement parallèle / désordre.
    """

    model_config = ConfigDict(extra="forbid")

    results: list[dict[str, Any]] = Field(
        description=(
            "Liste d'objets {'row_id': int, 'enrichment': ProductEnrichment}."
        ),
    )

    @model_validator(mode="after")
    def _coerce_each_result(self) -> "BatchEnrichmentResponse":
        coerced: list[dict[str, Any]] = []
        for item in self.results:
            if "row_id" not in item or "enrichment" not in item:
                raise ValueError(
                    f"Entrée batch invalide (clés row_id/enrichment requises) : {item!r}"
                )
            enriched = ProductEnrichment.model_validate(item["enrichment"])
            coerced.append({"row_id": int(item["row_id"]), "enrichment": enriched})
        self.results = coerced
        return self


def to_llm_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Produit le JSON Schema strict à envoyer au LLM (OpenAI structured outputs).

    Centralise la génération du schéma pour que prompts et validation
    partagent exactement la même définition.
    """
    schema = model.model_json_schema()
    # OpenAI 'strict' mode exige additionalProperties=false partout.
    return _enforce_strict(schema)


def _enforce_strict(schema: dict[str, Any]) -> dict[str, Any]:
    """Rend récursivement un schéma compatible avec le mode strict OpenAI."""
    if schema.get("type") == "object":
        schema["additionalProperties"] = False
        props = schema.get("properties", {})
        for sub in props.values():
            _enforce_strict(sub)
        # Le mode strict exige que toutes les propriétés soient requises.
        schema["required"] = list(props.keys())
    if schema.get("type") == "array" and "items" in schema:
        _enforce_strict(schema["items"])
    # Résout les $defs pour les enums imbriqués.
    for sub in schema.get("$defs", {}).values():
        _enforce_strict(sub)
    return schema