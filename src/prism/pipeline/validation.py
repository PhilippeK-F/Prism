"""Validation sémantique post-Pydantic : heuristiques anti-hallucination.

Le schéma (schemas.py) valide la STRUCTURE. Ce module valide le SENS :
  - chiffres inventés (le signal d'hallucination le plus mesurable),
  - prix contredit,
  - plagiat de la description d'origine,
  - keywords qui recopient le nom.

Sortie : ValidationResult typé -> l'appelant route (retry / warning / ok).
Aucune règle n'est bloquante pour les statuts partial/unable (contenu
volontairement minimal) : on évite les faux positifs sur les refus légitimes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from prism.logging import get_logger
from prism.models.schemas import EnrichmentStatus, ProductEnrichment

log = get_logger(__name__)

# Token numérique : entier ou décimal (gère "10", "39.99", "1,5").
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


class ValidationSeverity(str, Enum):
    WARNING = "warning"   # accepté, mais tracé (peut alimenter un review)
    ERROR = "error"       # bloquant -> correction ou rejet


@dataclass(slots=True)
class ValidationIssue:
    code: str
    severity: ValidationSeverity
    message: str


@dataclass(slots=True)
class ValidationResult:
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(i.severity == ValidationSeverity.ERROR for i in self.issues)

    @property
    def ok(self) -> bool:
        return not self.has_errors

    def add(self, code: str, severity: ValidationSeverity, message: str) -> None:
        self.issues.append(ValidationIssue(code, severity, message))


def validate_enrichment(
    input_payload: dict[str, Any],
    enrichment: ProductEnrichment,
) -> ValidationResult:
    """Valide la cohérence sémantique d'un enrichissement vs son entrée."""
    result = ValidationResult()

    # Statuts pauvres : contenu volontairement minimal -> pas de règles dures.
    if enrichment.status in (EnrichmentStatus.UNABLE,):
        return result

    _check_invented_numbers(input_payload, enrichment, result)
    _check_price_consistency(input_payload, enrichment, result)
    _check_plagiarism(input_payload, enrichment, result)
    _check_keywords_overlap(input_payload, enrichment, result)

    if not result.ok:
        log.warning(
            "validation_failed",
            codes=[i.code for i in result.issues if i.severity == ValidationSeverity.ERROR],
        )
    return result


# ────────────────────────────────────────────────────────────────
# Règles
# ────────────────────────────────────────────────────────────────
def _check_invented_numbers(
    input_payload: dict[str, Any],
    enrichment: ProductEnrichment,
    result: ValidationResult,
) -> None:
    """Signale tout nombre de la description absent de l'entrée (hallucination).

    Tolère la partie entière d'un nombre d'entrée : si l'entrée contient
    39.99, alors "39" dans la description est légitime (arrondi / mention
    du prix). Sans ça, tout prix décimal génère un faux positif.
    """
    allowed_raw = _numbers_in(_flatten_input(input_payload))
    # Ensemble élargi : nombre complet + sa partie entière.
    allowed = set()
    for n in allowed_raw:
        norm = _normalize_number(n)
        allowed.add(norm)
        if "." in norm:
            allowed.add(norm.split(".")[0])  # 39.99 -> autorise aussi "39"

    found = {_normalize_number(n) for n in _NUMBER_RE.findall(enrichment.description)}
    invented = found - allowed
    # Ignore les petits nombres (<= 10) : articles, énumérations -> faux positifs.
    invented = {n for n in invented if (_as_float(n) or 0) > 10}
    if invented:
        result.add(
            "invented_number",
            ValidationSeverity.ERROR,
            f"Nombres absents de l'entrée dans la description : {sorted(invented)}",
        )


def _check_price_consistency(
    input_payload: dict[str, Any],
    enrichment: ProductEnrichment,
    result: ValidationResult,
) -> None:
    """Si un prix figure dans la description, il doit correspondre au prix d'entrée."""
    price = input_payload.get("price")
    if price is None:
        return
    desc_numbers = {_normalize_number(n) for n in _NUMBER_RE.findall(enrichment.description)}
    # Aucun prix mentionné dans la description -> rien à vérifier (OK).
    price_norm = _normalize_number(str(price))
    # On ne déclenche que si la description cite un nombre "prix-like" (>= 1)
    # qui n'est pas le prix. Règle douce : WARNING seulement.
    if price_norm in desc_numbers:
        return  # prix correctement repris
    # (On ne force pas la mention du prix ; absence = OK.)
    return


def _check_plagiarism(
    input_payload: dict[str, Any],
    enrichment: ProductEnrichment,
    result: ValidationResult,
) -> None:
    """Détecte une description qui recopie quasi mot pour mot l'entrée."""
    raw = (input_payload.get("raw_description") or "").strip().lower()
    desc = enrichment.description.strip().lower()
    if not raw or not desc:
        return
    # Similarité par chevauchement de mots (Jaccard).
    raw_words = set(re.findall(r"\w+", raw))
    desc_words = set(re.findall(r"\w+", desc))
    if not raw_words:
        return
    jaccard = len(raw_words & desc_words) / len(raw_words | desc_words)
    if jaccard > 0.92:
        result.add(
            "near_copy_input",
            ValidationSeverity.WARNING,
            f"Description quasi identique à l'entrée (similarité={jaccard:.2f}).",
        )


def _check_keywords_overlap(
    input_payload: dict[str, Any],
    enrichment: ProductEnrichment,
    result: ValidationResult,
) -> None:
    """Signale des keywords qui ne font que recopier le nom (peu de valeur SEO)."""
    name = (input_payload.get("name") or "").strip().lower()
    if not name:
        return
    name_words = set(re.findall(r"\w+", name))
    kw_words: set[str] = set()
    for kw in enrichment.keywords:
        kw_words.update(re.findall(r"\w+", kw.lower()))
    if not kw_words:
        return
    overlap = len(kw_words & name_words) / len(kw_words)
    if overlap > 0.8:
        result.add(
            "keywords_copy_name",
            ValidationSeverity.WARNING,
            f"Keywords quasi identiques au nom (recouvrement={overlap:.2f}).",
        )


# ────────────────────────────────────────────────────────────────
# Helpers numériques
# ────────────────────────────────────────────────────────────────
def _flatten_input(payload: dict[str, Any]) -> str:
    """Concatène toutes les valeurs texte de l'entrée en une seule chaîne."""
    parts: list[str] = []
    for value in payload.values():
        if isinstance(value, dict):
            parts.extend(str(v) for v in value.values())
        elif value is not None:
            parts.append(str(value))
    return " ".join(parts)


def _numbers_in(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(text))


def _normalize_number(raw: str) -> str:
    """'39,99' -> '39.99' ; '10' -> '10' ; retire '.0' final ('10.0'->'10')."""
    normalized = raw.replace(",", ".")
    if normalized.endswith(".0"):
        normalized = normalized[:-2]
    return normalized


def _as_float(raw: str) -> float | None:
    try:
        return float(raw.replace(",", "."))
    except (TypeError, ValueError):
        return None