"""Parser robuste : texte brut LLM -> objet Pydantic validé.

Cascade de stratégies (de la plus stricte à la plus permissive) :
  1. parse JSON direct.
  2. strip des fences markdown ```json ... ``` puis re-parse.
  3. extraction du premier bloc {...} balancé (ignore le texte environnant).
Puis coercion Pydantic. Toute sortie définitivement invalide lève
LLMResponseInvalidError (NON retryable : retenter reproduirait la sortie).

On ne fait JAMAIS confiance à la conformité annoncée par le modèle :
Pydantic revalide tout, y compris en mode strict OpenAI.
"""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from prism.llm.base import LLMResponseInvalidError
from prism.logging import get_logger

log = get_logger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

# Fence markdown : ```json\n{...}\n``` ou ```\n{...}\n```
_FENCE_RE = re.compile(
    r"```(?:json)?\s*(.*?)\s*```",
    re.DOTALL | re.IGNORECASE,
)


def parse_llm_json(raw: str) -> dict[str, Any]:
    """Extrait un dict Python du texte brut renvoyé par un LLM.

    Lève LLMResponseInvalidError si aucun JSON exploitable n'est trouvé.
    """
    if not raw or not raw.strip():
        raise LLMResponseInvalidError("Réponse LLM vide.")

    # Stratégie 1 : parse direct (cas idéal, mode strict propre).
    candidate = raw.strip()
    parsed = _try_json(candidate)
    if parsed is not None:
        return _ensure_dict(parsed)

    # Stratégie 2 : retirer les fences markdown puis re-parse.
    fence_match = _FENCE_RE.search(raw)
    if fence_match:
        parsed = _try_json(fence_match.group(1).strip())
        if parsed is not None:
            log.debug("json_parsed_via_fence")
            return _ensure_dict(parsed)

    # Stratégie 3 : extraire le premier bloc {...} balancé.
    block = _extract_balanced_object(raw)
    if block is not None:
        parsed = _try_json(block)
        if parsed is not None:
            log.debug("json_parsed_via_balanced_block")
            return _ensure_dict(parsed)

    raise LLMResponseInvalidError(
        f"Aucun JSON exploitable dans la réponse LLM (len={len(raw)}). "
        f"Début : {raw[:120]!r}"
    )


def parse_into_model(raw: str, model: type[TModel]) -> TModel:
    """Parse le texte brut puis valide/coerce dans le modèle Pydantic `model`.

    Distinction clé :
      - JSON absent/malformé -> LLMResponseInvalidError (structurel).
      - JSON valide mais hors contrat (catégorie inconnue, confidence
        incohérente...) -> converti en LLMResponseInvalidError avec le
        détail Pydantic, pour que l'appelant loggue la *raison métier*.
    """
    data = parse_llm_json(raw)
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        # On garde un résumé actionnable (champ + message), pas le dump brut.
        reasons = "; ".join(
            f"{'.'.join(str(loc) for loc in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()
        )
        raise LLMResponseInvalidError(
            f"Sortie LLM conforme en JSON mais invalide au schéma : {reasons}"
        ) from exc


# ────────────────────────────────────────────────────────────────
# Helpers internes
# ────────────────────────────────────────────────────────────────
def _try_json(text: str) -> Any | None:
    """json.loads tolérant -> None si échec (pas d'exception remontée)."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def _ensure_dict(parsed: Any) -> dict[str, Any]:
    """Normalise : certains modèles renvoient une liste à 1 élément."""
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
        log.debug("json_unwrapped_single_element_list")
        return parsed[0]
    raise LLMResponseInvalidError(
        f"JSON racine non-objet (type={type(parsed).__name__})."
    )


def _extract_balanced_object(text: str) -> str | None:
    """Retourne le premier bloc {...} à accolades balancées, ou None.

    Ignore les accolades à l'intérieur des chaînes JSON (gère les guillemets
    et échappements) pour ne pas tronquer sur un '{' dans une description.
    """
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    # Accolades jamais refermées -> réponse tronquée (max_tokens atteint).
    log.warning("json_truncated_unbalanced_braces", depth=depth)
    return None