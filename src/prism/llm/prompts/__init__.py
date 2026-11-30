"""Construction des prompts d'enrichissement (système versionné + utilisateur).

Point de jonction entre :
  - schemas.to_llm_json_schema(ProductEnrichment)  -> contrat de sortie
  - few_shot_examples.render_few_shot_block()       -> ancrage format/confidence
  - product_enrichment.j2                           -> assemblage système

PROMPT_VERSION est la 3e composante de la clé de cache Redis : bump à chaque
changement de template, de few-shot ou de schéma -> invalide tout le cache.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from prism.llm.prompts.few_shot_examples import render_few_shot_block
from prism.models.schemas import MIN_CONFIDENCE, to_llm_json_schema, ProductEnrichment

# ── Version du prompt (composante de la clé de cache) ──────────
# Règle : bump à CHAQUE modification de product_enrichment.j2, du few-shot,
# ou du schéma ProductEnrichment. ex. "v1" -> "v2" invalide tout le cache.
PROMPT_VERSION = "v1"

_TEMPLATE_DIR = Path(__file__).parent
_ENV = Environment(
    loader=FileSystemLoader(_TEMPLATE_DIR),
    undefined=StrictUndefined,   # variable manquante -> erreur au boot, pas en prod
    trim_blocks=True,
    lstrip_blocks=True,
    autoescape=False,            # prompt texte, pas de HTML
)


@lru_cache(maxsize=1)
def get_system_prompt() -> str:
    """Prompt système, rendu UNE seule fois (identique pour tous les produits).

    Contient : règles + contrat JSON (schéma strict) + exemples few-shot.
    """
    template = _ENV.get_template("product_enrichment.j2")
    schema_json = json.dumps(
        to_llm_json_schema(ProductEnrichment),
        ensure_ascii=False,
        separators=(",", ":"),   # compact -> moins de tokens sur CHAQUE appel
    )
    return template.render(
        schema_json=schema_json,
        few_shot_block=render_few_shot_block(),
        min_confidence=MIN_CONFIDENCE,
    )


def build_user_prompt(input_payload: dict[str, Any]) -> str:
    """Prompt utilisateur : la fiche brute à enrichir, en JSON canonique.

    On ne transmet QUE les champs d'entrée (contrat de grounding) et on
    retire les valeurs None/vide pour ne pas induire le modèle.
    """
    cleaned = {
        k: v
        for k, v in input_payload.items()
        if v not in (None, "", {}, [])
    }
    fiche = json.dumps(cleaned, ensure_ascii=False, indent=2)
    return (
        "Enrichis la fiche produit suivante en respectant le schéma et les "
        "règles du prompt système.\n\n"
        "FICHE À ENRICHIR :\n"
        f"{fiche}\n\n"
        "Renvoie UNIQUEMENT le JSON conforme au schéma."
    )


def build_prompts(input_payload: dict[str, Any]) -> tuple[str, str]:
    """Construit le couple (system_prompt, user_prompt) pour une fiche.

    `input_payload` = Product.input_payload() -> mêmes champs que la clé de
    cache Redis (cohérence grounding <-> cache).
    """
    return get_system_prompt(), build_user_prompt(input_payload)