"""Exemples few-shot entrée -> sortie conforme au schéma ProductEnrichment.

Principe de conception : couvrir les 3 statuts (enriched / partial / unable)
et les cas limites. Un modèle qui ne voit que des exemples "enriched"
INVENTE du contenu sur les entrées pauvres -> hallucination.

Ces dicts sont validés au runtime par ProductEnrichment (test unitaire) :
si le schéma évolue, cette source casse au test, pas en production.
"""

from __future__ import annotations

import json
from typing import Any

# Un exemple = (entrée brute transmise au LLM, sortie attendue conforme).
FewShotExample = tuple[dict[str, Any], dict[str, Any]]

FEW_SHOT_EXAMPLES: list[FewShotExample] = [
    # ── CAS 1 : entrée riche -> enrichment complet (enriched) ──
    (
        {
            "name": "Enceinte Bluetooth portable SoundCore Motion 1",
            "brand": "Anker",
            "raw_description": "Enceinte 10W, IPX7, autonomie 12h, Bluetooth 5.3",
            "price": 39.99,
            "attributes": {"couleur": "noir", "poids_g": 540, "etanche": True},
        },
        {
            "description": (
                "Enceinte Bluetooth portable Anker SoundCore Motion 1 délivrant "
                "10W de son dans un format compact étanche IPX7. Son autonomie "
                "de 12 heures et sa connectique Bluetooth 5.3 en font un allié "
                "de choix pour l'écoute nomade, à la maison comme en extérieur."
            ),
            "category": "electronics",
            "keywords": ["enceinte bluetooth", "portable", "etanche", "anker", "nomade"],
            "summary": "Enceinte Bluetooth étanche 10W, 12h d'autonomie.",
            "confidence": 0.92,
            "grounded_fields": ["name", "brand", "raw_description", "price", "attributes"],
            "status": "enriched",
            "reasoning": (
                "Marque et specs explicites (audio, Bluetooth) -> catégorie "
                "electronics certaine, description basée uniquement sur les specs."
            ),
        },
    ),
    # ── CAS 2 : entrée partielle -> champs manquants assumés (partial) ──
    (
        {
            "name": "Thé vert sencha 100g",
            "brand": None,
            "raw_description": None,
            "price": 8.5,
            "attributes": {"poids_g": 100},
        },
        {
            "description": (
                "Thé vert sencha conditionné en sachet de 100 grammes. Le sencha "
                "est un thé vert japonais non oxydé, apprécié pour ses notes "
                "végétales et fraîches. Marque et détails de préparation non "
                "précisés dans la fiche."
            ),
            "category": "food_beverage",
            "keywords": ["thé vert", "sencha", "japonais", "vrac", "100g"],
            "summary": "Thé vert sencha japonais en sachet de 100 g.",
            "confidence": 0.68,
            "grounded_fields": ["name", "price", "attributes"],
            "status": "partial",
            "reasoning": (
                "Catégorie fiable via le nom, mais marque et description "
                "absentes -> contenu limité aux seules données disponibles."
            ),
        },
    ),
    # ── CAS 3 : entrée trop pauvre -> refus d'inventer (unable) ──
    (
        {
            "name": "Réf. XJ-2938",
            "brand": None,
            "raw_description": None,
            "price": None,
            "attributes": {},
        },
        {
            "description": (
                "Données insuffisantes pour générer une description fiable : "
                "la fiche ne contient qu'une référence opaque, sans marque, "
                "description, prix ni attribut exploitable."
            ),
            "category": "other",
            "keywords": ["reference", "xj-2938", "donnees-manquantes"],
            "summary": "Référence XJ-2938 (données insuffisantes).",
            "confidence": 0.15,
            "grounded_fields": ["name"],
            "status": "unable",
            "reasoning": (
                "Uniquement une référence opaque, aucune donnée descriptive. "
                "Refus d'inventer une catégorie ou une description."
            ),
        },
    ),
    # ── CAS 4 : ambiguïté de catégorie résolue via attributs ──
    (
        {
            "name": "Gourde isotherme 750ml",
            "brand": "Chilly's",
            "raw_description": "Gourde inox double paroi, garde le froid 24h",
            "price": 24.9,
            "attributes": {"materiau": "inox", "contenance_ml": 750, "usage": "sport"},
        },
        {
            "description": (
                "Gourde isotherme Chilly's en inox à double paroi, contenance "
                "750 ml. Conçue pour maintenir les boissons froides jusqu'à 24 "
                "heures, elle cible un usage sport et quotidien nomade."
            ),
            "category": "sports_outdoors",
            "keywords": ["gourde", "isotherme", "inox", "sport", "reutilisable"],
            "summary": "Gourde isotherme inox 750 ml, froid 24h.",
            "confidence": 0.74,
            "grounded_fields": ["name", "brand", "raw_description", "attributes"],
            "status": "enriched",
            "reasoning": (
                "Attribut usage=sport tranche l'ambiguïté maison/sport -> "
                "sports_outdoors retenu ; description fidèle aux specs fournies."
            ),
        },
    ),
]


def render_few_shot_block(examples: list[FewShotExample] | None = None) -> str:
    """Formate les exemples en bloc few-shot injectable dans le prompt système.

    Format entrée/sortie explicite + JSON compact pour limiter les tokens.
    La cohérence format <-> schéma est ce que le modèle imite.
    """
    examples = examples or FEW_SHOT_EXAMPLES
    parts: list[str] = [
        "Voici des exemples d'enrichissement. Pour chaque exemple, "
        "l'ENTREE est la fiche brute et la SORTIE est le JSON attendu.",
        "",
    ]
    for i, (inp, out) in enumerate(examples, start=1):
        parts.append(f"### Exemple {i}")
        parts.append("ENTREE :")
        parts.append(json.dumps(inp, ensure_ascii=False))
        parts.append("SORTIE :")
        parts.append(json.dumps(out, ensure_ascii=False))
        parts.append("")
    return "\n".join(parts)


def few_shot_token_estimate(examples: list[FewShotExample] | None = None) -> int:
    """Estimation grossière du coût en tokens du bloc few-shot (~4 char/token).

    Le few-shot est envoyé sur CHAQUE appel -> son coût se multiplie par le
    nombre d'enrichissements. Utile pour arbitrer nombre d'exemples vs coût.
    """
    block = render_few_shot_block(examples)
    return max(1, len(block) // 4)