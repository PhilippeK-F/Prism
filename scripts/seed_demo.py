"""Seed de démonstration : génère des fiches produits INCOMPLÈTES.

Distribution réaliste de la complétude (pour tester les 3 statuts) :
  ~30% riches   -> le LLM doit produire "enriched"
  ~50% partielles-> "partial" (catégorie fiable, contenu limité)
  ~20% pauvres  -> "unable" (refus d'inventer)

Idempotent : external_id déterministes (DEMO-00001...) + upsert (ON CONFLICT).
Relancer le seed ne duplique jamais les lignes.
"""

from __future__ import annotations

import random
from typing import Any

from faker import Faker
from sqlalchemy.ext.asyncio import AsyncSession

from prism.db.repository import upsert_product
from prism.logging import get_logger

log = get_logger(__name__)
fake = Faker("fr_FR")

# Profils produits réalistes (nom, marque, description, attributs, prix).
# On retire aléatoirement des champs pour simuler des fiches incomplètes.
_PROFILES: list[dict[str, Any]] = [
    {
        "name": "Enceinte Bluetooth portable SoundCore Motion 1",
        "brand": "Anker",
        "raw_description": "Enceinte 10W, IPX7 étanche, autonomie 12h, Bluetooth 5.3",
        "price": 39.99,
        "attributes": {"couleur": "noir", "poids_g": 540, "etanche": True},
    },
    {
        "name": "Clavier mécanique compact K2 Pro",
        "brand": "Keychron",
        "raw_description": "Switch hot-swap, rétroéclairage RGB, sans fil 2.4G/Bluetooth",
        "price": 99.0,
        "attributes": {"format": "75%", "switch": "red", "langue": "AZERTY"},
    },
    {
        "name": "Thé vert sencha 100g",
        "brand": None,
        "raw_description": None,
        "price": 8.5,
        "attributes": {"poids_g": 100},
    },
    {
        "name": "Gourde isotherme 750ml",
        "brand": "Chilly's",
        "raw_description": "Gourde inox double paroi, garde le froid 24h",
        "price": 24.9,
        "attributes": {"materiau": "inox", "contenance_ml": 750, "usage": "sport"},
    },
    {
        "name": "Aspirateur robot X10+",
        "brand": "Ecovacs",
        "raw_description": "Navigation LiDAR, aspiration 5000Pa, station auto-vidante",
        "price": 449.99,
        "attributes": {"autonomie_min": 180, "capacite_L": 2.5, "wifi": True},
    },
    {
        "name": "Sneakers Runner Air Mesh",
        "brand": "Nike",
        "raw_description": "Chaussure de running mesh respirant, amorti mousse",
        "price": 89.9,
        "attributes": {"pointure": "42", "couleur": "gris", "usage": "course"},
    },
    {
        "name": "Réf. XJ-2938",
        "brand": None,
        "raw_description": None,
        "price": None,
        "attributes": {},
    },
    {
        "name": "Café moulu Arabica 250g",
        "brand": "Malongo",
        "raw_description": "Assemblage 100% arabica, torréfaction française",
        "price": 6.9,
        "attributes": {"poids_g": 250, "mouture": "filtre"},
    },
    {
        "name": "Lampe de bureau LED articulée",
        "brand": None,
        "raw_description": "3 intensités, port USB, bras flexible",
        "price": 29.99,
        "attributes": {"puissance_w": 12, "couleur_lumiere": "blanc chaud/froid"},
    },
    {
        "name": "Tapis de yoga antidérapant 6mm",
        "brand": "Decathlon",
        "raw_description": None,
        "price": 19.99,
        "attributes": {"epaisseur_mm": 6, "materiau": "TPE"},
    },
    {
        "name": "Montre connectée FitActive 3",
        "brand": "Amazfit",
        "raw_description": "Cardio, SpO2, GPS, 120 modes sport, autonomie 14 jours",
        "price": 79.0,
        "attributes": {"etanche": "5ATM", "ecran": "AMOLED 1.43"},
    },
    {
        "name": "Réf. KQ-7712",
        "brand": None,
        "raw_description": None,
        "price": None,
        "attributes": {},
    },
]

# Champs qu'on peut "casser" pour simuler l'incomplétude (jamais `name`).
_DROPPABLE = ("brand", "raw_description", "price", "attributes")


def _make_incomplete(profile: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Retire aléatoirement des champs d'un profil selon un niveau de complétude."""
    roll = rng.random()
    data = dict(profile)
    data["attributes"] = dict(profile.get("attributes") or {})

    if roll < 0.30:
        # Riche : on garde tout (le LLM doit produire "enriched").
        return data

    if roll < 0.80:
        # Partiel : on retire 1-2 champs non critiques.
        for field in rng.sample(_DROPPABLE, k=rng.randint(1, 2)):
            data[field] = None if field != "attributes" else {}
        return data

    # Pauvre : on ne garde que le nom (le LLM doit répondre "unable").
    for field in _DROPPABLE:
        data[field] = None if field != "attributes" else {}
    return data


async def seed_products(session: AsyncSession, count: int = 100) -> int:
    """Insère `count` fiches incomplètes (idempotent). Retourne le nb inséré."""
    rng = random.Random(42)  # reproductible
    inserted = 0
    for i in range(1, count + 1):
        profile = _PROFILES[i % len(_PROFILES)]
        data = _make_incomplete(profile, rng)
        external_id = f"DEMO-{i:05d}"
        await upsert_product(
            session,
            external_id=external_id,
            name=data["name"],
            brand=data.get("brand"),
            raw_description=data.get("raw_description"),
            price=data.get("price"),
            attributes=data.get("attributes") or {},
        )
        inserted += 1

    log.info("seed_done", count=inserted)
    return inserted


async def _main() -> None:
    """Point d'entrée standalone : `python scripts/seed_demo.py [count]`."""
    import sys

    from prism.db.engine import dispose_engine, init_models, session_scope
    from prism.logging import configure_logging

    configure_logging()
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    try:
        await init_models()
        async with session_scope() as session:
            n = await seed_products(session, count=count)
        print(f"🌱 {n} fiche(s) insérée(s).")
    finally:
        await dispose_engine()


if __name__ == "__main__":
    import asyncio

    asyncio.run(_main())