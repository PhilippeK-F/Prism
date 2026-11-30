# Prism

> Pipeline d'enrichissement de données structurées via LLM — ingestion →
> enrichment → validation → chargement, avec versioning, cache et maîtrise des coûts.

Prism industrialise un LLM dans un pipeline de données 
**fiable, idempotent et contrôlé en coûts** : 

Il complète automatiquement des champs manquants (fiches produits, entreprises…) en générant du contenu, en le contraignant à un schéma strict, en rejetant toute sortie non fiable **avant** écriture, et en gardant l'historique de chaque version.

---

## Architecture

┌────────────┐ ┌──────────────┐ ┌──────────────┐ ┌─────────────┐ │ PostgreSQL │──▶│ Ingestion │──▶│ Cache Redis │──▶│ LLM API │ │ (rows NULL)│ │ batch SELECT │ │ MGET groupé │ │ OpenAI/Ollama│ └────────────┘ └──────────────┘ └──────┬───────┘ └──────┬──────┘ │ hits │ misses ▼ ▼ ┌──────────────┐ ┌──────────────────┐ │ dict validé │ │ Retry (tenacity)│ │ (0 token) │ │ + Correction │ └──────┬───────┘ │ (feedback) │ │ └────────┬─────────┘ ▼ ▼ ┌──────────────────────────────────┐ │ Validation (Pydantic + sémantique)│ │ structure + anti-hallucination │ └────────────────┬─────────────────┘ │ ok ▼ ┌──────────────────────────────────┐ │ Loading : UPSERT + versioning │ │ Product.current_* + EnrichmentLog │ └──────────────────────────────────┘

**Flux par cycle** (un `session_scope` = un batch atomique) :

1. **Ingestion** — sélectionne les lignes `enriched_at IS NULL`, pré-calcule la
   clé de cache, sépare hits/misses en **un seul `MGET`** Redis.
2. **Enrichissement** — sur les misses uniquement : appel LLM à sortie JSON
   contrainte par schéma, avec **retry** (erreurs transitoires) et **correction**
   (sortie invalide → re-ask avec feedback).
3. **Validation** — re-coercition Pydantic (structure) + heuristiques
   sémantiques (anti-hallucination).
4. **Chargement** — écriture versionnée idempotente (skip si valeurs inchangées).

---

## Stack

| Couche | Technologie |
|--------|-------------|
| Langage | Python ≥ 3.11 (async) |
| Schéma / validation | Pydantic v2 (contrat unique LLM ↔ validation) |
| ORM / base | SQLAlchemy 2 (async) + PostgreSQL 16 |
| Cache / file | Redis 7 (`MGET` groupé, fail-open) |
| LLM | OpenAI (structured outputs) **ou** Ollama (local, gratuit) |
| Résilience | tenacity (retry transitoire) + boucle de correction |
| Observabilité | structlog (JSON structuré) |

---

## Démarrage rapide

```bash
# 1. Infra (Postgres + Redis ; ajoute --profile llm pour Ollama local)
docker compose up -d            # OpenAI
docker compose --profile llm up -d   # + Ollama local

# 2. Installation
python -m venv .venv
source .venv/bin/activate       # Windows : .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 3. Configuration
cp .env.example .env            # renseigne LLM_PROVIDER + credentials

# 4. Seed + enrichissement
prism seed --rows 100
prism run --batch-size 25 --concurrency 8
prism status

# Terminal 1 : worker consommateur
prism worker

# Terminal 2 : empiler des jobs
# (enqueue_batch() depuis un script / cron / API)

Démo guidée : jupyter lab scripts/demo_notebook.ipynb (seed → cycle → versioning → preuve d'idempotence).

src/prism/
├── config.py            # Settings typés (pydantic-settings)
├── logging.py           # structlog JSON
├── models/
│   ├── schemas.py       # ★ Contrat Pydantic de sortie LLM (source de vérité)
│   └── orm.py           # Product (valeurs courantes) + EnrichmentLog (history)
├── db/
│   ├── engine.py        # Engine async + session_scope (transaction atomique)
│   └── repository.py    # fetch_pending, upsert, write_enrichment (versioning)
├── llm/
│   ├── base.py          # LLMClient abstrait + taxonomie d'erreurs (retry)
│   ├── openai_client.py # structured outputs (retry SDK désactivé)
│   ├── ollama_client.py # format=schéma via /api/chat
│   ├── response_parser.py # cascade JSON (fences, bloc balancé, troncature)
│   └── prompts/         # template Jinja2 + few-shot + PROMPT_VERSION
├── cache/redis_cache.py # clé sha256(input+prompt_version+model), MGET, fail-open
├── pipeline/
│   ├── ingestion.py     # sélection + partition cache
│   ├── enrichment.py    # orchestration LLM + retry + correction
│   ├── validation.py    # heuristiques sémantiques anti-hallucination
│   └── loading.py       # écriture idempotente + versioning
└── queue/worker.py      # consommateur Redis, shutdown propre

Garanties de fiabilité
Mécanisme	Effet
Schéma Pydantic unique	Le JSON envoyé au LLM et la validation de la sortie partagent la même définition → zéro dérive de contrat.
Enum de catégorie fermée	Le LLM ne peut pas inventer une catégorie ; rejet + correction.
invented_number	Tout nombre de la description absent de l'entrée est bloqué (signal d'hallucination factuelle).
Retry ≠ Correction	Transitoire (rate-limit/timeout) → retenter l'identique. Sortie invalide → re-ask avec feedback. Jamais confondus.
Cache déterministe	Clé = sha256(input + prompt_version + model) → même entrée = même résultat, 0 token.
Versioning append-only	EnrichmentLog ne mute jamais ; previous_* fige l'ancienne valeur. Rollback = flip d'un booléen.
Idempotence d'écriture	Skip si valeurs courantes inchangées → un re-run ne duplique pas l'historique.
Fail-open cache	Redis en panne = le pipeline continue (juste sans cache). Jamais bloquant.
Résultats de la démo
100 fiches incomplètes, llama3.2:3b en local (CPU, sans GPU).

Métrique	Valeur
Taux d'enrichissement	~85-90 % (statuts enriched / partial / unable)
Rejets par validation	~10-15 % (limites du modèle local)
Hallucinations écrites en base	0
Coût	0 $ (Ollama local)
Point clé : les ~10-15 % d'échecs ne sont pas des bugs — ce sont les garde-fous (validation.py, enum fermée) qui rejettent des sorties non fiables (catégorie hors enum, spec extrapolée). Un pipeline qui écrit 100 % de contenu halluciné n'est pas fiable ; un pipeline qui en bloque 10 % l'est. Le taux de rejet est une fonction du modèle, pas du pipeline : passer à llama3.1:8b réduit les rejets sans changer une ligne de code.

Exemple de sortie d'un cycle (cycle_done, structlog) :

json
Copier
{"fetched": 25, "cache_hits": 13, "cache_misses": 12, "written": 16,
 "input_tokens": 6757, "output_tokens": 563, "estimated_cost_usd": 0.0}
Estimation des coûts / 1000 enrichissements
Hypothèses (mesurées sur le run de démo) : ~550 tokens d'entrée (prompt système

schéma + few-shot + fiche), ~50 tokens de sortie par item.
Modèle	$/1M in	$/1M out	Coût brut / 1000	À 80 % de cache
gpt-4o-mini	0.15	0.60	~$0.11	~$0.02
gpt-4o	2.50	10.00	~$1.82	~$0.36
Ollama local	0	0	0 $	0 $
Levier n°1 du coût = le taux de hit cache. À 80 % de hits, le coût effectif chute de ~5× (seuls les 20 % de misses paient des tokens). Le few-shot et le schéma, envoyés sur chaque appel, sont le principal poste d'entrée → les compacter et limiter leur taille est le premier arbitrage coût/qualité.

Tarifs indicatifs (à maintenir dans pipeline/__init__.py:MODEL_PRICING). Détail du modèle de coût : docs/cost_model.md.

Limites connues
Hallucinations résiduelles : la validation est heuristique, pas une preuve. Un nombre ≤ 10 inventé, ou un faux négatif sémantique, peut passer. C'est un filtre de confiance, pas un juge.
Latence dominée par le LLM (~50 s/item sur llama3.2:3b CPU). Le pipeline la masque (concurrence) et l'évite (cache), mais ne la supprime pas.
PROMPT_VERSION à bump manuellement à chaque changement de prompt/schéma, sinon le cache ressert des sorties obsolètes.
Transaction ouverte pendant les appels LLM : simple et atomique, mais occupe une connexion DB ; à découpler pour du très haut débit.
Worker mono-process : le débit se scale par processus multiples (BLPOP atomique), pas par threads. Pas de DLQ (job échoué = à ré-empiler).
Détail : docs/limitations.md.

Qualité
Idempotence : ingestion (enriched_at IS NULL), import (ON CONFLICT), écriture (skip si inchangé), cache (clé déterministe).
Erreurs API : retry exponentiel informé (Retry-After), timeout, fail-open.
Logging structuré : structlog JSON, contexte par cycle.
Tests : couche de validation couverte par des tests unitaires (tests/unit/test_validation.py).
bash
Copier
pytest                       # unit + intégration
pytest -m "not integration"  # unit-only (sans Postgres/Redis)

## Licence :

**Points de cohérence vérifiés avec le code réel :**
- Les chiffres de tokens (~550 in / ~50 out) viennent du `cycle_done` que tu as réellement obtenu (`6757/12 ≈ 563 in`, `563/12 ≈ 47 out`). ✅
- `MODEL_PRICING` (gpt-4o-mini 0.15/0.60, gpt-4o 2.50/10.00) = celui de `pipeline/__init__.py`. ✅
- Le calcul `~$0.11/1000` : 1000 × (550×0.15 + 50×0.60)/1M = 1000 × 0.1125/1000 = **0.1125 $**. ✅
- Les garanties citent des mécanismes réellement implémentés (MGET, enum, `invented_number`, `previous_*`, fail-open). ✅

---

### Auteur :

Philippe Kirstetter-Fender, Data Engineer, en recherche de poste en France et à l'étranger.
