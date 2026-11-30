# Modèle de coût — Prism

## Hypothèses mesurées (démo llama3.2:3b, 100 fiches)

Extrait réel d'un `cycle_done` (12 items enrichis via LLM) :

input_tokens = 6 757 -> 563 tokens d'entrée / item output_tokens = 563 -> 47 tokens de sortie / item

Arrondi de travail : **~550 tokens in / ~50 tokens out par enrichissement.**

Le poste dominant est l'**entrée** : le prompt système (règles + JSON Schema
strict + bloc few-shot) est envoyé sur **chaque** appel. C'est lui qu'il faut
optimiser en premier (compacter le schéma, limiter le nombre d'exemples).

## Coût par 1000 enrichissements (cache froid)

| Modèle | $/1M in | $/1M out | Formule (1000 ×) | Coût / 1000 |
|--------|---------|----------|------------------|-------------|
| `gpt-4o-mini` | 0.15 | 0.60 | (550·0.15 + 50·0.60)/1000 | **~$0.11** |
| `gpt-4o` | 2.50 | 10.00 | (550·2.50 + 50·10.0)/1000 | ~$1.83 |
| Ollama local | 0 | 0 | — | **0 $** |

> Tarifs indicatifs OpenAI, à maintenir dans `pipeline/__init__.py:MODEL_PRICING`.
> Un modèle local a un coût monétaire nul mais un **coût en latence** (voir
> `limitations.md`).

## Impact du cache (levier n°1)

Le cache frappe sur toute entrée déjà enrichie (même `input + prompt_version +
model`). Le coût effectif est proportionnel aux **misses**, pas au volume traité.

| Taux de hit cache | Misses / 1000 | Coût effectif (gpt-4o-mini) |
|-------------------|---------------|-----------------------------|
| 0 % (froid) | 1000 | ~$0.11 |
| 50 % | 500 | ~$0.06 |
| 80 % | 200 | **~$0.02** |
| 95 % | 50 | ~$0.01 |

**Un re-run sur catalogue stable tend vers 0 $** : ingestion idempotente
(`enriched_at IS NULL`) + cache chaud + skip d'écriture si valeurs inchangées.

## Leviers de réduction (par ordre d'efficacité)

1. **Cache** — ne jamais re-payer une entrée déjà vue (clé déterministe).
2. **Compacter le prompt système** — schéma sérialisé compact, few-shot minimal
   mais couvrant les 3 statuts (enriched/partial/unable).
3. **Choix du modèle** — `gpt-4o-mini` suffit pour de la catégorisation/description
   courte ; `gpt-4o` n'est justifié que si la qualité de sortie l'exige.
4. **`max_tokens`** — borner la sortie évite les débordements verbeux (payés).
5. **Batch** — regrouper N fiches par appel réduirait le prompt système par item
   (non implémenté ici : compromis robustesse/coût par item).

## Ce qui N'est PAS compté

- Latence (coût temps, pas monétaire) — voir `limitations.md`.
- Coût d'infrastructure (Postgres, Redis, hébergement worker).
- Retries : un item en échec terminal a consommé des tokens **sans** produire
  de sortie utile. Le taux d'échec du modèle est donc un **coût caché** :
  ~10-15 % de rejets sur un petit modèle local = ~10-15 % de tokens gaspillés.
  