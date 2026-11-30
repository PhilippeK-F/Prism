# Limites connues — Prism

Ces limites sont **assumées et documentées**, pas ignorées. Les connaître fait
partie de la maîtrise du pipeline.

## 1. Hallucinations résiduelles

La validation est **heuristique**, pas une preuve formelle.

- **Faux négatifs** : un nombre ≤ 10 inventé, ou une reformulation sémantiquement
  fausse sans chiffre, peut passer (`_check_invented_numbers` ignore ≤ 10 pour
  limiter les faux positifs).
- **Faux positifs** : corrigés au fil du run — ex. `39` vs prix d'entrée `39.99`
  (la partie entière est désormais tolérée).
- **Conclusion** : la validation est un **filtre de confiance**, pas un juge.
  Elle abaisse fortement le risque, ne l'annule pas.

## 2. Latence dominée par le LLM

Mesure démo : **~50 s / item** (llama3.2:3b, CPU, sans GPU). Le pipeline ne
supprime pas cette latence, il la :

- **masque** par la concurrence (`Semaphore`, + `OLLAMA_NUM_PARALLEL` serveur) ;
- **évite** par le cache (0 appel sur une entrée déjà enrichie).

Un pipeline de données LLM est **toujours** borné par le temps d'inférence. Le
travail d'ingénierie est de la cacher et de l'éviter, pas de la supprimer.

## 3. `PROMPT_VERSION` — invalidation manuelle

La clé de cache inclut `PROMPT_VERSION`. Elle doit être **bumée manuellement**
à chaque changement de template, de few-shot ou de schéma. Sinon le cache ressert
des sorties obsolètes (incohérence silencieuse).

- **Atténuation en place** : `loading.py` re-valide les hits cache par
  `ProductEnrichment.model_validate` avant écriture (rejet si hors contrat).
- **Amélioration possible** : dériver `PROMPT_VERSION` d'un hash automatique du
  template + du schéma (supprime l'erreur humaine).

## 4. Comportement selon le modèle

Le taux de rejet est une **fonction du modèle**, pas du pipeline.

- `llama3.2:3b` (démo) : ~10-15 % de rejets — catégorie hors enum (`household`),
  spec extrapolée (`24h` inventé sur une gourde).
- `llama3.1:8b` ou modèle avec meilleure adhérence JSON : rejets fortement réduits,
  **sans changer une ligne de pipeline**.

C'est la preuve de la séparation des responsabilités : le pipeline est robuste,
la qualité de sortie dépend du modèle branché derrière.

## 5. Transaction ouverte pendant les appels LLM

`run_enrichment_cycle` tient **un seul `session_scope`** pendant les appels LLM
(lents). Simple et atomique, mais :

- occupe une connexion du pool Postgres pendant des secondes ;
- bloque le `VACUUM` sur les tables touchées.

Pour du très haut débit : lire les pending dans une transaction courte, enrichir
**hors** session, puis ré-ouvrir une transaction pour écrire (en re-vérifiant que
la ligne n'a pas changé). Choix explicite : simplicité/atomicité > débit maximal.

## 6. Worker mono-process

- Le débit se scale par **processus multiples** (chacun son `BLPOP`, Redis
  distribue atomiquement), **pas** par threads (l'event loop est déjà saturée par
  la concurrence interne `enrich_batch`).
- Pas de **DLQ** (dead-letter queue) : un job échoué est perdu et doit être
  ré-empilé. Extension prévue : liste `prism:queue:failed`.

## 7. Validation sémantique = heuristiques métier

- `_check_invented_numbers` : compare les nombres description ↔ entrée (avec
  tolérance partie entière).
- plagiat / keywords : similarité Jaccard sur les mots (seuils empiriques).

Ces seuils (0.92, 0.8, `> 10`) sont des **réglages**, pas des vérités. Ils sont
isolés dans `validation.py` (une fonction par règle) pour être ajustés/testés
sans toucher au reste.