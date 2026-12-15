# BMED

Bot de pronostics football et tennis. Il publie ses pronostics dans
`predictions.json` et les envoie à brainbot. Depuis la PR 1, chaque
pronostic est aussi mesuré : journal, règlement, métriques.

## Mesure (PR 1)

- `journal.py` — à chaque run, `bot.py` ajoute une ligne par
  pronostic dans `history/predictions.jsonl` (append-only, jamais
  écrasé). Seul le premier pronostic émis avant le coup d'envoi pour
  un match compte pour les métriques (`is_evaluated=true`). Modèle
  gelé en `model_version: v1` : aucun coefficient n'a été modifié.
- `settle.py` — récupère les scores finaux (football-data.org,
  ESPN tennis) et complète les champs de résultat du journal
  (`result`, `settled_at`, `outcome`). Lancé automatiquement par le
  workflow après chaque run du bot. Simulation : `python settle.py --dry-run`.
- `metrics.py` — calcule, par sport / marché / qualité de données :
  taux de réussite avec intervalle de Wilson, Brier score, log loss,
  calibration par tranches de 10 points, et comparaison aux étalons
  simples (toujours domicile / toujours le mieux classé).
  `python metrics.py` affiche le résumé, `--json rapport.json` écrit
  aussi le rapport complet.

Critères de décision, fixés avant les résultats : minimum 200
pronostics réglés par sport et par marché avant tout verdict ; un
progrès de modèle est retenu si le Brier baisse d'au moins 0,01 avec
un intervalle de confiance excluant 0. Le taux de réussite seul ne
décide jamais.

## Tests

`python -m unittest discover -s tests -v` — aucun appel réseau,
fixtures uniquement. Le workflow `.github/workflows/tests.yml` lance
ces tests à chaque push et chaque pull request : c'est un filet de
protection qui vérifie que le journal, le règlement et les calculs
de métriques restent corrects quand le code évolue.
