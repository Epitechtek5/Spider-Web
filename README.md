[![CI](https://github.com/Epitechtek5/Spider-Web/actions/workflows/ci.yml/badge.svg)](https://github.com/Epitechtek5/Spider-Web/actions/workflows/ci.yml)

Agent qui résout **seul** le démineur de Google, en ne s'appuyant que sur **la vision par
ordinateur** (captures d'écran, aucune lecture du DOM).

```
Chromium (Playwright)
   │ capture PNG
   ▼
Modèle de VISION ──► BoardState ──► Modèle de DÉCISION ──► Moves
   ▲                  (format standard)                       │
   └──────── clics aux coordonnées + attente de stabilité ◄───┘
```

## État d'avancement

- [x] Squelette : contrat (`schema.py`), interfaces vision / décision, mocks, simulateur, agent Playwright
- [x] CI (ruff + pytest sur Python 3.10, 3.12, 3.13 + évaluation & non-régression) et reviewers automatiques
- [x] Socle Metrics & Testing (golden set figé + dHash anti-fuite, benchmark P1, robustesse, E2E, explicabilité)
- [ ] Valider `schema.py` avec les personnes qui font les modèles
- [ ] Premier essai de l'agent sur la vraie page avec `MockVision` (clic, attente de stabilité)
- [ ] Collecter des captures annotées (`scripts/capture.py`) et mesurer la précision de la vision
- [ ] Modèle de vision (image -> `BoardState`)
- [ ] Modèle de décision (`BoardState` -> `Moves`), comparé à `RandomDecision` via `benchmark.py`

## Installation

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt
playwright install chromium          # télécharge le navigateur (pas fait par pip)
pip install -e .                     # optionnel : importer `demineur` partout
```

## Organisation

```
src/demineur/
├── schema.py        CONTRAT : BoardState, Geometry, Move, Moves (Pydantic)
├── agent.py         boucle Playwright : capture -> vision -> décision -> clics
├── vision/          interface VisionModel + MockVision
├── decision/        interface DecisionModel + RandomDecision (plancher de comparaison)
├── eval/            métriques grille/classification/E2E, golden set, robustesse, Grad-CAM/SHAP, MLflow
└── sim/             simulateur local (même format que la vision) + runner de parties
.github/             CI (workflows/ci.yml) et CODEOWNERS (reviewers automatiques)
data/golden/         jeu de test figé (captures + photos + manifeste SHA-256)
eval/                baselines de non-régression (`baselines.json`) et config benchmark P1
scripts/
├── annotate_golden.py annoter et figer de vraies captures/photos dans le golden set
├── benchmark.py       N parties d'un modèle de décision (victoires + coups sûrs réellement sûrs)
├── benchmark_p1.py    benchmark comparatif final des approches P1 (dashboard HTML + MLflow)
├── build_golden_set.py vérification d'intégrité et d'anti-fuite (SHA-256 + dHash)
├── capture.py         collecte de captures de la vraie page -> data/captures/
├── eval_vision.py     évaluation vision, robustesse, E2E, latence API et non-régression
├── explain_failures.py planches d'explicabilité sur les cas d'échec (focus 3 ↔ 8)
└── run_agent.py       lance l'agent sur la vraie page avec les modèles fournis
tests/               pytest (unitaires, solveur/fusion, robustesse, API, agent, non-régression)
```

## Le contrat (à ne changer que d'un commun accord)

Le modèle de **vision** implémente `analyze(png: bytes) -> BoardState`.
Le modèle de **décision** implémente `decide(state: BoardState) -> Moves`.

Grille, une chaîne par ligne, un caractère par case :

| Caractère | Sens |
|---|---|
| `?` | case cachée |
| `F` | drapeau |
| `.` | révélée, 0 mine autour |
| `1`-`8` | révélée, N mines autour |
| `*` | mine visible (partie perdue) |

```json
{"status": "playing", "rows": 8, "cols": 10,
 "grid": ["??1.....11", "..."], "mines_left": 8,
 "geometry": {"x0": 120, "y0": 210, "cell": 34}}
```

`geometry` (origine et taille de case en pixels) est **obligatoire pour jouer sur la vraie
page** : l'agent s'en sert pour convertir `(ligne, colonne)` en clic.
Les coups renvoyés : `{"moves": [{"action": "reveal"|"flag", "r": 3, "c": 5, "confidence": "certain"|"guess"}]}`.

## Utilisation

```bash
pytest                                              # tests
python scripts/benchmark.py --decision mon_module:MaDecision --difficulty medium --games 200
python scripts/benchmark_p1.py --config eval/benchmark_config.json --out-dir reports/p1_bench
python scripts/capture.py                           # construire le jeu de captures
python scripts/run_agent.py --vision mon_module:MaVision --decision mon_module:MaDecision
```

Voir [docs/metrics_and_testing.md](docs/metrics_and_testing.md) pour le guide complet d'évaluation,
d'annotation du golden set, d'explicabilité (Grad-CAM / SHAP / Occlusion) et de non-régression.

Brancher un modèle = fournir une classe sans argument de constructeur avec la bonne méthode,
puis la passer à `--vision` / `--decision` (`module:Classe`). `MockVision` et `RandomDecision`
permettent de tester la chaîne avant que les vrais modèles soient prêts.

Les modèles (vision et décision) ne sont **pas** dans ce dépôt de squelette : ils sont
développés séparément et se branchent via les interfaces ci-dessus.

## Contribuer

1. Créer une branche depuis `main` (`feat/...`, `fix/...`, `docs/...`) : pas de commit direct sur `main`.
2. Avant de pousser, lancer les mêmes vérifications que la CI :
   ```bash
   ruff check .
   pytest
   ```
3. Ouvrir une pull request. Les reviewers listés dans `CONTRIBUTORS.MD` sont demandés
   automatiquement via `.github/CODEOWNERS` ; la CI doit être verte avant le merge.
4. Toute modification de `schema.py` (le contrat) doit être validée par les personnes qui
   développent les modèles de vision et de décision.

## À vérifier / limites connues

- Les dimensions des niveaux (`sim/minesweeper.py::PRESETS`) sont à confirmer sur la vraie page.
- `agent.py` et `scripts/capture.py` n'ont pas été exécutés contre la vraie page de Google
  (testés uniquement par vérification de syntaxe) : premier test à faire avec `MockVision`.
- Le 1er clic du simulateur est sûr et ouvre une zone ; à confirmer pour le vrai jeu.
- Repère de coordonnées : `page.mouse.click` travaille en pixels CSS de la page. Les captures
  Playwright sont en pixels CSS par défaut (device scale factor 1) ; ne changez pas ce réglage
  sans adapter la géométrie.
- Si Google affiche un contrôle anti-robot, l'agent doit s'arrêter : ne pas le contourner.
