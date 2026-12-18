# Guide Metrics & Testing (Personne 3)

Ce guide explique comment utiliser le socle d'évaluation, le jeu de test figé (« golden set »),
la suite de tests et la CI pour prouver que le système fonctionne et ne régresse pas.

## 1. Golden set figé (`data/golden/`)

- Le manifeste `data/golden/manifest.json` référence les images **jamais utilisées pour entraîner**,
  séparées par `source` (`"capture"` vs `"photo"`), avec la vérité terrain `BoardState`, les 4 coins
  optionnels (`corners`) et l'empreinte **SHA-256** de chaque image.
- Vérifier l'intégrité (SHA-256) et l'absence de fuite exacte ou quasi-doublon (`dHash` résistant au
  redimensionnement / recompression JPEG) dans les dossiers d'entraînement :
  ```bash
  python scripts/build_golden_set.py --verify data/golden/manifest.json --train-dir data/captures
  ```
- Ajouter une **vraie capture ou photo** (mode fichier `.txt` ou mode interactif OpenCV 4 coins) :
  ```bash
  python scripts/annotate_golden.py --image photo.jpg --annotation photo.txt --id photo_real_01 --source photo
  python scripts/annotate_golden.py --interactive --image capture.png --id capture_real_01 --source capture
  ```

## 2. Benchmark final P1, Évaluation Bout en bout, Latence API & MLflow

Pour comparer toutes les approches P1 déclarées dans `eval/benchmark_config.json` en une commande
(séparé Captures vs Photos, 4 graphiques SVG comparatifs, robustesse, E2E et gate) :

```bash
python scripts/benchmark_p1.py \
  --config eval/benchmark_config.json \
  --out-dir reports/p1_benchmark
```

- Ajoutez `--compare-to reports/champion/report.json` pour la **non-régression dynamique**
  (bloque le modèle candidat s'il dégrade une métrique par rapport au champion précédent).
- Ajoutez `--mlflow` (après `pip install -e '.[eval]'`) pour historiser chaque approche P1 dans MLflow
  et générer automatiquement `mlflow_table.md`.
- Pour une évaluation ad hoc (ou mesurer la latence d'une API active avec `--api-url`) :

```bash
python scripts/eval_vision.py \
  --vision demineur.eval:SyntheticReferenceVision \
  --vision p1.cnn:CNNVision \
  --decision demineur.decision:RandomDecision \
  --e2e --e2e-games 5 \
  --api-url http://127.0.0.1:8000 \
  --manifest data/golden/manifest.json \
  --baselines eval/baselines.json \
  --robustness \
  --save-crops \
  --out-dir reports/benchmark
```

- Sorties générées dans `--out-dir` :
  - `report.md` (synthèse comparative, captures vs photos, 3 vs 8, E2E, API, robustesse, gate)
  - `dashboard.html` (4 graphiques SVG comparatifs + matrices de confusion avec encadré rouge `3 ↔ 8`)
  - `failure_cases.md` et `failure_cases.json` (+ `failure_crops/` si `--save-crops`)

## 3. Explicabilité (Grad-CAM / SHAP / Occlusion)

Génération automatique des planches d'explicabilité sur les cas d'échec (focus `3 ↔ 8` en priorité) :

```bash
python scripts/explain_failures.py \
  --vision demineur.eval:SyntheticReferenceVision \
  --manifest data/golden/manifest.json \
  --out-dir reports/explanations
```

Primitives disponibles dans `src/demineur/eval/explainability.py` :
- `compute_gradcam(model, target_layer, input_tensor, class_idx=...)` pour les CNN PyTorch de P1.
- `compute_shap_image(predict_fn, image_rgb, ...)` avec le package `shap`.
- `compute_occlusion_sensitivity(predict_proba, image_rgb, target_class=...)` sans dépendance lourde.

## 4. Décision & coups « sûrs » réellement sûrs

```bash
python scripts/benchmark.py \
  --decision mon_module:MonSolveur \
  --difficulty medium \
  --games 200 \
  --baselines eval/baselines.json
```

Vérifie automatiquement chaque coup marqué `confidence="certain"` contre les vraies mines du simulateur.

## 5. Suite de tests & non-régression

```bash
ruff check .
pytest -v
```

Pour tester directement un nouveau modèle de vision ou de décision contre la suite :
```bash
DEMINEUR_VISION_CLASS=p1.cnn:CNNVision pytest tests/test_non_regression.py
DEMINEUR_DECISION_CLASS=p2.solver:MonSolveur pytest tests/test_solver_and_fusion.py
```

Dès que l'API FastAPI est exposée sous `demineur.api:app`, `tests/test_api_integration.py` la cible
automatiquement via `TestClient`.
