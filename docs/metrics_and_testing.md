# Guide Metrics & Testing (Personne 3)

Ce guide explique comment utiliser le socle d'évaluation, le jeu de test figé (« golden set »),
la suite de tests et la CI pour prouver que le système fonctionne et ne régresse pas.

## 1. Golden set figé (`data/golden/`)

- Le manifeste `data/golden/manifest.json` référence les images **jamais utilisées pour entraîner**,
  séparées par `source` (`"capture"` vs `"photo"`), avec la vérité terrain `BoardState`, les 4 coins
  optionnels (`corners`) et l'empreinte **SHA-256** de chaque image.
- Vérifier l'intégrité et l'absence de fuite dans les dossiers d'entraînement :
  ```bash
  python scripts/build_golden_set.py --verify data/golden/manifest.json --train-dir data/captures
  ```
- Le jeu actuel (`1.0-synthetic`) sert de socle CI ; dès que de vraies captures et photos sont
  annotées, elles s'ajoutent dans `data/golden/captures/` et `data/golden/photos/` puis sont figées
  dans `manifest.json`.

## 2. Évaluation Vision, Benchmark P1 & MLflow

Pour évaluer un ou plusieurs modèles P1 (`module:Classe` implémentant `VisionModel`) :

```bash
python scripts/eval_vision.py \
  --vision demineur.eval:SyntheticReferenceVision \
  --vision p1.cnn:CNNVision \
  --manifest data/golden/manifest.json \
  --baselines eval/baselines.json \
  --robustness \
  --save-crops \
  --out-dir reports/benchmark
```

- Ajoutez `--mlflow` (après `pip install -e '.[eval]'`) pour historiser chaque approche P1 dans MLflow.
- Si un modèle P1 expose en plus les 4 coins en perspective (photos), il peut implémenter le hook
  optionnel `analyze_with_details(png: bytes) -> tuple[BoardState, dict]` avec `{"corners": [(x, y) x4]}`.
- Sorties générées dans `--out-dir` :
  - `report.md` (tableau comparatif captures vs photos, 3 vs 8, latence, robustesse, gate)
  - `dashboard.html` (dashboard autonome avec matrices de confusion colorées et encadré rouge `3 ↔ 8`)
  - `report.json` et `failure_cases.json` (+ `failure_crops/` si `--save-crops`)

## 3. Explicabilité (Grad-CAM / SHAP / Occlusion)

Disponible dans `src/demineur/eval/explainability.py` :
- `compute_gradcam(model, target_layer, input_tensor, class_idx=...)` pour les CNN PyTorch de P1.
- `compute_shap_image(predict_fn, image_rgb, ...)` avec le package `shap`.
- `compute_occlusion_sensitivity(predict_proba, image_rgb, target_class=...)` sans dépendance lourde,
  compatible avec n'importe quel classifieur de cases.
- `save_explanation_panel(image_rgb, heatmap, out_path, title=...)` exporte le visuel côte à côte.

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
