# -a-va-tre-tout-noir

Lecture automatique de plateaux de démineur (captures d'écran et photos d'écran).
Ce dépôt contient pour l'instant la partie **Personne 1 : modèle + dataset** :
génération et annotation des données, détection de la grille et classification des cases.

```
image ──► détection de grille ──► découpe des cases ──► classification ──► JSON
          (OpenCV ou YOLO-pose)    (warpPerspective)     (baseline / CNN)
```

## Installation

```bash
uv sync --extra pose      # --extra pose : YOLO-pose (ultralytics, AGPL-3.0), facultatif
uv run pytest -q          # 35 tests, ~15 s
```

## Lire un plateau

```bash
uv run mine-vision predict capture.png --classifier models/small_cnn.pt --viz verif.png
# avec le détecteur keypoints :      --detector yolo --weights models/board_pose.pt
# si les dimensions sont connues :   --rows 16 --cols 30
```

Sortie (contrat pour le solveur) :

```json
{
  "rows": 16, "cols": 30,
  "corners": [[x, y], [x, y], [x, y], [x, y]],
  "grid_score": 3.1, "detector": "classic", "classifier": "small_cnn",
  "cells": [{"row": 0, "col": 0, "classe": "closed", "proba": 0.998}, ...]
}
```

`classe` ∈ `closed`, `0` (case vide révélée), `1` … `8`, `flag`, `mine`.
`cells` est en ordre ligne par ligne ; `corners` = coins de la zone des cases (HG, HD, BD, BG).
En Python : `BoardReader(detector, classifier).read(image_rgb)` (`src/mine_vision/pipeline.py`).

## Reproduire données et modèles

```bash
uv run dvc repro                 # pipeline complet (dvc.yaml), paramètres dans params.yaml
uv run dvc metrics show          # métriques des classifieurs et des détecteurs
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # suivi des entraînements
```

| Étape DVC | Commande | Sortie |
|---|---|---|
| `generate` | `mine-vision generate` | `data/synthetic/` : plateaux synthétiques + vérité terrain |
| `split` | `mine-vision split` | `data/splits.json` : split par plateau ou par source |
| `cells` | `mine-vision cells` | `data/cells/{train,val,test}.npz` |
| `train_classifier@*` | `mine-vision train --arch …` | `models/*.pt|pkl`, `metrics/classifier_*.json` |
| `export_yolo`, `train_yolo` | `mine-vision export-yolo / train-yolo` | `models/board_pose.pt` |
| `eval_grid_*` | `mine-vision eval-grid` | `metrics/grid_{classic,yolo}.json` |

## Documentation

- [docs/dataset.md](docs/dataset.md) : collecte, annotation, données synthétiques, augmentations, split, versionnage.
- [docs/models.md](docs/models.md) : approches comparées, métriques, suivi MLflow.

## Organisation du code

```
src/mine_vision/
  classes.py, schema.py        classes de cases et format d'annotation (JSON par image)
  synth/                       générateur de plateaux synthétiques (règles, thèmes, scène)
  augment.py                   simulation de photo d'écran (perspective, reflets, moiré, …)
  dataset/                     split sans fuite, extraction des cases, outil d'annotation
  grid/                        détection de grille : classic (OpenCV), keypoints (YOLO-pose), évaluation
  classify/                    baselines, CNN, fine-tuning, entraînement + MLflow
  pipeline.py, cli.py          lecture de bout en bout, ligne de commande
```

---
<sub>Généré avec une IA</sub>
