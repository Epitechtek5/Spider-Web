# Modèles

Deux problèmes, chacun avec des approches comparées sur les mêmes splits :

1. **détection de grille** : trouver les 4 coins de la zone des cases et le nombre de lignes et de colonnes ;
2. **classification des cases** : `closed`, `0`…`8`, `flag`, `mine` pour chaque case redressée.

## 1. Détection de grille

### OpenCV classique (`grid/classic.py`), sans apprentissage

1. **Candidats** : Canny, puis segments de Hough dessinés dans un masque et fermés à plusieurs échelles ;
   contours, enveloppe convexe, quadrilatère (`approxPolyDP`).
2. **Redressement** de chaque candidat (`warpPerspective`, avec une marge autour).
3. **Périodicité** : profils des gradients projetés en x et en y, gradients saturés pour qu'une frontière faible
   mais présente sur toutes les lignes (damier) compte autant qu'un bord fort.
   - période : autocorrélation, chaque décalage étant noté avec ses multiples ;
   - phase : filtre en peigne ;
   - un filtre max fusionne les doubles bords des tuiles séparées par un espace.
4. **Contrôle 2D** : une vraie colonne de cases montre aussi les lignes horizontales de la grille ;
   les bandes extérieures qui n'en ont pas (cadre, en-tête, compteurs) sont retirées.
5. **Bords** : régression linéaire robuste sur les lignes intérieures, qui donne les coins recalés
   et le nombre de lignes et de colonnes. Le meilleur candidat est retenu au score de grille.

Si `rows`/`cols` sont connus (option `--rows/--cols`), ils sont imposés.

### Keypoints YOLO-pose (`grid/keypoints.py`)

Une boîte « board » et 4 points-clés (HG, HD, BD, BG ; `flip_idx` [1, 0, 3, 2] pour le retournement horizontal),
fine-tuning de `yolo11n-pose`. Les coins prédits passent ensuite dans la même étape de périodicité,
qui compte les cases et recale les coins. Les deux approches ne diffèrent donc que par la localisation.
Licence ultralytics : AGPL-3.0 (dépendance optionnelle `--extra pose`).

### Métriques (`mine-vision eval-grid`, expérience MLflow `grid-detection`)

- `success_rate` : dimensions exactes **et** IoU > 0,9 (le critère utile pour la suite) ;
- `dims_accuracy`, `mean_iou`, `median_corner_error` (distance moyenne des coins rapportée à la diagonale), `detect_rate`, temps ;
- par type d'image (`screenshot`, `photo`) ; `--known-dims` mesure la localisation seule.

## 2. Classification des cases

| Approche | Fichier | Idée |
|---|---|---|
| `template` | `classify/baseline.py` | corrélation normalisée avec 12 gabarits par classe (centres k-means) |
| `histogram` | `classify/baseline.py` | histogrammes HSV (centre et bord, Hellinger) puis k plus proches voisins |
| `small_cnn` | `classify/models.py` | CNN de ~0,3 M paramètres entraîné from scratch, entrée 32×32 |
| `mobilenet_v3_small` | `classify/models.py` | fine-tuning ImageNet, entrée 64×64 |
| `efficientnet_b0` | `classify/models.py` | fine-tuning ImageNet, entrée 64×64 |

Entraînement (`classify/train.py`) : AdamW + OneCycle, *label smoothing*, tirage pondéré (`sampler`),
augmentations sur GPU, meilleur epoch choisi au macro-F1 de validation, évaluation finale sur test.
La précision mixte fp16 est désactivée par défaut (`--amp` pour l'activer) : sur la machine de développement
(T600, torch 2.16 + CUDA 13.2), le backward fp16 renvoyait des gradients infinis et rien n'apprenait.

### Métriques (expérience MLflow `cell-classification`)

- `accuracy`, `macro_f1`, F1 et rappel par classe, `rare_678_recall` ;
- `board_accuracy` : part des plateaux dont **toutes** les cases sont justes (une seule erreur suffit à fausser le solveur) ;
- `accuracy_screenshot` / `accuracy_photo`, `cells_per_second` ;
- artefacts : matrice de confusion, métriques JSON, modèle, `dvc.lock` (version exacte des données).

## Suivi MLflow

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://127.0.0.1:5000
```

Chaque run enregistre ses paramètres, son empreinte de données (`data_fingerprint`) et `dvc.lock`.
YOLO-pose est suivi automatiquement par ultralytics dans la même base.

## Résultats

Voir `uv run dvc metrics show` après `dvc repro`. Les premiers résultats (données synthétiques uniquement)
sont à compléter avec un test sur des captures réelles dès qu'elles sont annotées.

---
<sub>Généré avec une IA</sub>
