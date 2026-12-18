# Dataset

Deux sources de données, au même format d'annotation :

- **réelles** (`data/real/<source>/`) : captures de plusieurs clones et photos d'écran,
  annotées à la main ; elles servent surtout de **test** (c'est ce qu'on veut réussir) ;
- **synthétiques** (`data/synthetic/`) : plateaux générés avec vérité terrain exacte ;
  elles servent à l'**entraînement** et au débogage.

## Format d'annotation

Un JSON à côté de chaque image (`partie12__a.jpg` → `partie12__a.json`) :

```json
{
  "image": "partie12__a.jpg",
  "source": "photos_phone_a",
  "board_id": "photos_phone_a/partie12",
  "kind": "photo",
  "corners": [[412.0, 230.5], [1288.1, 251.0], [1270.4, 902.7], [398.2, 880.0]],
  "rows": 16, "cols": 30,
  "cells": [["closed", "1", "0", "..."], ["..."]],
  "meta": {}
}
```

- `corners` : les 4 coins de la **zone des cases** (sans cadre, compteurs ni bordure), ordre HG, HD, BD, BG.
- `cells` : `rows × cols` classes parmi `closed`, `0`…`8`, `flag`, `mine` ; `null` si seuls les coins sont annotés
  (l'image sert alors uniquement à la détection de grille).
- `board_id` : un état de partie. Plusieurs photos du même écran partagent le même `board_id`.
- Validation automatique au chargement (`BoardAnnotation.load`) : formes, classes connues.

## Collecte des captures réelles

Objectif minimal suggéré : 5 sources ou plus, 30 plateaux ou plus par source, dont au moins 2 sources de photos.

| Source (dossier) | Type | Conseils |
|---|---|---|
| `xp_clone` | captures | clone style Windows XP (biseaux gris, chiffres pixel) |
| `minesweeper_online` | captures | plusieurs skins et niveaux de zoom du site |
| `google` | captures | damier vert/beige, plusieurs tailles |
| `autre_clone_*` | captures | thèmes sombres, tuiles arrondies, mobile |
| `photos_<téléphone>` | photos | écran photographié : angles variés, reflets, distance, moiré |

Diversité à couvrir : début / milieu / fin de partie, partie perdue (mines visibles), drapeaux,
tailles (9×9 à 30×24), zooms, et **plateaux avec des 6, 7 et 8** (rares : en chercher activement,
par exemple en fin de partie perdue sur une grille dense).

Photos : `<plateau>__<vue>.jpg` (2 à 4 vues par plateau). Captures : `.png`. N'utilisez les captures que
dans le cadre du projet, sans les redistribuer.

## Annotation

```bash
uv run mine-vision annotate data/real/xp_clone                                 # coins + dimensions + cases
uv run mine-vision annotate data/real/photos_a --classifier models/small_cnn.pt  # cases pré-remplies
```

1. **Coins** : proposés par le détecteur OpenCV, à corriger à la souris (glisser) ; `j/k` lignes −/+,
   `h/l` colonnes −/+, `g` recompte depuis les coins, `t` capture/photo, `Entrée` pour passer aux cases.
2. **Cases** : pinceau `0`-`8`, `c` fermée, `f` drapeau, `m` mine ; clic ou glisser pour peindre ;
   les cases peu sûres (modèle) sont en orange ; `s` sauvegarde.

Avec un classifieur déjà entraîné sur le synthétique, l'annotation se limite surtout à corriger les cases orange.

## Données synthétiques

`mine-vision generate` (`src/mine_vision/synth/`) :

1. **État de partie valide** (`board.py`) : mines aléatoires (densité 10 à 24 %), clics avec propagation des zéros,
   phases début / milieu / fin / perdue / gagnée, drapeaux justes et quelques faux.
   Les chiffres sont toujours cohérents avec les mines.
2. **Rendu** (`themes.py`) : familles de styles génériques (biseaux gris, damier, mode sombre, tuiles arrondies)
   avec couleurs, tailles, polices et épaisseurs tirées au hasard pour chaque plateau (*domain randomization*).
3. **Scène** (`scene.py`) : fenêtre, en-tête (compteurs), fond de bureau, zoom de l'écran.
4. **Photo** (`augment.py`), pour `photo_frac` des plateaux, en plusieurs vues : voir ci-dessous.

La vérité terrain (coins, dimensions, classes) est exacte par construction.

## Augmentations propres aux photos

`simulate_photo` transforme une capture en photo d'écran ; chaque transformation géométrique est appliquée
aussi aux coins :

- **perspective** et rotation (homographie aléatoire), bordure d'écran, arrière-plan de pièce ;
- **moiré** : vrai repliement de spectre (sous-pixels RVB de l'écran rééchantillonnés par la perspective)
  et/ou motif d'interférence superposé ;
- **reflets** : taches spéculaires et reflet flou d'une scène ;
- **luminosité** : exposition, gamma, balance des blancs, vignettage ;
- flou (mise au point, bougé), bruit capteur, compression JPEG.

Au niveau des cases (entraînement, sur GPU) : petite transformation affine (simule les erreurs de coins),
contraste, gamma, basse résolution, flou, bruit. Aucun retournement (les chiffres ne sont pas symétriques).

## Équilibrage (7 et 8 rares)

Trois leviers cumulés :

1. **à la génération** : `rare_boost` place des grappes de 6 à 8 mines autour d'une case révélée ;
2. **à l'extraction** (train) : au plus `max_per_class` cases par classe et par image ; toutes les cases rares sont gardées ;
3. **à l'entraînement** : tirage pondéré (`sampler: sqrt` → poids ∝ 1/√fréquence, ou `inverse`).

Val et test gardent toutes les cases (distribution réelle) ; on suit le rappel moyen des classes 6, 7 et 8 (`rare_678_recall`).

## Split sans fuite

`mine-vision split` (`dataset/split.py`) découpe **par groupe**, jamais par case ni par image :

- `--group board` (par défaut) : toutes les images d'un même `board_id` vont dans le même split ;
- `--group source` : des sources entières sont mises de côté, pour mesurer la généralisation à un clone ou un téléphone inconnu ;
- `--holdout-sources a,b` : force des sources en test (par exemple une source réelle jamais vue).

L'affectation est un hash stable de la clé de groupe : ajouter des données ne déplace pas les groupes existants,
donc les versions successives du dataset restent comparables. Un contrôle vérifie qu'aucun `board_id` n'est dans deux splits.

## Versionnage (DVC)

- `data/real` est suivi par `dvc add` ; `data/synthetic`, `data/splits.json`, `data/cells` et `models/`
  sont des sorties du pipeline `dvc.yaml`, recalculées et mises en cache par DVC.
- `dvc.lock` (versionné dans git) fige les hash exacts de chaque donnée et de chaque modèle ;
  chaque run MLflow enregistre ce fichier et une empreinte des données d'entraînement.

À faire une fois par l'équipe : choisir un stockage partagé.

```bash
uv run dvc remote add -d storage <url>   # ssh://…, s3://…, gdrive://<id>, ou un dossier partagé
uv run dvc push                          # envoie données et modèles
uv run dvc pull                          # pour les autres membres
```

Après une session d'annotation : `uv run dvc add data/real && git add data/real.dvc && uv run dvc push`.

---
<sub>Généré avec une IA</sub>
