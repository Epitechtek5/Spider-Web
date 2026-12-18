"""Outil d'annotation et d'ingestion d'images réelles (captures et photos) dans le golden set.

Deux modes :
1. Mode fichier texte (rapide, scriptable, sans interface graphique) :
   Créez un fichier `.txt` à côté de l'image avec en-têtes optionnels puis la grille :

       # En-têtes optionnels (clé=valeur)
       status=playing
       difficulty=easy
       mines_left=8
       geometry=120,210,34
       # ou pour une photo en perspective (4 coins TL;TR;BR;BL) :
       # corners=118,205;462,212;455,488;112,480
       tags=contains_3_and_8,real
       ---
       ....1???
       ....1F??
       ....123?

   Puis exécutez :
       python scripts/annotate_golden.py \
         --image path/to/photo.jpg \
         --annotation path/to/photo.txt \
         --id photo_real_01 \
         --source photo \
         --manifest data/golden/manifest.json \
         --train-dir data/captures

2. Mode interactif OpenCV (clic des 4 coins TL, TR, BR, BL + pré-remplissage vision optionnel) :
       python scripts/annotate_golden.py \
         --interactive \
         --image path/to/capture.png \
         --id capture_real_01 \
         --source capture
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demineur.eval.golden_set import (  # noqa: E402
    Point2D,
    add_sample_to_manifest,
    geometry_to_corners,
)
from demineur.schema import BoardState, Geometry  # noqa: E402


def parse_annotation_text(text: str) -> dict:
    """Parse un fichier texte d'annotation simple (métadonnées optionnelles + grille)."""
    meta: dict[str, str] = {}
    grid_lines: list[str] = []
    in_grid = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line == "---":
            in_grid = True
            continue
        if not in_grid and "=" in line:
            k, _, v = line.partition("=")
            meta[k.strip().lower()] = v.strip()
        else:
            in_grid = True
            grid_lines.append(line)

    if not grid_lines:
        raise ValueError("Aucune ligne de grille trouvée dans le fichier d'annotation")

    rows = len(grid_lines)
    cols = len(grid_lines[0])
    geometry: Geometry | None = None
    corners: list[Point2D] | None = None

    if "geometry" in meta:
        parts = [float(x.strip()) for x in meta["geometry"].split(",")]
        if len(parts) != 3:
            raise ValueError("geometry doit être au format 'x0,y0,cell'")
        geometry = Geometry(x0=parts[0], y0=parts[1], cell=parts[2])

    if "corners" in meta:
        pts: list[Point2D] = []
        for pair in meta["corners"].split(";"):
            xs, _, ys = pair.strip().partition(",")
            pts.append((float(xs), float(ys)))
        if len(pts) != 4:
            raise ValueError("corners doit contenir 4 points 'x,y' séparés par ';'")
        corners = pts

    mines_left = int(meta["mines_left"]) if "mines_left" in meta else None
    status = meta.get("status", "playing")
    difficulty = meta.get("difficulty", "easy")
    tags = [t.strip() for t in meta.get("tags", "").split(",") if t.strip()]

    state = BoardState(
        status=status,
        rows=rows,
        cols=cols,
        grid=grid_lines,
        mines_left=mines_left,
        geometry=geometry,
    )
    if corners is None:
        corners = geometry_to_corners(state)

    return {
        "ground_truth": state,
        "corners": corners,
        "difficulty": difficulty,
        "tags": tags,
    }


def _click_four_corners(image_path: Path) -> list[Point2D]:
    import cv2

    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Impossible de lire l'image : {image_path}")

    clicked: list[Point2D] = []
    labels = ["TL (haut-gauche)", "TR (haut-droit)", "BR (bas-droit)", "BL (bas-gauche)"]
    preview = img.copy()

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
            clicked.append((float(x), float(y)))
            cv2.circle(preview, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(
                preview,
                labels[len(clicked) - 1][:2],
                (x + 6, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )
            cv2.imshow("Cliquez les 4 coins : TL, TR, BR, BL (q=valider)", preview)

    win = "Cliquez les 4 coins : TL, TR, BR, BL (q=valider)"
    cv2.imshow(win, preview)
    cv2.setMouseCallback(win, on_mouse)
    print(
        "Cliquez les 4 coins du plateau (TL, TR, BR, BL) puis appuyez sur une touche."
    )
    while len(clicked) < 4:
        key = cv2.waitKey(50) & 0xFF
        if key in (27, ord("q")):
            break
    cv2.destroyAllWindows()
    if len(clicked) != 4:
        raise RuntimeError(f"Annotation annulée ({len(clicked)}/4 coins cliqués)")
    return clicked


def _load_vision(spec: str):
    mod, _, name = spec.partition(":")
    return getattr(importlib.import_module(mod), name)()


def main() -> None:
    p = argparse.ArgumentParser(description="Annoter et figer une image réelle dans le golden set.")
    p.add_argument("--image", required=True, help="Chemin vers l'image (PNG/JPG)")
    p.add_argument("--id", required=True, help="Identifiant unique (ex: photo_real_01)")
    p.add_argument("--source", required=True, choices=["capture", "photo"])
    p.add_argument("--manifest", default="data/golden/manifest.json")
    p.add_argument("--annotation", help="Fichier texte d'annotation (mode batch)")
    p.add_argument("--interactive", action="store_true", help="Mode interactif OpenCV + terminal")
    p.add_argument("--vision", help="Optionnel en mode interactif : pré-remplit la grille")
    p.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard", "custom"])
    p.add_argument("--train-dir", action="append", default=["data/captures"])
    a = p.parse_args()

    img_path = Path(a.image)
    if a.annotation:
        parsed = parse_annotation_text(Path(a.annotation).read_text(encoding="utf-8"))
        sample = add_sample_to_manifest(
            a.manifest,
            img_path,
            sample_id=a.id,
            source=a.source,
            ground_truth=parsed["ground_truth"],
            difficulty=parsed["difficulty"],
            corners=parsed["corners"],
            tags=parsed["tags"],
            train_dirs=a.train_dir,
        )
        print(
            f"Échantillon ajouté et figé : {sample.id} "
            f"({sample.image_path}, sha256={sample.sha256[:12]}...)"
        )
        return

    if a.interactive:
        corners = _click_four_corners(img_path)
        suggested_grid: list[str] = []
        if a.vision:
            pred = _load_vision(a.vision).analyze(img_path.read_bytes())
            suggested_grid = pred.grid
            print("Grille pré-détectée (Entrée pour garder, ou tapez la ligne corrigée) :")
            for i, line in enumerate(suggested_grid):
                print(f"  {i:02d}: {line}")

        print("Saisissez la grille ligne par ligne (ligne vide pour terminer) :")
        grid: list[str] = []
        while True:
            line = input(f"ligne {len(grid):02d}> ").strip()
            if not line:
                if not grid and suggested_grid:
                    grid = suggested_grid
                break
            grid.append(line)

        rows, cols = len(grid), len(grid[0])
        cell_w = (corners[1][0] - corners[0][0]) / cols
        cell_h = (corners[3][1] - corners[0][1]) / rows
        cell_est = (cell_w + cell_h) / 2.0
        state = BoardState(
            status="lost" if "*" in "".join(grid) else "playing",
            rows=rows,
            cols=cols,
            grid=grid,
            geometry=Geometry(x0=corners[0][0], y0=corners[0][1], cell=max(1.0, cell_est)),
        )
        sample = add_sample_to_manifest(
            a.manifest,
            img_path,
            sample_id=a.id,
            source=a.source,
            ground_truth=state,
            difficulty=a.difficulty,
            corners=corners,
            tags=["real"],
            train_dirs=a.train_dir,
        )
        print(f"Échantillon interactif figé : {sample.id} ({sample.image_path})")
        return

    p.error("Spécifiez --annotation <fichier.txt> ou --interactive")


if __name__ == "__main__":
    main()
