"""Construction et vérification du jeu de test figé (« golden set »).

Exemples :
    # Générer un golden set synthétique initial (captures + photos, toutes classes dont 3 et 8)
    python scripts/build_golden_set.py --generate-synthetic --out data/golden

    # Vérifier l'intégrité (SHA-256) et l'absence de fuite dans data/captures (train)
    python scripts/build_golden_set.py --verify data/golden/manifest.json --train-dir data/captures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demineur.eval.golden_set import (  # noqa: E402
    GoldenManifest,
    GoldenSample,
    save_manifest,
    sha256_bytes,
    verify_golden_set,
)
from demineur.eval.synthetic import render_board_image  # noqa: E402
from demineur.schema import BoardState, Geometry  # noqa: E402

# Plateaux de référence couvrant toutes les classes (? F . 1-8 *) dont 3 et 8
SYNTHETIC_BOARDS: list[tuple[str, str, list[str], list[str]]] = [
    (
        "early_game",
        "easy",
        [
            "....1???",
            "....1F??",
            "....12??",
            ".....11?",
            ".....1F?",
            "......11",
        ],
        ["early", "flags"],
    ),
    (
        "digits_3_and_8",
        "easy",
        [
            "FFF.123?",
            "F8F.234?",
            "FFF.345?",
            "123.567?",
            "1F2..8F?",
            "111..23?",
        ],
        ["contains_3_and_8", "all_digits", "flags"],
    ),
    (
        "high_density",
        "easy",
        [
            "??F3F???",
            "?23832??",
            ".1F3F1..",
            ".12321..",
            "..1F1...",
            "..111...",
        ],
        ["contains_3_and_8", "dense"],
    ),
    (
        "lost_with_mines",
        "easy",
        [
            "1*21....",
            "23*1....",
            "F831....",
            "2F2.....",
            "111..1*1",
            ".....111",
        ],
        ["contains_3_and_8", "endgame", "lost"],
    ),
]


def generate_synthetic_golden_set(out_dir: Path) -> Path:
    """Crée un golden set figé séparé en `captures/` et `photos/` avec manifeste SHA-256."""
    samples: list[GoldenSample] = []
    for source in ("capture", "photo"):
        subdir = "captures" if source == "capture" else "photos"
        (out_dir / subdir).mkdir(parents=True, exist_ok=True)

        for idx, (slug, diff, grid, tags) in enumerate(SYNTHETIC_BOARDS):
            rows, cols = len(grid), len(grid[0])
            x0 = 40 + (idx % 2) * 14
            y0 = 36 + (idx // 2) * 12
            status = "lost" if "*" in "".join(grid) else "playing"
            state = BoardState(
                status=status,
                rows=rows,
                cols=cols,
                grid=grid,
                geometry=Geometry(x0=float(x0), y0=float(y0), cell=34.0),
            )
            png, corners = render_board_image(
                state,
                canvas_size=(400, 320),
                source=source,
                seed=100 + idx,
            )
            rel_path = f"{subdir}/{source}_{idx:02d}_{slug}.png"
            (out_dir / rel_path).write_bytes(png)
            samples.append(
                GoldenSample(
                    id=f"{source}_{idx:02d}_{slug}",
                    image_path=rel_path,
                    source=source,
                    difficulty=diff,
                    ground_truth=state,
                    corners=corners,
                    sha256=sha256_bytes(png),
                    tags=[*tags, "synthetic"],
                )
            )

    manifest = GoldenManifest(
        version="1.0-synthetic",
        frozen=True,
        description=(
            "Golden set figé initial (captures + photos synthétiques, couvrant toutes les classes "
            "dont 3 vs 8). À compléter/remplacer par les vraies captures et photos annotées."
        ),
        samples=samples,
    )
    manifest_path = out_dir / "manifest.json"
    save_manifest(manifest, manifest_path)
    return manifest_path


def main() -> None:
    p = argparse.ArgumentParser(description="Gestion et vérification du golden set figé.")
    p.add_argument(
        "--generate-synthetic", action="store_true", help="Génère un golden set synthétique"
    )
    p.add_argument("--out", default="data/golden", help="Répertoire de sortie du golden set")
    p.add_argument("--verify", help="Chemin vers manifest.json à vérifier")
    p.add_argument(
        "--train-dir",
        action="append",
        default=[],
        help="Dossier d'entraînement à scanner pour détecter une fuite (répétable)",
    )
    a = p.parse_args()

    if a.generate_synthetic:
        mpath = generate_synthetic_golden_set(Path(a.out))
        print(f"Golden set généré : {mpath}")
        report = verify_golden_set(mpath, train_dirs=a.train_dir)
        print(f"Vérification : ok={report.ok} ({report.total_samples} échantillons)")
        sys.exit(0 if report.ok else 1)

    if a.verify:
        report = verify_golden_set(a.verify, train_dirs=a.train_dir)
        print(report.model_dump_json(indent=2))
        sys.exit(0 if report.ok else 1)

    p.print_help()
    sys.exit(2)


if __name__ == "__main__":
    main()
