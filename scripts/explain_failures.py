"""Génère automatiquement des cartes d'explicabilité sur les cas d'échec de classification.

Supporte tout modèle `VisionModel` sur un golden set : identifie les cases mal classées
(en priorisant les confusions `3 ↔ 8`), calcule une carte d'occlusion par défaut (ou SHAP /
Grad-CAM si un classifieur dédié est branché), exporte les planches PNG et un rapport
Markdown `explanations.md`.

Exemple :
    python scripts/explain_failures.py \
        --vision demineur.eval:SyntheticReferenceVision \
        --manifest data/golden/manifest.json \
        --out-dir reports/explanations
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demineur.eval.explainability import (  # noqa: E402
    compute_occlusion_sensitivity,
    save_explanation_panel,
)
from demineur.eval.golden_set import load_manifest, resolve_sample_image  # noqa: E402
from demineur.eval.vision_metrics import evaluate_vision  # noqa: E402


def _load_class(spec: str):
    mod, _, name = spec.partition(":")
    return getattr(importlib.import_module(mod), name)


def _crop_cell_rgb(img_path: Path, x0: float, y0: float, cell: float, r: int, c: int) -> np.ndarray:
    x1 = max(0, int(round(x0 + c * cell)))
    y1 = max(0, int(round(y0 + r * cell)))
    x2 = int(round(x0 + (c + 1) * cell))
    y2 = int(round(y0 + (r + 1) * cell))
    with Image.open(img_path) as im:
        crop = im.convert("RGB").crop((x1, y1, min(im.width, x2), min(im.height, y2)))
    return np.asarray(crop)


def _make_board_patch_predictor(
    vision,
    base_img_bgr: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    row: int,
    col: int,
):
    """Construit `predict_proba(patch_rgb) -> dict[str, float]` pour tout VisionModel."""
    if hasattr(vision, "_classify_cell"):
        # Chemin rapide si le modèle expose un classifieur de case (ex: P1 / ref)
        def _fast_predict(patch_rgb: np.ndarray) -> dict[str, float]:
            patch_bgr = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2BGR)
            pred = vision._classify_cell(patch_bgr)
            return {pred: 1.0}

        return _fast_predict

    def _board_predict(patch_rgb: np.ndarray) -> dict[str, float]:
        patched = base_img_bgr.copy()
        patch_bgr = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2BGR)
        ph, pw = y2 - y1, x2 - x1
        patched[y1:y2, x1:x2] = cv2.resize(patch_bgr, (pw, ph))
        ok, buf = cv2.imencode(".png", patched)
        if not ok:
            return {}
        st = vision.analyze(buf.tobytes())
        if row < st.rows and col < st.cols:
            return {st.grid[row][col]: 1.0}
        return {}

    return _board_predict


def explain_model_failures(
    vision,
    manifest_path: str | Path,
    out_dir: str | Path,
    *,
    model_name: str | None = None,
    max_cases: int = 12,
    patch_size: int = 6,
    stride: int = 3,
) -> Path:
    """Explique les cas d'échec d'un modèle de vision et retourne le chemin de `explanations.md`."""
    manifest = load_manifest(manifest_path)
    report = evaluate_vision(vision, manifest, manifest_path, model_name=model_name)
    samples_by_id = {s.id: s for s in manifest.samples}

    cls_failures = [fc for fc in report.failure_cases if fc.kind == "cell_misclassification"]
    # Priorité absolue aux confusions 3 <-> 8
    cls_failures.sort(
        key=lambda fc: (
            0
            if (fc.expected == "3" and fc.predicted == "8")
            or (fc.expected == "8" and fc.predicted == "3")
            else 1,
            fc.source,
            fc.sample_id,
        )
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Explicabilité des cas d'échec — `{report.model_name}`",
        "",
        "Méthode : carte de sensibilité par occlusion (compatible tout `VisionModel`). "
        "Pour un CNN PyTorch P1, utilisez `demineur.eval.compute_gradcam`.",
        "",
    ]

    if not cls_failures:
        lines.append("_Aucune erreur de classification détectée sur ce golden set._")
        md_path = out / "explanations.md"
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return md_path

    for idx, fc in enumerate(cls_failures[:max_cases]):
        sample = samples_by_id[fc.sample_id]
        gt = sample.ground_truth
        if gt.geometry is None or fc.row is None or fc.col is None or fc.predicted is None:
            continue
        img_path = resolve_sample_image(manifest_path, sample)
        g = gt.geometry
        crop_rgb = _crop_cell_rgb(img_path, g.x0, g.y0, g.cell, fc.row, fc.col)
        base_bgr = cv2.imread(str(img_path))
        if base_bgr is None:
            continue
        x1 = max(0, int(round(g.x0 + fc.col * g.cell)))
        y1 = max(0, int(round(g.y0 + fc.row * g.cell)))
        x2 = min(base_bgr.shape[1], int(round(g.x0 + (fc.col + 1) * g.cell)))
        y2 = min(base_bgr.shape[0], int(round(g.y0 + (fc.row + 1) * g.cell)))

        predict_fn = _make_board_patch_predictor(
            vision, base_bgr, x1, y1, x2, y2, fc.row, fc.col
        )
        hm = compute_occlusion_sensitivity(
            predict_fn,
            crop_rgb,
            target_class=fc.predicted,
            patch_size=patch_size,
            stride=stride,
        )
        panel_name = f"panel_{idx:02d}_{fc.sample_id}_r{fc.row}_c{fc.col}.png"
        title = f"{fc.source} | GT={fc.expected} Pred={fc.predicted}"
        save_explanation_panel(crop_rgb, hm, out / panel_name, title=title)
        lines.append(
            f"## {idx + 1}. `{fc.sample_id}` ({fc.source}) — case ({fc.row}, {fc.col}) : "
            f"attendu `{fc.expected}`, prédit `{fc.predicted}`"
        )
        lines.append("")
        lines.append(f"![{title}]({panel_name})")
        lines.append("")

    md_path = out / "explanations.md"
    md_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return md_path


def main() -> None:
    p = argparse.ArgumentParser(description="Génère les planches d'explicabilité des cas d'échec.")
    p.add_argument("--vision", required=True, help="module:Classe du modèle de vision")
    p.add_argument("--manifest", default="data/golden/manifest.json")
    p.add_argument("--out-dir", default="reports/explanations")
    p.add_argument("--max-cases", type=int, default=12)
    a = p.parse_args()

    model = _load_class(a.vision)()
    md_path = explain_model_failures(
        model,
        a.manifest,
        a.out_dir,
        model_name=a.vision,
        max_cases=a.max_cases,
    )
    print(f"Rapport d'explicabilité généré : {md_path}")


if __name__ == "__main__":
    main()
