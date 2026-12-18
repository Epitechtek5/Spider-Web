"""Tests de robustesse : flou, rotation, luminosité, grille tronquée."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from demineur.eval.golden_set import load_manifest
from demineur.eval.robustness import (
    DEFAULT_ROBUSTNESS_SCENARIOS,
    apply_blur,
    apply_brightness,
    apply_rotation,
    apply_truncated_grid,
    evaluate_robustness,
)
from demineur.eval.synthetic import SyntheticReferenceVision, render_board_image
from demineur.schema import BoardState, Geometry

GOLDEN_MANIFEST = Path(__file__).resolve().parents[1] / "data" / "golden" / "manifest.json"


def _sample_png() -> bytes:
    state = BoardState(
        rows=4,
        cols=5,
        grid=["123??", "F832?", "...1?", "....?"],
        geometry=Geometry(x0=30, y0=30, cell=34),
    )
    png, _ = render_board_image(state, canvas_size=(300, 240), source="capture")
    return png


def _decode(png: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None
    return img


def test_perturbations_produce_valid_modified_images():
    raw = _sample_png()
    raw_img = _decode(raw)

    blurred = _decode(apply_blur(raw, kernel_size=5))
    assert blurred.shape == raw_img.shape
    assert not np.array_equal(blurred, raw_img)

    rotated = _decode(apply_rotation(raw, angle_deg=4.0))
    assert rotated.shape == raw_img.shape
    assert not np.array_equal(rotated, raw_img)

    darker = _decode(apply_brightness(raw, alpha=0.7, beta=-20))
    brighter = _decode(apply_brightness(raw, alpha=1.2, beta=25))
    assert darker.mean() < raw_img.mean() < brighter.mean()

    for side in ("left", "right", "top", "bottom"):
        trunc = _decode(apply_truncated_grid(raw, crop_fraction=0.25, side=side))
        if side in ("left", "right"):
            assert trunc.shape[1] < raw_img.shape[1]
            assert trunc.shape[0] == raw_img.shape[0]
        else:
            assert trunc.shape[0] < raw_img.shape[0]
            assert trunc.shape[1] == raw_img.shape[1]


def test_truncated_grid_rejects_invalid_args():
    raw = _sample_png()
    with pytest.raises(ValueError):
        apply_truncated_grid(raw, crop_fraction=0.9, side="right")
    with pytest.raises(ValueError):
        apply_truncated_grid(raw, crop_fraction=0.2, side="diagonal")


def test_robustness_suite_runs_cleanly_separated_by_source():
    manifest = load_manifest(GOLDEN_MANIFEST)
    report = evaluate_robustness(
        SyntheticReferenceVision(),
        manifest,
        str(GOLDEN_MANIFEST),
        scenarios=DEFAULT_ROBUSTNESS_SCENARIOS,
    )

    assert set(report.by_source.keys()) == {"capture", "photo", "all"}
    for src in ("capture", "photo", "all"):
        results = report.by_source[src]
        assert len(results) == len(DEFAULT_ROBUSTNESS_SCENARIOS)
        categories = {r.category for r in results}
        assert categories == {"blur", "rotation", "brightness", "truncated_grid"}
        # Aucune perturbation ne doit provoquer d'exception non gérée
        assert all(r.crashes == 0 for r in results)

    # Sous flou léger et luminosité réduite, la précision par case doit rester élevée (>= 90 %)
    capture_by_name = {r.name: r for r in report.by_source["capture"]}
    assert capture_by_name["blur_light_k3"].mean_cell_accuracy >= 0.90
    assert capture_by_name["brightness_dark"].mean_cell_accuracy >= 0.90
    # Une grille réellement tronquée de 30% doit réduire l'exact board rate (< 100%)
    assert capture_by_name["truncated_right_30pct"].exact_board_rate < 1.0
