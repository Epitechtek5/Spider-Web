"""Tests de non-régression : un nouveau modèle ne passe pas s'il dégrade les métriques."""
from __future__ import annotations

import importlib
import os
from pathlib import Path

from demineur.decision.mock import RandomDecision
from demineur.eval.decision_metrics import evaluate_decision
from demineur.eval.golden_set import load_manifest, verify_golden_set
from demineur.eval.regression import (
    check_decision_regression,
    check_vision_regression,
    load_baselines,
)
from demineur.eval.synthetic import SyntheticReferenceVision
from demineur.eval.vision_metrics import evaluate_vision
from demineur.schema import BoardState, Geometry

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_MANIFEST = ROOT / "data" / "golden" / "manifest.json"
BASELINES_PATH = ROOT / "eval" / "baselines.json"


def _get_vision_under_test():
    spec = os.environ.get("DEMINEUR_VISION_CLASS")
    if spec:
        module, _, name = spec.partition(":")
        return getattr(importlib.import_module(module), name)()
    return SyntheticReferenceVision()


def test_golden_set_is_frozen_and_not_leaked_in_captures():
    report = verify_golden_set(GOLDEN_MANIFEST, train_dirs=[ROOT / "data" / "captures"])
    assert report.ok, f"Intégrité du golden set compromise : {report.model_dump()}"
    assert report.total_samples >= 4
    manifest = load_manifest(GOLDEN_MANIFEST)
    assert manifest.frozen is True
    assert len(manifest.by_source("capture")) > 0
    assert len(manifest.by_source("photo")) > 0


def test_vision_model_passes_non_regression_gate():
    manifest = load_manifest(GOLDEN_MANIFEST)
    baselines = load_baselines(BASELINES_PATH)
    rep = evaluate_vision(_get_vision_under_test(), manifest, GOLDEN_MANIFEST)
    gate = check_vision_regression(rep, baselines)
    assert gate.passed, f"Régression vision détectée : {[c.message for c in gate.failed_checks()]}"


def test_decision_model_passes_non_regression_gate():
    baselines = load_baselines(BASELINES_PATH)
    rep = evaluate_decision(
        RandomDecision, model_name="RandomDecision", difficulty="easy", games=20
    )
    gate = check_decision_regression(rep, baselines)
    failed = [c.message for c in gate.failed_checks()]
    assert gate.passed, f"Régression décision détectée : {failed}"


def test_regression_gate_blocks_degraded_3_vs_8_or_shifted_model():
    """Preuve négative : un modèle qui dégrade 3 vs 8 ou décale la grille est bloqué par le gate."""

    class DegradedVision:
        def __init__(self) -> None:
            self._inner = SyntheticReferenceVision()

        def analyze(self, png: bytes) -> BoardState:
            st = self._inner.analyze(png)
            # Introduit une confusion systématique 3 -> 8 et un décalage de +15 px
            bad_grid = [row.replace("3", "8") for row in st.grid]
            bad_geom = (
                Geometry(x0=st.geometry.x0 + 15.0, y0=st.geometry.y0 + 15.0, cell=st.geometry.cell)
                if st.geometry
                else None
            )
            return BoardState(
                status=st.status,
                rows=st.rows,
                cols=st.cols,
                grid=bad_grid,
                mines_left=st.mines_left,
                geometry=bad_geom,
            )

    manifest = load_manifest(GOLDEN_MANIFEST)
    baselines = load_baselines(BASELINES_PATH)
    rep = evaluate_vision(DegradedVision(), manifest, GOLDEN_MANIFEST, model_name="degraded")
    gate = check_vision_regression(rep, baselines)

    assert not gate.passed
    failed_metrics = {(c.scope, c.metric) for c in gate.failed_checks()}
    assert ("vision.capture", "confusion_3_vs_8_rate") in failed_metrics
    assert ("vision.capture", "mean_corner_error_px") in failed_metrics
    assert ("vision.capture", "unshifted_rate") in failed_metrics
