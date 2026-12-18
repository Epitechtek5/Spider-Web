"""Tests unitaires du socle de métriques, golden set, explicabilité et reporting."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from demineur.eval.decision_metrics import evaluate_decision, play_evaluated
from demineur.eval.explainability import (
    compute_occlusion_sensitivity,
    render_heatmap_overlay,
    save_explanation_panel,
)
from demineur.eval.golden_set import (
    GoldenManifest,
    GoldenSample,
    save_manifest,
    sha256_bytes,
    verify_golden_set,
)
from demineur.eval.reporting import write_report_bundle
from demineur.eval.synthetic import SyntheticReferenceVision, render_board_image
from demineur.eval.tracking import flatten_decision_metrics, flatten_vision_metrics
from demineur.eval.vision_metrics import (
    compute_classification_metrics,
    compute_corner_errors,
    compute_latency_metrics,
    evaluate_vision,
)
from demineur.schema import BoardState, Geometry, Move, Moves


def test_corner_error_computation():
    gt = [(10.0, 20.0), (110.0, 20.0), (110.0, 120.0), (10.0, 120.0)]
    pred_exact = list(gt)
    assert compute_corner_errors(gt, pred_exact) == (0.0, 0.0)

    # Décalage uniforme de (3, 4) -> distance 5 px par coin
    pred_shifted = [(x + 3.0, y + 4.0) for x, y in gt]
    mean_err, max_err = compute_corner_errors(gt, pred_shifted)
    assert mean_err == pytest.approx(5.0)
    assert max_err == pytest.approx(5.0)


def test_classification_metrics_and_3_vs_8_focus():
    y_true = ["3", "3", "3", "8", "8", "1", "?"]
    y_pred = ["3", "8", "3", "3", "8", "1", "?"]
    cm = compute_classification_metrics(y_true, y_pred)

    assert cm.total_cells == 7
    assert cm.correct_cells == 5
    assert cm.cell_accuracy == pytest.approx(5 / 7)
    assert cm.confusion_3_vs_8["true_3_pred_8"] == 1
    assert cm.confusion_3_vs_8["true_8_pred_3"] == 1
    assert cm.confusion_3_vs_8["support_3"] == 3
    assert cm.confusion_3_vs_8["support_8"] == 2
    assert cm.confusion_3_vs_8["mutual_confusion_rate"] == pytest.approx(2 / 5)
    assert len(cm.top_confusions) == 2


def test_latency_metrics():
    lat = compute_latency_metrics([10.0, 20.0, 30.0, 40.0, 100.0])
    assert lat.count == 5
    assert lat.mean_ms == pytest.approx(40.0)
    assert lat.p50_ms == pytest.approx(30.0)
    assert lat.max_ms == pytest.approx(100.0)


def test_golden_set_integrity_and_train_leakage_detection(tmp_path: Path):
    state = BoardState(rows=2, cols=2, grid=["1?", ".2"], geometry=Geometry(x0=20, y0=20, cell=34))
    png, corners = render_board_image(state, canvas_size=(200, 200), source="capture")

    golden_dir = tmp_path / "golden"
    (golden_dir / "captures").mkdir(parents=True)
    img_file = golden_dir / "captures" / "s0.png"
    img_file.write_bytes(png)

    manifest = GoldenManifest(
        samples=[
            GoldenSample(
                id="s0",
                image_path="captures/s0.png",
                source="capture",
                ground_truth=state,
                corners=corners,
                sha256=sha256_bytes(png),
            )
        ]
    )
    mpath = golden_dir / "manifest.json"
    save_manifest(manifest, mpath)

    # 1. Intégrité OK
    ok_rep = verify_golden_set(mpath)
    assert ok_rep.ok and ok_rep.total_samples == 1

    # 2. Fuite détectée si l'image est copiée dans un dossier train
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    (train_dir / "copy.png").write_bytes(png)
    leak_rep = verify_golden_set(mpath, train_dirs=[train_dir])
    assert not leak_rep.ok
    assert len(leak_rep.leaked_in_train) == 1

    # 3. Modification détectée via SHA-256
    img_file.write_bytes(png + b"tampered")
    tamper_rep = verify_golden_set(mpath)
    assert not tamper_rep.ok
    assert tamper_rep.hash_mismatches == ["s0"]


def test_vision_evaluation_separates_captures_and_photos_and_writes_bundle(tmp_path: Path):
    state = BoardState(
        rows=3,
        cols=4,
        grid=["123?", "F832", "...1"],
        geometry=Geometry(x0=30, y0=30, cell=34),
    )
    samples = []
    for src in ("capture", "photo"):
        png, corners = render_board_image(state, canvas_size=(260, 220), source=src, seed=7)
        rel = f"{src}s/{src}_0.png"
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(png)
        samples.append(
            GoldenSample(
                id=f"{src}_0",
                image_path=rel,
                source=src,
                ground_truth=state,
                corners=corners,
                sha256=sha256_bytes(png),
            )
        )
    mpath = tmp_path / "manifest.json"
    manifest = GoldenManifest(samples=samples)
    save_manifest(manifest, mpath)

    rep = evaluate_vision(
        SyntheticReferenceVision(),
        manifest,
        mpath,
        model_name="ref_v1",
        failure_crops_dir=tmp_path / "crops",
    )
    assert rep.by_source["capture"].total_boards == 1
    assert rep.by_source["photo"].total_boards == 1
    assert rep.by_source["all"].total_boards == 2
    assert rep.by_source["capture"].exact_board_rate == 1.0

    # Tracking dict aplati
    flat = flatten_vision_metrics(rep)
    assert "capture.exact_board_rate" in flat
    assert "photo.exact_board_rate" in flat
    assert "all.confusion_3_vs_8_rate" in flat

    # Export du bundle complet
    out = write_report_bundle(tmp_path / "out", [rep])
    assert out["json"].is_file()
    assert out["markdown"].is_file()
    assert out["html"].is_file()
    assert out["failures"].is_file()
    assert "Captures vs Photos" in out["markdown"].read_text(encoding="utf-8")
    assert "Matrices de confusion" in out["html"].read_text(encoding="utf-8")


def test_safe_move_precision_detects_unsafe_certain_moves():
    class RecklessCertainDecision:
        """Déclare tous ses coups comme 'certain' alors qu'il joue au hasard."""

        def decide(self, state: BoardState) -> Moves:
            for r in range(state.rows):
                for c in range(state.cols):
                    if state.grid[r][c] == "?":
                        return Moves(moves=[Move(action="reveal", r=r, c=c, confidence="certain")])
            return Moves()

    rep = evaluate_decision(
        RecklessCertainDecision,
        model_name="reckless",
        difficulty="easy",
        games=15,
        seed=0,
    )
    assert rep.certain_moves_total > 0
    assert rep.safe_move_precision is not None
    # Un modèle qui clique au hasard en disant "certain" finit par exploser -> précision < 1.0
    assert rep.safe_move_precision < 1.0
    flat = flatten_decision_metrics(rep)
    assert "decision.easy.safe_move_precision" in flat

    gm, lats = play_evaluated(RecklessCertainDecision(), difficulty="easy", seed=0)
    assert gm.steps >= 1 and len(lats) == gm.steps


def test_occlusion_explainability_and_panel_export(tmp_path: Path):
    # Image synthétique 24x24 avec un motif brillant au centre
    img = np.zeros((24, 24, 3), dtype=np.uint8)
    img[8:16, 8:16] = (220, 40, 40)

    def fake_classifier(patch: np.ndarray) -> dict[str, float]:
        # Probabilité de "3" proportionnelle au rouge présent au centre
        score = float(patch[8:16, 8:16, 0].mean() / 255.0)
        return {"3": score, "8": 1.0 - score}

    hm = compute_occlusion_sensitivity(
        fake_classifier, img, target_class="3", patch_size=6, stride=3, baseline_value=0
    )
    assert hm.shape == (24, 24)
    # Le centre doit avoir une attribution strictement supérieure aux coins
    assert hm[12, 12] > hm[0, 0]

    overlay = render_heatmap_overlay(img, hm)
    assert overlay.shape == img.shape and overlay.dtype == np.uint8

    out_png = save_explanation_panel(img, hm, tmp_path / "exp_3_vs_8.png", title="GT=3 Pred=8")
    assert out_png.is_file() and out_png.stat().st_size > 0
