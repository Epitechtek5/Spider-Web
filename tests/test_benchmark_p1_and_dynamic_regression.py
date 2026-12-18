"""Tests du benchmark comparatif P1, de la non-régression dynamique, de la perspective et MLflow."""
from __future__ import annotations

import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path

from demineur.eval.golden_set import load_manifest
from demineur.eval.regression import compare_vision_reports, load_reference_vision_report
from demineur.eval.synthetic import (
    ColorOnlyBaselineVision,
    SyntheticReferenceVision,
    render_board_image,
)
from demineur.eval.tracking import export_mlflow_comparison_markdown, log_to_mlflow
from demineur.eval.vision_metrics import evaluate_vision
from demineur.schema import BoardState, Geometry

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_MANIFEST = ROOT / "data" / "golden" / "manifest.json"
BENCH_CONFIG = ROOT / "eval" / "benchmark_config.json"
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_p1 import run_benchmark_from_config  # noqa: E402


def test_dynamic_run_vs_run_regression_passes_and_blocks_degradation(tmp_path: Path):
    manifest = load_manifest(GOLDEN_MANIFEST)
    champion = evaluate_vision(
        SyntheticReferenceVision(), manifest, GOLDEN_MANIFEST, model_name="champion"
    )
    weaker = evaluate_vision(
        ColorOnlyBaselineVision(), manifest, GOLDEN_MANIFEST, model_name="color_only"
    )

    # Sauvegarde au format bundle report.json et rechargement
    bundle_json = tmp_path / "champion_report.json"
    bundle_json.write_text(json.dumps({"vision": [champion.to_dict()]}), encoding="utf-8")
    loaded = load_reference_vision_report(bundle_json)

    # Champion contre lui-même -> PASS
    same_gate = compare_vision_reports(loaded, champion)
    assert same_gate.passed

    # Modèle plus faible (ou dégradé) contre le champion -> FAIL
    degraded_dict = champion.to_dict()
    degraded_dict["by_source"]["photo"]["exact_board_rate"] = 0.25
    degraded_dict["by_source"]["capture"]["grid"]["mean_corner_error_px"] = 12.0
    degraded_dict["by_source"]["all"]["classification"]["confusion_3_vs_8"][
        "mutual_confusion_rate"
    ] = 0.35

    fail_gate = compare_vision_reports(loaded, degraded_dict)
    assert not fail_gate.passed
    failed_keys = {(c.scope, c.metric) for c in fail_gate.failed_checks()}
    assert ("vs_champion.photo", "exact_board_rate") in failed_keys
    assert ("vs_champion.capture", "mean_corner_error_px") in failed_keys
    assert ("vs_champion.all", "confusion_3_vs_8_rate") in failed_keys
    assert weaker.by_source["all"].total_boards == champion.by_source["all"].total_boards


def test_projective_perspective_rendering_projects_four_corners():
    state = BoardState(
        rows=4, cols=5, grid=["123??", "F832?", "...1?", "....?"],
        geometry=Geometry(x0=40, y0=40, cell=34),
    )
    png_flat, corners_flat = render_board_image(
        state, canvas_size=(320, 260), source="photo", seed=5, perspective_strength=0.0
    )
    png_persp, corners_persp = render_board_image(
        state, canvas_size=(320, 260), source="photo", seed=5, perspective_strength=0.06
    )
    assert png_flat != png_persp
    assert len(corners_persp) == 4
    # Au moins un coin doit avoir bougé suite à l'homographie projective
    assert any(
        abs(a[0] - b[0]) > 1.0 or abs(a[1] - b[1]) > 1.0
        for a, b in zip(corners_flat, corners_persp)
    )
    # Déterministe pour un même seed
    _, corners_persp_2 = render_board_image(
        state, canvas_size=(320, 260), source="photo", seed=5, perspective_strength=0.06
    )
    assert corners_persp == corners_persp_2


def test_p1_comparative_benchmark_runner_and_four_svg_charts(tmp_path: Path):
    cfg = json.loads(BENCH_CONFIG.read_text(encoding="utf-8"))
    cfg["decision_games"] = 10
    cfg["e2e_games"] = 2

    out1 = tmp_path / "run1"
    paths1, reg1 = run_benchmark_from_config(cfg, out_dir=out1)
    assert reg1 is not None and reg1.passed
    assert paths1["markdown"].is_file()
    assert paths1["html"].is_file()
    assert paths1["failures_markdown"].is_file()

    md = paths1["markdown"].read_text(encoding="utf-8")
    assert "Synthèse comparative (meilleure approche par source)" in md
    assert "Template+Color (ref)" in md
    assert "ColorOnly (plancher)" in md

    html_doc = paths1["html"].read_text(encoding="utf-8")
    assert html_doc.count("<svg ") == 4
    assert "Erreur moyenne sur les coins (px)" in html_doc
    assert "Confusion 3" in html_doc

    # Deuxième exécution avec comparaison dynamique contre run1 -> PASS
    out2 = tmp_path / "run2"
    _, reg2 = run_benchmark_from_config(cfg, out_dir=out2, compare_to=paths1["json"])
    assert reg2 is not None and reg2.passed


def test_mlflow_logging_and_comparison_table_export_with_mock(monkeypatch, tmp_path: Path):
    logged_runs: list[dict] = []

    class _FakeRunInfo:
        def __init__(self, run_id: str, run_name: str):
            self.run_id = run_id
            self.run_name = run_name

    class _FakeRunData:
        def __init__(self, metrics: dict[str, float]):
            self.metrics = metrics

    class _FakeRun:
        def __init__(self, run_id: str, run_name: str, metrics: dict[str, float]):
            self.info = _FakeRunInfo(run_id, run_name)
            self.data = _FakeRunData(metrics)

    current: dict = {}

    def set_tracking_uri(uri):
        current["uri"] = uri

    def set_experiment(name):
        current["experiment"] = name

    def start_run(run_name=""):
        entry = {
            "id": f"run_{len(logged_runs) + 1}",
            "name": run_name,
            "params": {},
            "metrics": {},
            "artifacts": [],
        }
        logged_runs.append(entry)
        current["active"] = entry
        return nullcontext(_FakeRun(entry["id"], run_name, entry["metrics"]))

    def log_params(params):
        current["active"]["params"].update(params)

    def log_metrics(metrics):
        current["active"]["metrics"].update(metrics)

    def log_artifact(path):
        current["active"]["artifacts"].append(path)

    class _FakeClient:
        def get_experiment_by_name(self, name):
            return types.SimpleNamespace(experiment_id="exp-1", name=name)

        def search_runs(self, _exp_ids, order_by=None):
            return [_FakeRun(r["id"], r["name"], r["metrics"]) for r in logged_runs]

    fake_mlflow = types.ModuleType("mlflow")
    fake_mlflow.set_tracking_uri = set_tracking_uri  # type: ignore[attr-defined]
    fake_mlflow.set_experiment = set_experiment  # type: ignore[attr-defined]
    fake_mlflow.start_run = start_run  # type: ignore[attr-defined]
    fake_mlflow.log_params = log_params  # type: ignore[attr-defined]
    fake_mlflow.log_metrics = log_metrics  # type: ignore[attr-defined]
    fake_mlflow.log_artifact = log_artifact  # type: ignore[attr-defined]
    fake_mlflow.tracking = types.SimpleNamespace(MlflowClient=_FakeClient)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

    manifest = load_manifest(GOLDEN_MANIFEST)
    v_rep = evaluate_vision(
        SyntheticReferenceVision(), manifest, GOLDEN_MANIFEST, model_name="Template+Color"
    )
    dummy_art = tmp_path / "dummy.md"
    dummy_art.write_text("ok", encoding="utf-8")

    rid = log_to_mlflow(
        experiment_name="demineur-p1-benchmark",
        run_name="Template+Color",
        params={"model": "Template+Color"},
        vision_report=v_rep,
        artifact_paths=[dummy_art],
    )
    assert rid == "run_1"
    assert logged_runs[0]["artifacts"] == [str(dummy_art)]
    assert "capture.exact_board_rate" in logged_runs[0]["metrics"]

    table_md = export_mlflow_comparison_markdown("demineur-p1-benchmark")
    assert "Tableau comparatif MLflow" in table_md
    assert "Template+Color" in table_md
