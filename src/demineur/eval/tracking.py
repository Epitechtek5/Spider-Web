"""Intégration optionnelle MLflow pour comparer les approches de P1 et historiser les runs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .decision_metrics import DecisionEvaluationReport
from .vision_metrics import VisionEvaluationReport


def flatten_vision_metrics(report: VisionEvaluationReport) -> dict[str, float]:
    """Aplatit toutes les métriques vision avec préfixe `capture/`, `photo/`, `all/`."""
    flat: dict[str, float] = {}
    for src, sub in report.by_source.items():
        if sub.total_boards == 0:
            continue
        p = f"{src}."
        flat[f"{p}exact_board_rate"] = float(sub.exact_board_rate)
        flat[f"{p}crashes"] = float(sub.crashes)
        flat[f"{p}grid_unshifted_rate"] = float(sub.grid.unshifted_rate)
        flat[f"{p}grid_dim_match_rate"] = float(sub.grid.dimension_match_rate)
        if sub.grid.mean_corner_error_px is not None:
            flat[f"{p}corner_error_mean_px"] = float(sub.grid.mean_corner_error_px)
        if sub.grid.max_corner_error_px is not None:
            flat[f"{p}corner_error_max_px"] = float(sub.grid.max_corner_error_px)
        flat[f"{p}cell_accuracy"] = float(sub.classification.cell_accuracy)
        flat[f"{p}macro_f1"] = float(sub.classification.macro_f1)
        c38 = sub.classification.confusion_3_vs_8
        flat[f"{p}confusion_3_as_8"] = float(c38.get("true_3_pred_8", 0))
        flat[f"{p}confusion_8_as_3"] = float(c38.get("true_8_pred_3", 0))
        flat[f"{p}confusion_3_vs_8_rate"] = float(c38.get("mutual_confusion_rate", 0.0))
        flat[f"{p}latency_mean_ms"] = float(sub.latency.mean_ms)
        flat[f"{p}latency_p50_ms"] = float(sub.latency.p50_ms)
        flat[f"{p}latency_p95_ms"] = float(sub.latency.p95_ms)
    return flat


def flatten_decision_metrics(report: DecisionEvaluationReport) -> dict[str, float]:
    p = f"decision.{report.difficulty}."
    flat: dict[str, float] = {
        f"{p}win_rate": float(report.win_rate),
        f"{p}loss_rate": float(report.loss_rate),
        f"{p}stuck_rate": float(report.stuck_rate),
        f"{p}mean_guesses": float(report.mean_guesses),
        f"{p}total_invalid_moves": float(report.total_invalid_moves),
        f"{p}latency_p50_ms": float(report.latency.p50_ms),
        f"{p}latency_p95_ms": float(report.latency.p95_ms),
    }
    if report.safe_move_precision is not None:
        flat[f"{p}safe_move_precision"] = float(report.safe_move_precision)
    return flat


def log_to_mlflow(
    *,
    experiment_name: str = "demineur-benchmark",
    run_name: str,
    tracking_uri: str | None = None,
    params: dict[str, Any] | None = None,
    vision_report: VisionEvaluationReport | None = None,
    decision_report: DecisionEvaluationReport | None = None,
    artifact_paths: list[str | Path] | None = None,
) -> str:
    """Enregistre métriques, paramètres et rapports dans MLflow et retourne le `run_id`."""
    try:
        import mlflow
    except ImportError as exc:
        raise ImportError(
            "Le package `mlflow` n'est pas installé. Installez-le avec `pip install mlflow` "
            "ou `pip install -e '.[eval]'`."
        ) from exc

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        if params:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        metrics: dict[str, float] = {}
        if vision_report is not None:
            metrics.update(flatten_vision_metrics(vision_report))
        if decision_report is not None:
            metrics.update(flatten_decision_metrics(decision_report))
        if metrics:
            mlflow.log_metrics(metrics)
        for art in artifact_paths or []:
            p = Path(art)
            if p.is_file():
                mlflow.log_artifact(str(p))
        return run.info.run_id
