"""Contrôle de non-régression (Quality Gate) pour bloquer tout modèle qui dégrade les métriques."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .decision_metrics import DecisionEvaluationReport
from .vision_metrics import VisionEvaluationReport


@dataclass
class GateCheck:
    scope: str          # ex: "vision.capture", "vision.photo", "vision.all", "decision.easy"
    metric: str         # ex: "exact_board_rate", "mean_corner_error_px", "safe_move_precision"
    direction: str      # "min" (higher is better) | "max" (lower is better)
    threshold: float
    actual: float | None
    passed: bool
    message: str


@dataclass
class RegressionReport:
    passed: bool
    checks: list[GateCheck] = field(default_factory=list)

    def failed_checks(self) -> list[GateCheck]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total_checks": len(self.checks),
            "failed_count": len(self.failed_checks()),
            "checks": [asdict(c) for c in self.checks],
        }


def load_baselines(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _extract_vision_metric(
    report: VisionEvaluationReport, source: str, metric: str
) -> float | None:
    sub = report.by_source.get(source)
    if sub is None or sub.total_boards == 0:
        return None
    mapping: dict[str, float | None] = {
        "exact_board_rate": sub.exact_board_rate,
        "crashes": float(sub.crashes),
        "unshifted_rate": sub.grid.unshifted_rate,
        "dimension_match_rate": sub.grid.dimension_match_rate,
        "mean_corner_error_px": sub.grid.mean_corner_error_px,
        "max_corner_error_px": sub.grid.max_corner_error_px,
        "cell_accuracy": sub.classification.cell_accuracy,
        "macro_f1": sub.classification.macro_f1,
        "confusion_3_vs_8_rate": float(
            sub.classification.confusion_3_vs_8.get("mutual_confusion_rate", 0.0)
        ),
        "latency_p95_ms": sub.latency.p95_ms,
        "latency_mean_ms": sub.latency.mean_ms,
    }
    if metric not in mapping:
        raise KeyError(f"Métrique vision inconnue dans les baselines : {metric!r}")
    return mapping[metric]


def _extract_decision_metric(report: DecisionEvaluationReport, metric: str) -> float | None:
    mapping: dict[str, float | None] = {
        "win_rate": report.win_rate,
        "stuck_rate": report.stuck_rate,
        "safe_move_precision": report.safe_move_precision,
        "certain_reveal_precision": report.certain_reveal_precision,
        "certain_flag_precision": report.certain_flag_precision,
        "total_invalid_moves": float(report.total_invalid_moves),
        "latency_p95_ms": report.latency.p95_ms,
    }
    if metric not in mapping:
        raise KeyError(f"Métrique décision inconnue dans les baselines : {metric!r}")
    return mapping[metric]


def _eval_rule(
    scope: str,
    metric: str,
    rule: dict[str, Any],
    actual: float | None,
) -> GateCheck:
    direction = rule["direction"]
    threshold = float(rule["threshold"])
    tol = float(rule.get("tolerance", 0.0))

    if actual is None:
        allow_missing = bool(rule.get("allow_missing", False))
        return GateCheck(
            scope=scope,
            metric=metric,
            direction=direction,
            threshold=threshold,
            actual=None,
            passed=allow_missing,
            message="métrique absente (tolérée)" if allow_missing else "métrique absente (échec)",
        )

    if direction == "min":
        effective = threshold - tol
        ok = actual >= effective
        op = ">="
    elif direction == "max":
        effective = threshold + tol
        ok = actual <= effective
        op = "<="
    else:
        raise ValueError(f"direction invalide : {direction!r} (attendu 'min' ou 'max')")

    msg = f"{actual:.4f} {op} {effective:.4f}" + ("" if ok else " [RÉGRESSION]")
    return GateCheck(
        scope=scope,
        metric=metric,
        direction=direction,
        threshold=threshold,
        actual=actual,
        passed=ok,
        message=msg,
    )


def check_vision_regression(
    report: VisionEvaluationReport,
    baselines: dict[str, Any],
) -> RegressionReport:
    """Vérifie les seuils de non-régression vision (`capture`, `photo`, `all`)."""
    checks: list[GateCheck] = []
    vision_rules: dict[str, dict[str, Any]] = baselines.get("vision", {})
    for source, metrics_rules in vision_rules.items():
        for metric, rule in metrics_rules.items():
            actual = _extract_vision_metric(report, source, metric)
            checks.append(_eval_rule(f"vision.{source}", metric, rule, actual))
    return RegressionReport(passed=all(c.passed for c in checks), checks=checks)


def check_decision_regression(
    report: DecisionEvaluationReport,
    baselines: dict[str, Any],
) -> RegressionReport:
    """Vérifie les seuils de non-régression décision pour une difficulté donnée."""
    checks: list[GateCheck] = []
    dec_rules = baselines.get("decision", {}).get(report.difficulty, {})
    for metric, rule in dec_rules.items():
        actual = _extract_decision_metric(report, metric)
        checks.append(_eval_rule(f"decision.{report.difficulty}", metric, rule, actual))
    return RegressionReport(passed=all(c.passed for c in checks), checks=checks)
