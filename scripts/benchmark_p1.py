"""Benchmark final multi-approches P1 piloté par configuration JSON.

Exécute toutes les approches déclarées dans `eval/benchmark_config.json` sur le golden set
(résultats séparés `capture` vs `photo`), lance les tests de robustesse et l'évaluation
bout en bout, génère le dashboard comparatif HTML + Markdown + cas d'échec, applique le gate
de non-régression (statique + optionnellement dynamique `--compare-to`), et historise dans
MLflow si `--mlflow` est activé.

Exemples :
    python scripts/benchmark_p1.py --config eval/benchmark_config.json --out-dir reports/p1_bench
    python scripts/benchmark_p1.py --config eval/benchmark_config.json --mlflow --github-summary
    python scripts/benchmark_p1.py --compare-to reports/champion/report.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demineur.eval.decision_metrics import evaluate_decision  # noqa: E402
from demineur.eval.e2e_metrics import evaluate_e2e_pipeline  # noqa: E402
from demineur.eval.golden_set import load_manifest, verify_golden_set  # noqa: E402
from demineur.eval.regression import (  # noqa: E402
    RegressionReport,
    check_decision_regression,
    check_vision_regression,
    compare_vision_reports,
    load_baselines,
    load_reference_vision_report,
)
from demineur.eval.reporting import write_report_bundle  # noqa: E402
from demineur.eval.robustness import evaluate_robustness  # noqa: E402
from demineur.eval.tracking import (  # noqa: E402
    export_mlflow_comparison_markdown,
    log_to_mlflow,
)
from demineur.eval.vision_metrics import evaluate_vision  # noqa: E402


def _load_class(spec: str):
    mod, _, name = spec.partition(":")
    if not mod or not name:
        raise ValueError(f"Format attendu 'module:Classe', reçu {spec!r}")
    return getattr(importlib.import_module(mod), name)


def run_benchmark_from_config(
    config: dict[str, Any],
    *,
    out_dir: str | Path,
    compare_to: str | Path | None = None,
    use_mlflow: bool = False,
    mlflow_uri: str | None = None,
) -> tuple[dict[str, Path], RegressionReport | None]:
    """Exécute le benchmark complet et retourne `(paths_bundle, regression_report)`."""
    manifest_path = config["manifest"]
    train_dirs = config.get("train_dirs", ["data/captures"])
    integrity = verify_golden_set(manifest_path, train_dirs=train_dirs)
    if not integrity.ok:
        raise RuntimeError(f"Intégrité du golden set compromise : {integrity.model_dump()}")

    manifest = load_manifest(manifest_path)
    out = Path(out_dir)
    approaches = [a for a in config.get("approaches", []) if a.get("enabled", True)]
    if not approaches:
        raise ValueError("Aucune approche activée dans la configuration de benchmark")

    vision_reports = []
    robustness_reports = []
    e2e_reports = []
    primary_idx = 0

    decision_spec = config.get("decision")
    decision_cls = _load_class(decision_spec) if decision_spec else None

    for idx, entry in enumerate(approaches):
        name = entry.get("name") or entry["class"]
        if entry.get("primary"):
            primary_idx = idx
        cls = _load_class(entry["class"])
        model = cls()
        crops_dir = (out / "failure_crops" / cls.__name__) if config.get("save_crops") else None

        v_rep = evaluate_vision(
            model,
            manifest,
            manifest_path,
            model_name=name,
            failure_crops_dir=crops_dir,
        )
        vision_reports.append(v_rep)

        if config.get("robustness"):
            robustness_reports.append(
                evaluate_robustness(model, manifest, manifest_path, model_name=name)
            )
        if config.get("e2e") and decision_cls is not None:
            e2e_reports.append(
                evaluate_e2e_pipeline(
                    model,
                    decision_cls,
                    vision_name=name,
                    decision_name=decision_spec,
                    difficulty=config.get("difficulty", "easy"),
                    games_per_source=int(config.get("e2e_games", 3)),
                )
            )

    decision_reports = []
    if decision_cls is not None:
        decision_reports.append(
            evaluate_decision(
                decision_cls,
                model_name=decision_spec,
                difficulty=config.get("difficulty", "easy"),
                games=int(config.get("decision_games", 30)),
            )
        )

    # Gate de non-régression sur l'approche principale (statique + dynamique optionnel)
    checks = []
    baselines_path = config.get("baselines")
    if baselines_path:
        baselines = load_baselines(baselines_path)
        checks.extend(check_vision_regression(vision_reports[primary_idx], baselines).checks)
        if decision_reports:
            checks.extend(check_decision_regression(decision_reports[0], baselines).checks)
    if compare_to:
        champion = load_reference_vision_report(compare_to)
        checks.extend(compare_vision_reports(champion, vision_reports[primary_idx]).checks)

    regression = (
        RegressionReport(passed=all(c.passed for c in checks), checks=checks) if checks else None
    )

    paths = write_report_bundle(
        out,
        vision_reports,
        decision_reports=decision_reports,
        robustness_reports=robustness_reports,
        e2e_reports=e2e_reports,
        regression=regression,
    )

    if use_mlflow:
        exp_name = config.get("mlflow_experiment", "demineur-p1-benchmark")
        for idx, rep in enumerate(vision_reports):
            log_to_mlflow(
                experiment_name=exp_name,
                run_name=rep.model_name,
                tracking_uri=mlflow_uri,
                params={"approach": rep.model_name, "manifest": manifest_path},
                vision_report=rep,
                decision_report=decision_reports[0] if decision_reports else None,
                e2e_report=e2e_reports[idx] if idx < len(e2e_reports) else None,
                artifact_paths=list(paths.values()),
            )
        mlflow_md = export_mlflow_comparison_markdown(exp_name, tracking_uri=mlflow_uri)
        mlflow_md_path = out / "mlflow_table.md"
        mlflow_md_path.write_text(mlflow_md, encoding="utf-8")
        paths["mlflow_table"] = mlflow_md_path

    return paths, regression


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark comparatif final des approches P1.")
    p.add_argument("--config", default="eval/benchmark_config.json", help="Fichier JSON de config")
    p.add_argument("--out-dir", default="reports/p1_benchmark", help="Répertoire de sortie")
    p.add_argument(
        "--compare-to",
        help="Optionnel : `report.json` du modèle champion pour non-régression dynamique",
    )
    p.add_argument("--mlflow", action="store_true", help="Historiser tous les runs dans MLflow")
    p.add_argument("--mlflow-uri", default=None)
    p.add_argument(
        "--github-summary",
        action="store_true",
        help="Ajoute le rapport Markdown dans $GITHUB_STEP_SUMMARY",
    )
    a = p.parse_args()

    config = json.loads(Path(a.config).read_text(encoding="utf-8"))
    paths, regression = run_benchmark_from_config(
        config,
        out_dir=a.out_dir,
        compare_to=a.compare_to,
        use_mlflow=a.mlflow,
        mlflow_uri=a.mlflow_uri,
    )
    md_text = paths["markdown"].read_text(encoding="utf-8")
    print(md_text)
    print(f"Rapports comparatifs P1 écrits dans : {a.out_dir}")

    if a.github_summary:
        summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_file:
            with Path(summary_file).open("a", encoding="utf-8") as fh:
                fh.write(md_text + "\n")

    if regression is not None and not regression.passed:
        print("ÉCHEC du gate de non-régression :", file=sys.stderr)
        for fc in regression.failed_checks():
            print(f"  - {fc.scope}.{fc.metric} : {fc.message}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
