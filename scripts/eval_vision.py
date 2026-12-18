"""Évaluation et benchmark comparatif des modèles de vision (approches P1).

Exemples :
    # Évaluer le modèle de référence sur le golden set et vérifier les seuils de non-régression
    python scripts/eval_vision.py \
        --vision demineur.eval:SyntheticReferenceVision \
        --manifest data/golden/manifest.json \
        --baselines eval/baselines.json \
        --robustness \
        --out-dir reports/latest

    # Comparer plusieurs approches P1 (avec tracking MLflow optionnel)
    python scripts/eval_vision.py \
        --vision p1.template:TemplateVision \
        --vision p1.cnn:CNNVision \
        --manifest data/golden/manifest.json \
        --out-dir reports/benchmark \
        --mlflow
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demineur.eval.decision_metrics import evaluate_decision  # noqa: E402
from demineur.eval.e2e_metrics import (  # noqa: E402
    benchmark_api_latency,
    evaluate_e2e_pipeline,
    make_http_requester,
)
from demineur.eval.golden_set import (  # noqa: E402
    load_manifest,
    resolve_sample_image,
    verify_golden_set,
)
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
from demineur.eval.tracking import log_to_mlflow  # noqa: E402
from demineur.eval.vision_metrics import evaluate_vision  # noqa: E402


def load_class(spec: str):
    module, _, name = spec.partition(":")
    if not module or not name:
        raise ValueError(f"Format attendu 'module:Classe', reçu {spec!r}")
    return getattr(importlib.import_module(module), name)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Benchmark vision, robustesse et gate de non-régression."
    )
    p.add_argument(
        "--vision",
        action="append",
        required=True,
        help="module:Classe du modèle de vision (répétable pour comparer plusieurs approches P1)",
    )
    p.add_argument(
        "--manifest", default="data/golden/manifest.json", help="Manifeste du golden set"
    )
    p.add_argument("--decision", help="Optionnel : module:Classe du modèle de décision à évaluer")
    p.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard"])
    p.add_argument(
        "--games", type=int, default=50, help="Nombre de parties simulateur si --decision"
    )
    p.add_argument("--baselines", help="Fichier JSON des seuils de non-régression")
    p.add_argument(
        "--compare-to",
        help="Optionnel : `report.json` du champion précédent (non-régression dynamique)",
    )
    p.add_argument("--robustness", action="store_true", help="Lancer les scénarios de robustesse")
    p.add_argument(
        "--e2e",
        action="store_true",
        help="Lancer l'évaluation bout en bout Vision->Décision->Sim (requiert --decision)",
    )
    p.add_argument(
        "--e2e-games", type=int, default=5, help="Parties E2E par source (capture/photo)"
    )
    p.add_argument("--api-url", help="Optionnel : URL d'une API active pour mesurer sa latence")
    p.add_argument("--api-iters", type=int, default=10, help="Requêtes par endpoint API")
    p.add_argument(
        "--save-crops", action="store_true", help="Sauvegarder les crops des cas d'échec"
    )
    p.add_argument("--out-dir", default="reports/eval", help="Dossier de sortie des rapports")
    p.add_argument("--train-dir", action="append", default=["data/captures"])
    p.add_argument("--mlflow", action="store_true", help="Logger les runs dans MLflow")
    p.add_argument("--mlflow-experiment", default="demineur-benchmark")
    p.add_argument("--mlflow-uri", default=None)
    p.add_argument(
        "--github-summary",
        action="store_true",
        help="Écrire le rapport Markdown dans $GITHUB_STEP_SUMMARY s'il est défini",
    )
    a = p.parse_args()

    # 1. Vérifier l'intégrité du golden set figé et l'absence de fuite
    integrity = verify_golden_set(a.manifest, train_dirs=a.train_dir)
    if not integrity.ok:
        print("ERREUR : intégrité du golden set compromise !", file=sys.stderr)
        print(integrity.model_dump_json(indent=2), file=sys.stderr)
        sys.exit(2)

    manifest = load_manifest(a.manifest)
    out_dir = Path(a.out_dir)

    vision_reports = []
    vision_instances = []
    robustness_reports = []
    for spec in a.vision:
        cls = load_class(spec)
        model = cls()
        vision_instances.append((spec, model))
        crops_dir = (out_dir / "failure_crops" / cls.__name__) if a.save_crops else None
        rep = evaluate_vision(
            model,
            manifest,
            a.manifest,
            model_name=spec,
            failure_crops_dir=crops_dir,
        )
        vision_reports.append(rep)
        if a.robustness:
            robustness_reports.append(
                evaluate_robustness(model, manifest, a.manifest, model_name=spec)
            )

    decision_reports = []
    e2e_reports = []
    if a.decision:
        d_cls = load_class(a.decision)
        decision_reports.append(
            evaluate_decision(
                d_cls,
                model_name=a.decision,
                difficulty=a.difficulty,
                games=a.games,
            )
        )
        if a.e2e:
            for spec, model in vision_instances:
                e2e_reports.append(
                    evaluate_e2e_pipeline(
                        model,
                        d_cls,
                        vision_name=spec,
                        decision_name=a.decision,
                        difficulty=a.difficulty,
                        games_per_source=a.e2e_games,
                    )
                )

    api_reports = []
    if a.api_url and manifest.samples:
        first = manifest.samples[0]
        sample_png = resolve_sample_image(a.manifest, first).read_bytes()
        api_reports.append(
            benchmark_api_latency(
                make_http_requester(a.api_url),
                sample_png=sample_png,
                sample_state=first.ground_truth,
                iterations=a.api_iters,
                target=a.api_url,
            )
        )

    # 2. Gate de non-régression (statique et/ou dynamique vs champion précédent)
    regression: RegressionReport | None = None
    checks = []
    if a.baselines:
        baselines = load_baselines(a.baselines)
        v_reg = check_vision_regression(vision_reports[0], baselines)
        checks.extend(v_reg.checks)
        if decision_reports:
            d_reg = check_decision_regression(decision_reports[0], baselines)
            checks.extend(d_reg.checks)
    if a.compare_to:
        champion = load_reference_vision_report(a.compare_to)
        checks.extend(compare_vision_reports(champion, vision_reports[0]).checks)
    if checks:
        regression = RegressionReport(passed=all(c.passed for c in checks), checks=checks)

    # 3. Export JSON + Markdown + HTML + Failure cases
    paths = write_report_bundle(
        out_dir,
        vision_reports,
        decision_reports=decision_reports,
        robustness_reports=robustness_reports,
        e2e_reports=e2e_reports,
        api_reports=api_reports,
        regression=regression,
    )

    md_text = paths["markdown"].read_text(encoding="utf-8")
    print(md_text)
    print(f"Rapports écrits dans : {out_dir}")

    if a.github_summary:
        summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_file:
            with Path(summary_file).open("a", encoding="utf-8") as fh:
                fh.write(md_text + "\n")

    if a.mlflow:
        for idx, rep in enumerate(vision_reports):
            run_id = log_to_mlflow(
                experiment_name=a.mlflow_experiment,
                run_name=rep.model_name,
                tracking_uri=a.mlflow_uri,
                params={"vision_model": rep.model_name, "manifest": a.manifest},
                vision_report=rep,
                decision_report=decision_reports[0] if decision_reports else None,
                e2e_report=e2e_reports[idx] if idx < len(e2e_reports) else None,
                artifact_paths=list(paths.values()),
            )
            print(f"MLflow run enregistré : {run_id}")

    if regression is not None and not regression.passed:
        print("ÉCHEC du gate de non-régression :", file=sys.stderr)
        for fc in regression.failed_checks():
            print(f"  - {fc.scope}.{fc.metric} : {fc.message}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
