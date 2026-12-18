"""Benchmark d'un modèle de décision sur le simulateur local.

    python scripts/benchmark.py --decision demineur.decision:RandomDecision --games 50
    python scripts/benchmark.py --decision mon_module:MaDecision --difficulty medium --games 200
    python scripts/benchmark.py --decision mon_module:MaDecision --baselines eval/baselines.json

Mesure le taux de victoire, le **% de coups « sûrs » réellement sûrs**, les coups invalides
et la latence d'inférence.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demineur.eval.decision_metrics import evaluate_decision  # noqa: E402
from demineur.eval.regression import check_decision_regression, load_baselines  # noqa: E402


def load(spec: str):
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard"])
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--seed", type=int, default=0, help="seed de la 1re partie")
    p.add_argument(
        "--decision",
        default="demineur.decision:RandomDecision",
        help="module:Classe du modèle de décision",
    )
    p.add_argument("--baselines", help="Optionnel : fichier JSON de non-régression")
    p.add_argument("--out-json", help="Optionnel : chemin pour exporter les métriques en JSON")
    a = p.parse_args()

    cls = load(a.decision)
    rep = evaluate_decision(
        cls,
        model_name=a.decision,
        difficulty=a.difficulty,
        games=a.games,
        seed=a.seed,
    )

    wins = int(round(rep.win_rate * rep.games))
    stuck = int(round(rep.stuck_rate * rep.games))
    print(f"{rep.model_name} | {rep.difficulty} | {rep.games} parties")
    print(f"victoires : {wins}/{rep.games} ({100 * rep.win_rate:.1f} %)")
    print(f"bloquées  : {stuck}")
    print(f"devinettes/partie (moy.) : {rep.mean_guesses:.2f}")
    print(f"coups invalides (total)  : {rep.total_invalid_moves}")
    if rep.safe_move_precision is not None:
        print(
            f"coups « sûrs » réellement sûrs : "
            f"{rep.certain_moves_truly_safe}/{rep.certain_moves_total} "
            f"({100 * rep.safe_move_precision:.2f} %)"
        )
    else:
        print("coups « sûrs » réellement sûrs : N/A (0 coup avec confidence='certain')")
    print(
        f"latence décision : moy {rep.latency.mean_ms:.2f} ms | "
        f"p50 {rep.latency.p50_ms:.2f} ms | p95 {rep.latency.p95_ms:.2f} ms"
    )

    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")

    if a.baselines:
        reg = check_decision_regression(rep, load_baselines(a.baselines))
        if not reg.passed:
            print("ÉCHEC du gate de non-régression décision :", file=sys.stderr)
            for fc in reg.failed_checks():
                print(f"  - {fc.scope}.{fc.metric} : {fc.message}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
