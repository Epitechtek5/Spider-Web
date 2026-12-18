"""Benchmark d'un modèle de décision sur le simulateur local.

    python scripts/benchmark.py --decision demineur.decision:RandomDecision --games 50
    python scripts/benchmark.py --decision mon_module:MaDecision --difficulty medium --games 200

Le modèle est une classe instanciable sans argument, avec une méthode decide(BoardState) -> Moves.
"""
import argparse
import importlib
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demineur.sim import play  # noqa: E402


def load(spec: str):
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard"])
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--seed", type=int, default=0, help="seed de la 1re partie")
    p.add_argument("--decision", default="demineur.decision:RandomDecision",
                   help="module:Classe du modèle de décision")
    a = p.parse_args()

    cls = load(a.decision)
    results = [play(cls(), a.difficulty, seed=a.seed + i) for i in range(a.games)]

    wins = sum(r["result"] == "won" for r in results)
    stuck = sum(r["result"] in ("stuck", "max_steps") for r in results)
    print(f"{a.decision} | {a.difficulty} | {a.games} parties")
    print(f"victoires : {wins}/{a.games} ({100 * wins / a.games:.1f} %)")
    print(f"bloquées  : {stuck}")
    print(f"devinettes/partie (moy.) : {statistics.mean(r['guesses'] for r in results):.2f}")
    print(f"coups invalides (total)  : {sum(r['invalid'] for r in results)}")


if __name__ == "__main__":
    main()
