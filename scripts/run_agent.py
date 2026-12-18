"""Lance l'agent sur la vraie page Google.

Les modèles sont fournis par le groupe, sous forme de classes importables :

    python scripts/run_agent.py --vision monpkg.vision:MaVision --decision monpkg.decision:MaDecision

Une classe est instanciée sans argument.
"""
import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demineur.agent import MinesweeperAgent  # noqa: E402


def load(spec: str):
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--vision", required=True, help="module:Classe du modèle de vision")
    p.add_argument("--decision", required=True, help="module:Classe du modèle de décision")
    p.add_argument("--max-steps", type=int, default=500)
    a = p.parse_args()

    agent = MinesweeperAgent(load(a.vision), load(a.decision), max_steps=a.max_steps)
    print("résultat :", agent.run())


if __name__ == "__main__":
    main()
