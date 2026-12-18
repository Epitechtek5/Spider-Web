from __future__ import annotations

from ..decision.base import DecisionModel
from .minesweeper import MinesweeperSim


def play(decision: DecisionModel, difficulty: str = "easy", seed: int = 0,
         max_steps: int = 2000) -> dict:
    """Joue une partie complète sur le simulateur et renvoie les statistiques."""
    sim = MinesweeperSim.from_preset(difficulty, seed=seed)
    steps = guesses = invalid = 0
    result = "max_steps"
    for steps in range(1, max_steps + 1):
        state = sim.state()
        moves = decision.decide(state)
        if not moves.moves:
            result = "stuck"
            break
        guesses += sum(1 for m in moves.moves if m.confidence == "guess")
        invalid += sim.apply(moves)
        if sim.status != "playing":
            result = sim.status
            break
    return {"seed": seed, "result": result, "steps": steps, "guesses": guesses, "invalid": invalid}
