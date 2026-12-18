from __future__ import annotations

import random

from ..schema import BoardState, Move, Moves


class RandomDecision:
    """Baseline très faible : révèle une case cachée au hasard. Sert de plancher de comparaison."""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def decide(self, state: BoardState) -> Moves:
        if state.status != "playing":
            return Moves()
        hidden = [(r, c) for r in range(state.rows) for c in range(state.cols)
                  if state.grid[r][c] == "?"]
        if not hidden:
            return Moves()
        r, c = self.rng.choice(hidden)
        return Moves(moves=[Move(action="reveal", r=r, c=c, confidence="guess")])
