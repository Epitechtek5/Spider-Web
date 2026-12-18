from __future__ import annotations

from typing import Protocol

from ..schema import BoardState, Moves


class DecisionModel(Protocol):
    """Modèle de décision : BoardState -> liste de coups."""

    def decide(self, state: BoardState) -> Moves: ...
