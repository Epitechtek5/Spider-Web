from __future__ import annotations

from typing import Callable, Sequence

from ..schema import BoardState


class MockVision:
    """Faux modèle de vision pour tester la chaîne sans vrai modèle.

    - MockVision([state1, state2, ...]) : renvoie les états dans l'ordre (le dernier est répété).
    - MockVision(callable) : appelle callable(png) à chaque analyse.
    """

    def __init__(self, source: Sequence[BoardState] | Callable[[bytes], BoardState]):
        self._source = source
        self._i = 0

    def analyze(self, png: bytes) -> BoardState:
        if callable(self._source):
            return self._source(png)
        state = self._source[min(self._i, len(self._source) - 1)]
        self._i += 1
        return state
