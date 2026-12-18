from __future__ import annotations

from typing import Protocol

from ..schema import BoardState


class VisionModel(Protocol):
    """Modèle d'analyse : capture d'écran (PNG) -> BoardState."""

    def analyze(self, png: bytes) -> BoardState: ...
