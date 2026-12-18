"""Contrat entre les modules : format standard du plateau et des coups.

Ce fichier est LA référence partagée par le modèle de vision (image -> BoardState)
et le modèle de décision (BoardState -> Moves). À modifier uniquement d'un commun accord.

Légende de la grille (un caractère par case) :
    ?   case cachée
    F   drapeau
    .   case révélée sans mine autour (0)
    1-8 case révélée avec N mines autour
    *   mine visible (uniquement en fin de partie perdue)
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

CELL_CHARS = frozenset("?F.12345678*")
Status = Literal["playing", "won", "lost"]


class Geometry(BaseModel):
    """Position du plateau à l'écran, pour convertir (ligne, colonne) en pixels."""

    x0: float  # x du coin haut-gauche de la 1re case
    y0: float  # y du coin haut-gauche de la 1re case
    cell: float = Field(gt=0)  # côté d'une case, en pixels

    def center(self, r: int, c: int) -> tuple[float, float]:
        return self.x0 + (c + 0.5) * self.cell, self.y0 + (r + 0.5) * self.cell


class BoardState(BaseModel):
    status: Status = "playing"
    rows: int = Field(gt=0)
    cols: int = Field(gt=0)
    grid: list[str]
    mines_left: int | None = None  # compteur affiché, None si illisible
    geometry: Geometry | None = None  # requis pour cliquer sur la vraie page

    @model_validator(mode="after")
    def _check_grid(self) -> "BoardState":
        if len(self.grid) != self.rows:
            raise ValueError(f"grid a {len(self.grid)} lignes, attendu {self.rows}")
        for i, line in enumerate(self.grid):
            if len(line) != self.cols:
                raise ValueError(f"ligne {i} : {len(line)} colonnes, attendu {self.cols}")
            bad = set(line) - CELL_CHARS
            if bad:
                raise ValueError(f"ligne {i} : caractères invalides {sorted(bad)}")
        return self

    def cell(self, r: int, c: int) -> str:
        return self.grid[r][c]


class Move(BaseModel):
    action: Literal["reveal", "flag"]
    r: int = Field(ge=0)
    c: int = Field(ge=0)
    confidence: Literal["certain", "guess"] = "certain"
    reason: str | None = None


class Moves(BaseModel):
    moves: list[Move] = Field(default_factory=list)
