"""Simulateur local : produit le même BoardState que le modèle de vision.

Sert à développer/tester le modèle de décision et à mesurer des taux de victoire
sans dépendre de la vraie page (lente, non reproductible).
"""
from __future__ import annotations

import random

from ..schema import BoardState, Geometry, Moves

# (lignes, colonnes, mines) — niveaux du démineur de Google, À VÉRIFIER sur la vraie page.
PRESETS = {
    "easy": (8, 10, 10),
    "medium": (14, 18, 40),
    "hard": (20, 24, 99),
}


class MinesweeperSim:
    def __init__(self, rows: int, cols: int, mines: int, seed: int | None = None):
        if mines > rows * cols - 9:
            raise ValueError("trop de mines pour garantir un premier clic sûr")
        self.R, self.C, self.M = rows, cols, mines
        self.rng = random.Random(seed)
        self.mines: set[tuple[int, int]] | None = None  # posées au 1er clic
        self.revealed: set[tuple[int, int]] = set()
        self.flags: set[tuple[int, int]] = set()
        self.status = "playing"

    @classmethod
    def from_preset(cls, name: str, seed: int | None = None) -> "MinesweeperSim":
        return cls(*PRESETS[name], seed=seed)

    # ---------------------------------------------------------------- règles
    def _nb(self, r: int, c: int):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < self.R and 0 <= cc < self.C:
                        yield rr, cc

    def _place(self, safe: tuple[int, int]) -> None:
        banned = {safe, *self._nb(*safe)}  # le 1er clic ouvre une zone
        cells = [(r, c) for r in range(self.R) for c in range(self.C) if (r, c) not in banned]
        self.mines = set(self.rng.sample(cells, self.M))

    def _count(self, r: int, c: int) -> int:
        return sum(1 for n in self._nb(r, c) if n in self.mines)

    def reveal(self, r: int, c: int) -> bool:
        """Retourne False si le coup est invalide (hors plateau, déjà révélé, drapeau, partie finie)."""
        if self.status != "playing" or not (0 <= r < self.R and 0 <= c < self.C):
            return False
        if (r, c) in self.revealed or (r, c) in self.flags:
            return False
        if self.mines is None:
            self._place((r, c))
        if (r, c) in self.mines:
            self.status = "lost"
            return True
        stack = [(r, c)]
        while stack:
            cur = stack.pop()
            if cur in self.revealed or cur in self.flags:
                continue
            self.revealed.add(cur)
            if self._count(*cur) == 0:
                stack.extend(self._nb(*cur))
        if len(self.revealed) == self.R * self.C - self.M:
            self.status = "won"
        return True

    def toggle_flag(self, r: int, c: int) -> bool:
        if self.status != "playing" or not (0 <= r < self.R and 0 <= c < self.C):
            return False
        if (r, c) in self.revealed:
            return False
        self.flags ^= {(r, c)}
        return True

    # ------------------------------------------------------------ interface
    def state(self) -> BoardState:
        grid = []
        for r in range(self.R):
            row = []
            for c in range(self.C):
                cell = (r, c)
                if cell in self.revealed:
                    n = self._count(r, c)
                    row.append("." if n == 0 else str(n))
                elif self.status == "lost" and self.mines and cell in self.mines:
                    row.append("*")
                elif cell in self.flags:
                    row.append("F")
                else:
                    row.append("?")
            grid.append("".join(row))
        return BoardState(status=self.status, rows=self.R, cols=self.C, grid=grid,
                          mines_left=self.M - len(self.flags),
                          geometry=Geometry(x0=0, y0=0, cell=32))

    def apply(self, moves: Moves) -> int:
        """Applique les coups dans l'ordre ; retourne le nombre de coups invalides.

        Un coup sur une case déjà ouverte par une cascade du même lot est redondant mais
        inoffensif : il n'est pas compté comme invalide (la case était cachée au début du lot).
        """
        invalid = 0
        revealed_at_start = set(self.revealed)
        for m in moves.moves:
            ok = self.reveal(m.r, m.c) if m.action == "reveal" else self.toggle_flag(m.r, m.c)
            if not ok and not ((m.r, m.c) in self.revealed and (m.r, m.c) not in revealed_at_start):
                invalid += 1
            if self.status != "playing":
                break
        return invalid
