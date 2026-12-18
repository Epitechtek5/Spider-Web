"""Tests unitaires pour le solveur (décision) et la fusion de prédictions.

Fournit une suite de cas canoniques de démineur (patterns évidents et contraintes couplées)
exécutée par défaut sur un solveur logique de référence, et branchable sur n'importe quel
`DecisionModel` de l'équipe via la variable d'environnement `DEMINEUR_DECISION_CLASS`
(ex: `DEMINEUR_DECISION_CLASS=mon_module:MonSolveur pytest tests/test_solver_and_fusion.py`).
"""
from __future__ import annotations

import importlib
import os
from collections import Counter

import pytest

from demineur.eval.decision_metrics import evaluate_decision
from demineur.schema import BoardState, Move, Moves


# ---------------------------------------------------------------------------
# Helpers de référence (solveur logique minimal + fusion multi-observations)
# ---------------------------------------------------------------------------
class ReferenceLogicalSolver:
    """Solveur logique déterministe minimal (règles 1er ordre + réduction de sous-ensembles).

    Sert à valider les invariants des tests unitaires tant que le solveur complet de P2
    n'est pas encore branché.
    """

    @staticmethod
    def _neighbors(rows: int, cols: int, r: int, c: int):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < rows and 0 <= cc < cols:
                        yield rr, cc

    def decide(self, state: BoardState) -> Moves:
        if state.status != "playing":
            return Moves()

        constraints: list[tuple[frozenset[tuple[int, int]], int]] = []
        to_flag: set[tuple[int, int]] = set()
        to_reveal: set[tuple[int, int]] = set()

        for r in range(state.rows):
            for c in range(state.cols):
                ch = state.grid[r][c]
                if ch not in "12345678":
                    continue
                target = int(ch)
                nbs = list(self._neighbors(state.rows, state.cols, r, c))
                flags = sum(1 for nr, nc in nbs if state.grid[nr][nc] == "F")
                hidden = frozenset((nr, nc) for nr, nc in nbs if state.grid[nr][nc] == "?")
                rem = target - flags
                if not hidden:
                    continue
                if rem == 0:
                    to_reveal.update(hidden)
                elif rem == len(hidden):
                    to_flag.update(hidden)
                elif 0 < rem < len(hidden):
                    constraints.append((hidden, rem))

        # Réduction par sous-ensembles + propagation des drapeaux déduits (ex: pattern 1-2-1)
        changed = True
        while changed:
            changed = False
            for s1, m1 in constraints:
                for s2, m2 in constraints:
                    if s1 < s2:
                        diff = s2 - s1
                        dm = m2 - m1
                        if dm == 0 and not diff.issubset(to_reveal):
                            to_reveal.update(diff)
                            changed = True
                        elif dm == len(diff) and not diff.issubset(to_flag):
                            to_flag.update(diff)
                            changed = True
            for s, m in constraints:
                flagged_in_s = s & to_flag
                remaining_cells = s - to_flag - to_reveal
                rem_mines = m - len(flagged_in_s)
                if remaining_cells:
                    if rem_mines == 0:
                        to_reveal.update(remaining_cells)
                        changed = True
                    elif rem_mines == len(remaining_cells):
                        to_flag.update(remaining_cells)
                        changed = True

        moves: list[Move] = [
            Move(action="flag", r=r, c=c, confidence="certain", reason="contraintes exactes")
            for r, c in sorted(to_flag)
        ] + [
            Move(action="reveal", r=r, c=c, confidence="certain", reason="contraintes exactes")
            for r, c in sorted(to_reveal - to_flag)
        ]
        if moves:
            return Moves(moves=moves)

        # Fallback devinette au centre ou première case cachée
        cr, cc = state.rows // 2, state.cols // 2
        if state.grid[cr][cc] == "?":
            return Moves(moves=[Move(action="reveal", r=cr, c=cc, confidence="guess")])
        for r in range(state.rows):
            for c in range(state.cols):
                if state.grid[r][c] == "?":
                    return Moves(moves=[Move(action="reveal", r=r, c=c, confidence="guess")])
        return Moves()


def fuse_board_predictions(predictions: list[BoardState]) -> BoardState:
    """Fusionne plusieurs `BoardState` (multi-frames ou ensemble) par vote majoritaire."""
    if not predictions:
        raise ValueError("predictions ne peut pas être vide")
    shapes = Counter((p.rows, p.cols) for p in predictions)
    target_rows, target_cols = shapes.most_common(1)[0][0]
    aligned = [p for p in predictions if (p.rows, p.cols) == (target_rows, target_cols)]

    fused_grid: list[str] = []
    for r in range(target_rows):
        row_chars = []
        for c in range(target_cols):
            votes = Counter(p.grid[r][c] for p in aligned)
            row_chars.append(votes.most_common(1)[0][0])
        fused_grid.append("".join(row_chars))

    status_votes = Counter(p.status for p in aligned)
    mines_vals = [p.mines_left for p in aligned if p.mines_left is not None]
    mines_left = Counter(mines_vals).most_common(1)[0][0] if mines_vals else None
    geometry = next((p.geometry for p in aligned if p.geometry is not None), None)

    return BoardState(
        status=status_votes.most_common(1)[0][0],
        rows=target_rows,
        cols=target_cols,
        grid=fused_grid,
        mines_left=mines_left,
        geometry=geometry,
    )


def _get_solver():
    spec = os.environ.get("DEMINEUR_DECISION_CLASS")
    if spec:
        module, _, name = spec.partition(":")
        return getattr(importlib.import_module(module), name)()
    return ReferenceLogicalSolver()


# ---------------------------------------------------------------------------
# Tests unitaires du solveur
# ---------------------------------------------------------------------------
def test_solver_flags_obvious_single_mine():
    # Le '1' en (1,1) n'a qu'une seule case cachée voisine : (0,0) -> drapeau sûr
    state = BoardState(
        rows=3,
        cols=3,
        grid=[
            "?1.",
            "11.",
            "...",
        ],
    )
    moves = _get_solver().decide(state)
    flags = {(m.r, m.c) for m in moves.moves if m.action == "flag" and m.confidence == "certain"}
    assert (0, 0) in flags


def test_solver_reveals_safe_cells_when_number_satisfied():
    # Le '1' en (1,1) a déjà un drapeau en (0,0) -> (0,1) et (1,0) sont sûres à révéler
    state = BoardState(
        rows=3,
        cols=3,
        grid=[
            "F?.",
            "?1.",
            "...",
        ],
    )
    moves = _get_solver().decide(state)
    reveals = {
        (m.r, m.c) for m in moves.moves if m.action == "reveal" and m.confidence == "certain"
    }
    assert (0, 1) in reveals and (1, 0) in reveals


def test_solver_handles_coupled_1_2_1_pattern():
    # Pattern classique 1-2-1 le long d'un bord :
    #   ? ? ? ? ?
    #   . 1 2 1 .
    # Les mines sont forcément au-dessus des deux '1' : (0,1) et (0,3) ; (0,2) est sûr.
    state = BoardState(
        rows=3,
        cols=5,
        grid=[
            ".???.",
            ".121.",
            ".....",
        ],
    )
    moves = _get_solver().decide(state)
    actions = {(m.action, m.r, m.c, m.confidence) for m in moves.moves}
    assert ("flag", 0, 1, "certain") in actions
    assert ("flag", 0, 3, "certain") in actions
    assert ("reveal", 0, 2, "certain") in actions


def test_solver_returns_empty_when_game_over():
    won = BoardState(status="won", rows=2, cols=2, grid=["11", ".."])
    lost = BoardState(status="lost", rows=2, cols=2, grid=["*1", "11"])
    solver = _get_solver()
    assert solver.decide(won).moves == []
    assert solver.decide(lost).moves == []


def test_solver_certain_moves_are_100_percent_truly_safe_on_simulator():
    rep = evaluate_decision(
        _get_solver,
        model_name=type(_get_solver()).__name__,
        difficulty="easy",
        games=25,
        seed=42,
    )
    assert rep.total_invalid_moves == 0
    assert rep.certain_moves_total > 0
    assert rep.safe_move_precision == pytest.approx(1.0)
    assert rep.win_rate > 0.3


# ---------------------------------------------------------------------------
# Tests unitaires de la fusion
# ---------------------------------------------------------------------------
def test_fusion_majority_vote_fixes_isolated_3_vs_8_error():
    gt = ["123.", "F832"]
    pred_ok_1 = BoardState(rows=2, cols=4, grid=gt, mines_left=3)
    pred_ok_2 = BoardState(rows=2, cols=4, grid=gt, mines_left=3)
    # 3e observation qui confond '3' -> '8' et '8' -> '3'
    pred_noisy = BoardState(rows=2, cols=4, grid=["128.", "F332"], mines_left=4)

    fused = fuse_board_predictions([pred_ok_1, pred_noisy, pred_ok_2])
    assert fused.grid == gt
    assert fused.mines_left == 3


def test_fusion_ignores_outlier_grid_dimension():
    p1 = BoardState(rows=2, cols=2, grid=["1?", ".1"])
    p2 = BoardState(rows=2, cols=2, grid=["1?", ".1"])
    outlier = BoardState(rows=3, cols=2, grid=["??", "??", "??"])
    fused = fuse_board_predictions([p1, outlier, p2])
    assert (fused.rows, fused.cols) == (2, 2)
    assert fused.grid == ["1?", ".1"]


def test_fusion_empty_raises():
    with pytest.raises(ValueError):
        fuse_board_predictions([])
