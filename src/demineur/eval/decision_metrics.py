"""Métriques de décision & bout en bout sur le simulateur.

Mesure notamment le **% de coups « sûrs » réellement sûrs** en comparant chaque Move avec
`confidence == "certain"` à la vérité terrain des mines de `MinesweeperSim`.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable

from ..decision.base import DecisionModel
from ..sim.minesweeper import MinesweeperSim
from .vision_metrics import LatencyMetrics, compute_latency_metrics


@dataclass
class GameMetrics:
    seed: int
    result: str
    steps: int
    guesses: int
    invalid_moves: int
    certain_moves: int
    certain_moves_truly_safe: int
    certain_reveals: int
    certain_reveals_safe: int
    certain_flags: int
    certain_flags_correct: int


@dataclass
class DecisionEvaluationReport:
    model_name: str
    difficulty: str
    games: int
    win_rate: float
    loss_rate: float
    stuck_rate: float
    mean_steps: float
    mean_guesses: float
    total_invalid_moves: int
    certain_moves_total: int
    certain_moves_truly_safe: int
    safe_move_precision: float | None  # % de coups "certain" réellement sûrs
    certain_reveal_precision: float | None
    certain_flag_precision: float | None
    latency: LatencyMetrics

    def to_dict(self) -> dict:
        return asdict(self)


def play_evaluated(
    decision: DecisionModel,
    difficulty: str = "easy",
    seed: int = 0,
    max_steps: int = 2000,
) -> tuple[GameMetrics, list[float]]:
    """Joue une partie complète sur `MinesweeperSim` en vérifiant chaque coup « sûr »."""
    sim = MinesweeperSim.from_preset(difficulty, seed=seed)
    steps = guesses = invalid = 0
    certain_total = certain_safe = 0
    certain_reveals = certain_reveals_safe = 0
    certain_flags = certain_flags_correct = 0
    latencies_ms: list[float] = []
    result = "max_steps"

    for steps in range(1, max_steps + 1):
        state = sim.state()
        t0 = time.perf_counter()
        moves = decision.decide(state)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if not moves.moves:
            result = "stuck"
            break

        guesses += sum(1 for m in moves.moves if m.confidence == "guess")

        # Évaluation coup par coup pour vérifier les coups "certain" contre sim.mines
        revealed_at_start = set(sim.revealed)
        for m in moves.moves:
            in_bounds = 0 <= m.r < sim.R and 0 <= m.c < sim.C
            cell = (m.r, m.c)

            # Le premier clic est toujours sûr (mines posées après le 1er reveal)
            if m.confidence == "certain":
                certain_total += 1
                if m.action == "reveal":
                    certain_reveals += 1
                    is_safe = in_bounds and (sim.mines is None or cell not in sim.mines)
                    if is_safe:
                        certain_safe += 1
                        certain_reveals_safe += 1
                else:  # flag
                    certain_flags += 1
                    is_correct = in_bounds and sim.mines is not None and cell in sim.mines
                    if is_correct:
                        certain_safe += 1
                        certain_flags_correct += 1

            ok = sim.reveal(m.r, m.c) if m.action == "reveal" else sim.toggle_flag(m.r, m.c)
            if not ok and not (cell in sim.revealed and cell not in revealed_at_start):
                invalid += 1
            if sim.status != "playing":
                break

        if sim.status != "playing":
            result = sim.status
            break

    metrics = GameMetrics(
        seed=seed,
        result=result,
        steps=steps,
        guesses=guesses,
        invalid_moves=invalid,
        certain_moves=certain_total,
        certain_moves_truly_safe=certain_safe,
        certain_reveals=certain_reveals,
        certain_reveals_safe=certain_reveals_safe,
        certain_flags=certain_flags,
        certain_flags_correct=certain_flags_correct,
    )
    return metrics, latencies_ms


def evaluate_decision(
    decision_factory: Callable[[], DecisionModel],
    *,
    model_name: str,
    difficulty: str = "easy",
    games: int = 100,
    seed: int = 0,
    max_steps: int = 2000,
) -> DecisionEvaluationReport:
    """Évalue un modèle de décision sur N parties du simulateur."""
    all_games: list[GameMetrics] = []
    all_latencies: list[float] = []

    for i in range(games):
        gm, lats = play_evaluated(
            decision_factory(),
            difficulty=difficulty,
            seed=seed + i,
            max_steps=max_steps,
        )
        all_games.append(gm)
        all_latencies.extend(lats)

    n = len(all_games)
    wins = sum(g.result == "won" for g in all_games)
    losses = sum(g.result == "lost" for g in all_games)
    stuck = sum(g.result in ("stuck", "max_steps") for g in all_games)

    c_tot = sum(g.certain_moves for g in all_games)
    c_safe = sum(g.certain_moves_truly_safe for g in all_games)
    cr_tot = sum(g.certain_reveals for g in all_games)
    cr_safe = sum(g.certain_reveals_safe for g in all_games)
    cf_tot = sum(g.certain_flags for g in all_games)
    cf_ok = sum(g.certain_flags_correct for g in all_games)

    return DecisionEvaluationReport(
        model_name=model_name,
        difficulty=difficulty,
        games=n,
        win_rate=(wins / n) if n else 0.0,
        loss_rate=(losses / n) if n else 0.0,
        stuck_rate=(stuck / n) if n else 0.0,
        mean_steps=(sum(g.steps for g in all_games) / n) if n else 0.0,
        mean_guesses=(sum(g.guesses for g in all_games) / n) if n else 0.0,
        total_invalid_moves=sum(g.invalid_moves for g in all_games),
        certain_moves_total=c_tot,
        certain_moves_truly_safe=c_safe,
        safe_move_precision=(c_safe / c_tot) if c_tot > 0 else None,
        certain_reveal_precision=(cr_safe / cr_tot) if cr_tot > 0 else None,
        certain_flag_precision=(cf_ok / cf_tot) if cf_tot > 0 else None,
        latency=compute_latency_metrics(all_latencies),
    )
