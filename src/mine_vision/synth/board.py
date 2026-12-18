"""Random but *valid* minesweeper game states (the ground truth of synthetic data)."""

from __future__ import annotations

from collections import deque

import numpy as np

# (rows, cols) sizes commonly found in clones; mixed with fully random sizes.
COMMON_SIZES = [(9, 9), (16, 16), (16, 30), (8, 10), (14, 18), (20, 24), (8, 8), (24, 30)]

NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def neighbour_counts(mines: np.ndarray) -> np.ndarray:
    p = np.pad(mines.astype(np.int8), 1)
    h, w = mines.shape
    return sum(p[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w] for dr, dc in NEIGHBOURS).astype(np.int8)


def flood_reveal(revealed: np.ndarray, counts: np.ndarray, mines: np.ndarray, r: int, c: int) -> None:
    """Standard click: reveal (r, c), and expand through zero cells."""
    h, w = mines.shape
    q = deque([(r, c)])
    while q:
        r, c = q.popleft()
        if revealed[r, c] or mines[r, c]:
            continue
        revealed[r, c] = True
        if counts[r, c] == 0:
            for dr, dc in NEIGHBOURS:
                rr, cc = r + dr, c + dc
                if 0 <= rr < h and 0 <= cc < w and not revealed[rr, cc]:
                    q.append((rr, cc))


def random_size(rng: np.random.Generator) -> tuple[int, int]:
    if rng.random() < 0.5:
        rows, cols = COMMON_SIZES[rng.integers(len(COMMON_SIZES))]
    else:
        rows, cols = int(rng.integers(5, 25)), int(rng.integers(5, 33))
    if rng.random() < 0.2:  # some clones transpose the expert board
        rows, cols = cols, rows
    return rows, cols


def plant_rare_clusters(mines: np.ndarray, rng: np.random.Generator, n: int) -> list[tuple[int, int]]:
    """Surround ``n`` interior cells with 6-8 mines so 6/7/8 values appear (they are rare otherwise)."""
    h, w = mines.shape
    centers = []
    if h < 3 or w < 3:
        return centers
    for _ in range(n):
        r, c = int(rng.integers(1, h - 1)), int(rng.integers(1, w - 1))
        k = int(rng.choice([6, 7, 8], p=[0.25, 0.35, 0.4]))
        idx = rng.permutation(8)[:k]
        mines[r, c] = False
        for i, (dr, dc) in enumerate(NEIGHBOURS):
            mines[r + dr, c + dc] = i in idx
        centers.append((r, c))
    return centers


def random_game_state(
    rows: int, cols: int, rng: np.random.Generator, rare_boost: float = 0.0
) -> list[list[str]]:
    """Return a rows x cols grid of class names consistent with minesweeper rules.

    Covers several game phases (start, middle, end, lost, won) and contains
    correct and wrong flags, so every class appears with plausible context.
    """
    density = rng.uniform(0.10, 0.24)
    mines = rng.random((rows, cols)) < density
    rare_centers: list[tuple[int, int]] = []
    if rng.random() < rare_boost:
        rare_centers = plant_rare_clusters(mines, rng, int(rng.integers(1, 4)))
    if mines.all():
        mines[0, 0] = False
    counts = neighbour_counts(mines)

    phase = rng.choice(["start", "mid", "late", "lost", "won"], p=[0.12, 0.43, 0.25, 0.12, 0.08])
    revealed = np.zeros_like(mines)
    safe = np.argwhere(~mines)
    target = {"start": 0.0, "mid": rng.uniform(0.15, 0.6), "late": rng.uniform(0.6, 0.97),
              "lost": rng.uniform(0.05, 0.8), "won": 1.0}[phase]
    if phase != "start":
        for r, c in safe[rng.permutation(len(safe))]:
            if revealed.sum() >= target * len(safe):
                break
            flood_reveal(revealed, counts, mines, int(r), int(c))
    for r, c in rare_centers:
        if rng.random() < 0.9:
            revealed[r, c] = True

    # Flags: mostly on mines bordering revealed cells, plus a few wrong ones.
    border = neighbour_counts(revealed) > 0
    p_flag = rng.uniform(0.0, 0.9)
    flags = mines & border & (rng.random(mines.shape) < p_flag)
    flags |= mines & (rng.random(mines.shape) < 0.03)
    flags |= ~mines & ~revealed & (rng.random(mines.shape) < rng.uniform(0, 0.02))
    if phase == "won":
        flags = mines.copy() if rng.random() < 0.7 else flags & mines

    labels = np.full((rows, cols), "closed", dtype=object)
    labels[revealed] = counts[revealed].astype(str)
    labels[flags & ~revealed] = "flag"
    if phase == "lost":
        labels[mines & ~flags] = "mine"
        if rng.random() < 0.5:  # game over screens show every mine
            labels[mines] = "mine"
    return labels.tolist()
