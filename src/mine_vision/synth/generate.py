"""Synthetic dataset generator: images + exact ground truth (corners, dims, cells)."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ..augment import screenshot_degrade, simulate_photo
from ..io_utils import write_rgb
from ..schema import BoardAnnotation
from .board import random_game_state, random_size
from .scene import compose_screenshot, compose_window
from .themes import render_board, sample_theme


@dataclass
class SynthConfig:
    n_boards: int = 1000
    photo_frac: float = 0.5  # share of boards rendered as photos of a screen
    views_per_photo_board: int = 2  # photos of the same board (same board_id → same split)
    keep_screenshot_of_photo_board: float = 0.3
    rare_boost: float = 0.35  # probability to plant 6/7/8 clusters in a board
    seed: int = 0
    min_cell_px: int = 12
    max_cell_px: int = 40
    max_board_px: int = 1200


def make_sample(i: int, cfg: SynthConfig, rng: np.random.Generator | None = None):
    """Build one board. Returns a list of (image, BoardAnnotation-without-image-name, suffix)."""
    rng = rng or np.random.default_rng([cfg.seed, i])
    rows, cols = random_size(rng)
    cells = random_game_state(rows, cols, rng, rare_boost=cfg.rare_boost)
    theme = sample_theme(rng)
    s = int(rng.integers(cfg.min_cell_px, cfg.max_cell_px + 1))
    s = max(cfg.min_cell_px, min(s, cfg.max_board_px // max(rows, cols)))
    board = render_board(cells, theme, s, rng)
    window, offset = compose_window(board, theme, s, rng)
    shot, corners = compose_screenshot(window, offset, board.size, rng)

    board_id = f"synth/{i:06d}"
    source = f"synth_{theme.name}"
    out = []

    def ann(kind, c, view):
        return BoardAnnotation(image="", source=source, board_id=board_id, kind=kind,
                               corners=np.round(c, 2).tolist(), rows=rows, cols=cols, cells=cells,
                               meta={"synthetic": True, "theme": theme.name, "cell_px": s, "view": view})

    if rng.random() < cfg.photo_frac:
        for v in range(cfg.views_per_photo_board):
            photo, pc = simulate_photo(shot, corners, rng)
            out.append((photo, ann("photo", pc, v), f"p{v}.jpg"))
        if rng.random() < cfg.keep_screenshot_of_photo_board:
            out.append((screenshot_degrade(shot, rng), ann("screenshot", corners, "screen"), "s.png"))
    else:
        out.append((screenshot_degrade(shot, rng), ann("screenshot", corners, "screen"), "s.png"))
    return out


def _work(args):
    i, cfg, out_dir = args
    written = []
    for img, ann, suffix in make_sample(i, cfg):
        name = f"{i:06d}_{suffix}"
        ann.image = name
        write_rgb(Path(out_dir) / "images" / name, img)
        ann.save((Path(out_dir) / "images" / name).with_suffix(".json"))
        written.append(name)
    return written


def generate_dataset(out_dir: str | Path, cfg: SynthConfig, workers: int | None = None) -> int:
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "_meta").mkdir(exist_ok=True)
    (out_dir / "_meta" / "generation.json").write_text(json.dumps(asdict(cfg), indent=1))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    jobs = [(i, cfg, str(out_dir)) for i in range(cfg.n_boards)]
    n = 0
    if workers == 1:
        for j in tqdm(jobs, desc="generate"):
            n += len(_work(j))
    else:
        with ProcessPoolExecutor(workers) as ex:
            for w in tqdm(ex.map(_work, jobs, chunksize=8), total=len(jobs), desc="generate"):
                n += len(w)
    return n
