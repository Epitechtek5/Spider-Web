"""Annotated boards → cell crops (N, S, S, 3) uint8 + labels, one .npz per split.

Train crops are also extracted from *jittered* corners: the classifier then
tolerates the small corner errors of a real grid detector. In train, frequent
classes are capped per image (``max_per_class``): it bounds the dataset size and
already re-balances (every 6/7/8 is kept). Val/test keep every cell, so the
board-level accuracy stays meaningful.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ..classes import CLASSES
from ..geometry import extract_cells
from ..io_utils import read_rgb
from ..schema import BoardAnnotation, image_path
from .split import SPLITS, load_splits


def board_cells(img: np.ndarray, ann: BoardAnnotation, out_px: int, margin: float,
                corners: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    c = ann.corners_array if corners is None else corners
    crops = extract_cells(img, c, ann.rows, ann.cols, out_px=out_px, margin=margin)
    return crops.reshape(-1, out_px, out_px, 3), ann.label_grid().reshape(-1)


def jitter_corners(ann: BoardAnnotation, rng: np.random.Generator, amount: float) -> np.ndarray:
    """Move each corner by up to ``amount`` cell in x and y."""
    c = ann.corners_array
    cw = np.linalg.norm(c[1] - c[0]) / ann.cols
    ch = np.linalg.norm(c[3] - c[0]) / ann.rows
    return c + rng.uniform(-amount, amount, (4, 2)).astype(np.float32) * [cw, ch]


def cap_per_class(y: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        keep.append(idx if len(idx) <= cap else rng.choice(idx, cap, replace=False))
    return np.sort(np.concatenate(keep))


def build_cell_dataset(splits_path: str | Path, out_dir: str | Path, out_px: int = 32, margin: float = 0.08,
                       jitter_copies: int = 1, jitter: float = 0.15, max_per_class: int = 12,
                       seed: int = 0) -> dict:
    splits = load_splits(splits_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    summary = {}
    for split in SPLITS:
        X, y, groups, sources, kinds = [], [], [], [], []
        for jp in tqdm(splits[split], desc=f"cells/{split}"):
            ann = BoardAnnotation.load(jp)
            if ann.cells is None:  # corners-only annotation: useful for grid detection only
                continue
            img = read_rgb(image_path(jp, ann))
            variants = [None]
            if split == "train":
                variants += [jitter_corners(ann, rng, jitter) for _ in range(jitter_copies)]
            for corners in variants:
                xs, ys = board_cells(img, ann, out_px, margin, corners)
                if split == "train" and max_per_class:
                    keep = cap_per_class(ys, max_per_class, rng)
                    xs, ys = xs[keep], ys[keep]
                X.append(xs)
                y.append(ys)
                groups += [ann.board_id] * len(ys)
                sources += [ann.source] * len(ys)
                kinds += [ann.kind] * len(ys)
        if not X:
            X = [np.zeros((0, out_px, out_px, 3), np.uint8)]
            y = [np.zeros((0,), np.int64)]
        X, y = np.concatenate(X), np.concatenate(y)
        np.savez_compressed(out_dir / f"{split}.npz", X=X, y=y, board_id=np.array(groups),
                            source=np.array(sources), kind=np.array(kinds))
        counts = Counter(CLASSES[i] for i in y.tolist())
        summary[split] = {"cells": int(len(y)), "per_class": {c: counts.get(c, 0) for c in CLASSES}}
    summary["params"] = {"out_px": out_px, "margin": margin, "jitter_copies": jitter_copies, "jitter": jitter,
                         "max_per_class": max_per_class}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def load_cells(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}
