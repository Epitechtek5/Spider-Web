"""Annotation format, common to real captures and synthetic boards.

One JSON file per image, next to it (``foo.png`` → ``foo.json``)::

    {
      "image": "foo.png",                 # relative to the JSON file
      "source": "xp_clone",               # where the capture comes from (used for splits)
      "board_id": "xp_clone/0042",        # one physical game state; several photos may share it
      "kind": "screenshot" | "photo",
      "corners": [[x, y], ...],           # 4 outer corners of the cell grid, TL, TR, BR, BL (pixels)
      "rows": 16, "cols": 30,
      "cells": [["closed", "1", ...], ...],  # rows x cols class names, or null if not annotated yet
      "meta": {"synthetic": true, ...}       # free-form; "synthetic" marks generated images
    }

``corners`` delimit the cell area only (not the window, counters or border).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .classes import CLASS_TO_ID

KINDS = ("screenshot", "photo")


@dataclass
class BoardAnnotation:
    image: str
    source: str
    board_id: str
    kind: str
    corners: list[list[float]]
    rows: int
    cols: int
    cells: list[list[str]] | None = None
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ checks
    def validate(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"{self.image}: kind must be one of {KINDS}, got {self.kind!r}")
        if len(self.corners) != 4 or any(len(p) != 2 for p in self.corners):
            raise ValueError(f"{self.image}: corners must be 4 (x, y) points")
        if self.rows < 1 or self.cols < 1:
            raise ValueError(f"{self.image}: rows/cols must be positive")
        if self.cells is not None:
            if len(self.cells) != self.rows or any(len(r) != self.cols for r in self.cells):
                raise ValueError(f"{self.image}: cells shape != rows x cols")
            bad = {c for r in self.cells for c in r if c not in CLASS_TO_ID}
            if bad:
                raise ValueError(f"{self.image}: unknown classes {sorted(bad)}")

    # --------------------------------------------------------------- helpers
    @property
    def synthetic(self) -> bool:
        return bool(self.meta.get("synthetic", False))

    @property
    def corners_array(self) -> np.ndarray:
        return np.asarray(self.corners, dtype=np.float32)

    def label_grid(self) -> np.ndarray:
        """rows x cols int array of class ids (requires ``cells``)."""
        if self.cells is None:
            raise ValueError(f"{self.image}: cells are not annotated")
        return np.array([[CLASS_TO_ID[c] for c in row] for row in self.cells], dtype=np.int64)

    # -------------------------------------------------------------------- io
    def save(self, json_path: str | Path) -> None:
        self.validate()
        Path(json_path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, json_path: str | Path) -> "BoardAnnotation":
        data = json.loads(Path(json_path).read_text())
        ann = cls(**data)
        ann.validate()
        return ann


def image_path(json_path: str | Path, ann: BoardAnnotation) -> Path:
    return Path(json_path).parent / ann.image


def iter_annotations(root: str | Path):
    """Yield ``(json_path, annotation)`` for every annotation under ``root``."""
    for p in sorted(Path(root).rglob("*.json")):
        if p.name in {"manifest.json", "splits.json"} or p.parent.name == "_meta":
            continue
        try:
            yield p, BoardAnnotation.load(p)
        except (TypeError, KeyError) as exc:  # not an annotation file
            raise ValueError(f"{p}: not a valid board annotation ({exc})") from exc


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL (robust to any input order)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )
