"""End-to-end board reading: image → grid → cells → classes.

Output contract (consumed by the solver)::

    {
      "rows": 16, "cols": 30,
      "corners": [[x, y] x4],            # TL, TR, BR, BL of the cell area, image pixels
      "grid_score": 3.1,                 # detector confidence (scale depends on the detector)
      "detector": "classic", "classifier": "small_cnn",
      "cells": [{"row": 0, "col": 0, "classe": "closed", "proba": 0.998}, ...]   # row-major
    }

``classe`` is one of ``mine_vision.classes.CLASSES``.
"""

from __future__ import annotations

import cv2
import numpy as np

from .classes import CLASSES
from .geometry import extract_cells


class BoardNotFound(RuntimeError):
    pass


class BoardReader:
    def __init__(self, detector, classifier):
        self.detector, self.classifier = detector, classifier

    def read(self, image: np.ndarray, rows: int | None = None, cols: int | None = None) -> dict:
        """``image``: RGB uint8. ``rows``/``cols`` optional (if known, detection is more reliable)."""
        det = self.detector.detect(image, rows, cols)
        if det is None:
            raise BoardNotFound("no minesweeper grid found in the image")
        px = getattr(self.classifier, "cell_px", 32)
        margin = getattr(self.classifier, "margin", 0.08)
        crops = extract_cells(image, det.corners, det.rows, det.cols, out_px=px, margin=margin)
        proba = self.classifier.predict_proba(crops.reshape(-1, px, px, 3))
        k = proba.argmax(1)
        cells = [{"row": i // det.cols, "col": i % det.cols, "classe": CLASSES[c], "proba": round(float(proba[i, c]), 4)}
                 for i, c in enumerate(k)]
        return {"rows": det.rows, "cols": det.cols, "corners": np.round(det.corners, 2).tolist(),
                "grid_score": round(float(det.score), 4), "detector": self.detector.name,
                "classifier": getattr(self.classifier, "name", "?"), "cells": cells}


def as_grid(result: dict) -> list[list[str]]:
    """``result["cells"]`` → rows x cols list of class names."""
    g = [[""] * result["cols"] for _ in range(result["rows"])]
    for c in result["cells"]:
        g[c["row"]][c["col"]] = c["classe"]
    return g


def draw_result(image: np.ndarray, result: dict, low_conf: float = 0.9) -> np.ndarray:
    """Visual check: grid + predicted class per cell (orange = low confidence)."""
    out = image.copy()
    c = np.asarray(result["corners"], np.float32)
    rows, cols = result["rows"], result["cols"]
    src = np.array([[0, 0], [cols, 0], [cols, rows], [0, rows]], np.float32)
    hm = cv2.getPerspectiveTransform(src, c)

    def P(x, y):
        return tuple(int(v) for v in cv2.perspectiveTransform(np.array([[[x, y]]], np.float32), hm)[0, 0])

    for r in range(rows + 1):
        cv2.line(out, P(0, r), P(cols, r), (255, 0, 255), 1, cv2.LINE_AA)
    for k in range(cols + 1):
        cv2.line(out, P(k, 0), P(k, rows), (255, 0, 255), 1, cv2.LINE_AA)
    cell_h = np.linalg.norm(np.subtract(P(0, 1), P(0, 0)))
    fs = max(0.25, cell_h / 45)
    short = {"closed": "", "flag": "F", "mine": "M", "0": "."}
    for cell in result["cells"]:
        x, y = P(cell["col"] + 0.5, cell["row"] + 0.5)
        txt = short.get(cell["classe"], cell["classe"])
        color = (255, 140, 0) if cell["proba"] < low_conf else (255, 0, 255)
        if txt:
            cv2.putText(out, txt, (x - int(6 * fs * 2), y + int(6 * fs * 2)), cv2.FONT_HERSHEY_SIMPLEX, fs, color, 1,
                        cv2.LINE_AA)
        if cell["proba"] < low_conf:
            cv2.circle(out, (x, y), int(cell_h * 0.4), color, 1, cv2.LINE_AA)
    return out
