"""Perspective rectification of the board and cell cropping."""

from __future__ import annotations

import cv2
import numpy as np

from .schema import order_corners


def warp_board(
    image: np.ndarray, corners: np.ndarray, rows: int, cols: int, cell_px: int = 32
) -> np.ndarray:
    """Rectify the cell area to a (rows*cell_px, cols*cell_px) image."""
    w, h = cols * cell_px, rows * cell_px
    src = order_corners(corners)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, m, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def split_cells(warped: np.ndarray, rows: int, cols: int, out_px: int = 32, margin: float = 0.0) -> np.ndarray:
    """Cut a rectified board into ``rows*cols`` crops of ``out_px``x``out_px``.

    ``margin`` (fraction of a cell) enlarges each crop, which makes the
    classifier tolerant to small corner errors. Returns (rows, cols, out, out, C).
    """
    h, w = warped.shape[:2]
    ch, cw = h / rows, w / cols
    mh, mw = ch * margin, cw * margin
    pad = int(np.ceil(max(mh, mw))) + 1
    padded = cv2.copyMakeBorder(warped, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    out = np.empty((rows, cols, out_px, out_px) + warped.shape[2:], dtype=warped.dtype)
    for r in range(rows):
        y0, y1 = int(round(r * ch - mh)) + pad, int(round((r + 1) * ch + mh)) + pad
        for c in range(cols):
            x0, x1 = int(round(c * cw - mw)) + pad, int(round((c + 1) * cw + mw)) + pad
            out[r, c] = cv2.resize(padded[y0:y1, x0:x1], (out_px, out_px), interpolation=cv2.INTER_AREA)
    return out


def extract_cells(
    image: np.ndarray, corners: np.ndarray, rows: int, cols: int, out_px: int = 32, margin: float = 0.08
) -> np.ndarray:
    """Image + corners → (rows, cols, out_px, out_px, 3) cell crops."""
    cell_px = max(out_px, 24)
    warped = warp_board(image, corners, rows, cols, cell_px=cell_px)
    return split_cells(warped, rows, cols, out_px=out_px, margin=margin)


def quad_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU between two convex quadrilaterals."""
    a = order_corners(a).astype(np.float32)
    b = order_corners(b).astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


def corner_error(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean corner distance normalised by the ground-truth diagonal (0 = perfect)."""
    pred, gt = order_corners(pred), order_corners(gt)
    diag = np.linalg.norm(gt[2] - gt[0])
    return float(np.linalg.norm(pred - gt, axis=1).mean() / max(diag, 1e-6))
