"""Compare grid detectors on an annotated split; results go to MLflow (``grid-detection``)."""

from __future__ import annotations

import csv
import io
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .. import tracking
from ..geometry import corner_error, quad_iou
from ..io_utils import read_rgb
from ..schema import BoardAnnotation, image_path

EXPERIMENT = "grid-detection"


def evaluate_detector(detector, splits_path: str | Path, split: str = "test", limit: int | None = None,
                      known_dims: bool = False, log: bool = True) -> dict:
    """``known_dims``: give rows/cols to the detector (measures localisation only)."""
    from ..dataset.split import load_splits

    paths = load_splits(splits_path)[split][:limit]
    rows = []
    for jp in tqdm(paths, desc=f"eval-grid/{detector.name}"):
        ann = BoardAnnotation.load(jp)
        img = read_rgb(image_path(jp, ann))
        t0 = time.time()
        det = detector.detect(img, ann.rows if known_dims else None, ann.cols if known_dims else None)
        dt = time.time() - t0
        r = {"image": jp, "kind": ann.kind, "source": ann.source, "gt_rows": ann.rows, "gt_cols": ann.cols,
             "found": det is not None, "seconds": dt}
        if det is not None:
            iou = quad_iou(det.corners, ann.corners_array)
            r.update(rows=det.rows, cols=det.cols, iou=iou, corner_error=corner_error(det.corners, ann.corners_array),
                     dims_ok=(det.rows, det.cols) == (ann.rows, ann.cols))
            r["success"] = r["dims_ok"] and iou > 0.9
        else:
            r.update(rows=0, cols=0, iou=0.0, corner_error=1.0, dims_ok=False, success=False)
        rows.append(r)

    def summary(sel):
        if not sel:
            return {}
        return {"n": len(sel), "detect_rate": np.mean([r["found"] for r in sel]),
                "dims_accuracy": np.mean([r["dims_ok"] for r in sel]),
                "success_rate": np.mean([r["success"] for r in sel]),
                "mean_iou": np.mean([r["iou"] for r in sel]),
                "median_corner_error": float(np.median([r["corner_error"] for r in sel])),
                "mean_seconds": np.mean([r["seconds"] for r in sel])}

    res = {"all": summary(rows)}
    for k in sorted({r["kind"] for r in rows}):
        res[k] = summary([r for r in rows if r["kind"] == k])
    if log and rows:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        import mlflow

        params = {"detector": detector.name, "split": split, "n_images": len(rows), "known_dims": known_dims,
                  "splits_file": str(splits_path)}
        with tracking.run(EXPERIMENT, f"eval-{detector.name}", params):
            for group, m in res.items():
                mlflow.log_metrics({f"{group}_{k}": float(v) for k, v in m.items() if k != "n"})
            mlflow.log_text(buf.getvalue(), "per_image.csv")
    return res
