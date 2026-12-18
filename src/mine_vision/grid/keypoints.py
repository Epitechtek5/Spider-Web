"""Grid detection with a keypoint model (YOLO-pose, ultralytics, AGPL-3.0).

The model predicts one "board" box with 4 keypoints (TL, TR, BR, BL of the
cell area). Rows/cols are then counted, and the corners snapped to the grid
lines, by the same periodicity analysis as the classic detector.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from .. import tracking
from ..io_utils import read_rgb, write_rgb
from ..schema import BoardAnnotation, image_path
from .classic import GridDetection, refine_quad

FLIP_IDX = [1, 0, 3, 2]  # horizontal flip: TL<->TR, BR<->BL
EXPERIMENT = "grid-detection"


def yolo_label(corners: np.ndarray, w: int, h: int, pad: float = 0.02) -> str:
    c = np.asarray(corners, np.float32)
    x0, y0 = c.min(0)
    x1, y1 = c.max(0)
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    x0, y0, x1, y1 = max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)
    parts = [f"{v:.6f}" for v in ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)]
    for x, y in c:
        vis = 2 if (0 <= x <= w and 0 <= y <= h) else 0
        parts += [f"{min(max(x / w, 0), 1):.6f}", f"{min(max(y / h, 0), 1):.6f}", str(vis)]
    return "0 " + " ".join(parts)


def export_yolo_pose(splits_path: str | Path, out_dir: str | Path, max_side: int = 1024) -> Path:
    """Write an ultralytics pose dataset (images resized to ``max_side``)."""
    from ..dataset.split import SPLITS, load_splits

    splits = load_splits(splits_path)
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        for jp in tqdm(splits[split], desc=f"yolo/{split}"):
            ann = BoardAnnotation.load(jp)
            img = read_rgb(image_path(jp, ann))
            s = min(1.0, max_side / max(img.shape[:2]))
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            name = ann.board_id.replace("/", "_") + "_" + Path(ann.image).stem
            write_rgb(out / "images" / split / f"{name}.jpg", img, jpeg_quality=95)
            h, w = img.shape[:2]
            (out / "labels" / split / f"{name}.txt").write_text(yolo_label(ann.corners_array * s, w, h) + "\n")
    data = {"path": str(out.resolve()), "train": "images/train", "val": "images/val", "test": "images/test",
            "kpt_shape": [4, 3], "flip_idx": FLIP_IDX, "names": {0: "board"}}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return out / "data.yaml"


def train_yolo_pose(data_yaml: str | Path, model: str = "yolo11n-pose.pt", epochs: int = 100, imgsz: int = 640,
                    batch: int = 16, project: str = "runs/pose", name: str = "board", device: str | None = None,
                    **overrides) -> Path:
    """Fine-tune a YOLO-pose model; ultralytics logs to the same MLflow store."""
    from ultralytics import YOLO

    os.environ["MLFLOW_TRACKING_URI"] = tracking.DEFAULT_URI
    os.environ["MLFLOW_EXPERIMENT_NAME"] = EXPERIMENT
    os.environ["MLFLOW_RUN"] = f"yolo-pose-{Path(model).stem}"
    yolo = YOLO(model)
    args = dict(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, project=str(Path(project).resolve()), name=name,
                exist_ok=True, fliplr=0.5, flipud=0.0, degrees=10.0, perspective=0.0005, mosaic=0.5)
    if device is not None:
        args["device"] = device
    args.update(overrides)
    res = yolo.train(**args)
    return Path(res.save_dir) / "weights" / "best.pt"


class KeypointGridDetector:
    name = "yolo-pose"

    def __init__(self, weights: str | Path, conf: float = 0.25, device: str | None = None, imgsz: int = 640):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.conf, self.device, self.imgsz = conf, device, imgsz

    def predict_corners(self, image: np.ndarray) -> tuple[np.ndarray, float] | None:
        res = self.model.predict(np.ascontiguousarray(image[..., ::-1]), conf=self.conf, device=self.device, imgsz=self.imgsz,
                                 verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
            return None
        i = int(res.boxes.conf.argmax())
        return res.keypoints.xy[i].cpu().numpy().astype(np.float32), float(res.boxes.conf[i])

    def detect(self, image: np.ndarray, rows: int | None = None, cols: int | None = None) -> GridDetection | None:
        pred = self.predict_corners(image)
        if pred is None:
            return None
        quad, conf = pred
        det = refine_quad(image, quad, rows, cols, restrict=True) or refine_quad(image, quad, rows, cols)
        if det is None:
            return None
        det.score = conf
        return det
