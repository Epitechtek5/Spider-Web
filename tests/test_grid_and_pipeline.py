import numpy as np

from mine_vision.classes import CLASS_TO_ID, NUM_CLASSES
from mine_vision.geometry import quad_iou
from mine_vision.grid.classic import ClassicGridDetector, estimate_period, refine_quad
from mine_vision.pipeline import BoardReader, as_grid
from mine_vision.synth.generate import SynthConfig, make_sample


def _screenshots(n, seed=7):
    cfg = SynthConfig(photo_frac=0.0, seed=seed)
    return [make_sample(i, cfg)[0][:2] for i in range(n)]


def test_estimate_period():
    p = np.zeros(400, np.float32)
    p[5::23] = 1.0
    assert abs(estimate_period(p, 5, 100) - 23) < 0.5


def test_refine_from_true_corners_counts_cells():
    ok = 0
    samples = _screenshots(10)
    for img, ann in samples:
        det = refine_quad(img, ann.corners_array, restrict=True)
        ok += det is not None and (det.rows, det.cols) == (ann.rows, ann.cols)
    assert ok >= 8


def test_classic_detector_on_screenshots():
    ok = 0
    samples = _screenshots(10, seed=11)
    det = ClassicGridDetector()
    for img, ann in samples:
        d = det.detect(img)
        ok += d is not None and (d.rows, d.cols) == (ann.rows, ann.cols) and quad_iou(d.corners, ann.corners_array) > 0.9
    assert ok >= 7


def test_known_dims_are_respected():
    img, ann = _screenshots(1, seed=3)[0]
    d = refine_quad(img, ann.corners_array, rows=ann.rows, cols=ann.cols, restrict=True)
    assert (d.rows, d.cols) == (ann.rows, ann.cols)


class _OracleDetector:
    name = "oracle"

    def __init__(self, ann):
        self.ann = ann

    def detect(self, image, rows=None, cols=None):
        from mine_vision.grid.classic import GridDetection

        return GridDetection(self.ann.corners_array, self.ann.rows, self.ann.cols, 1.0)


class _ConstClassifier:
    name = "const"
    cell_px = 32
    margin = 0.08

    def predict_proba(self, crops):
        p = np.zeros((len(crops), NUM_CLASSES), np.float32)
        p[:, CLASS_TO_ID["closed"]] = 1
        return p


def test_pipeline_output_contract():
    img, ann = _screenshots(1)[0]
    res = BoardReader(_OracleDetector(ann), _ConstClassifier()).read(img)
    assert (res["rows"], res["cols"]) == (ann.rows, ann.cols)
    assert len(res["cells"]) == ann.rows * ann.cols
    first = res["cells"][0]
    assert set(first) == {"row", "col", "classe", "proba"}
    assert first["row"] == 0 and first["col"] == 0 and first["classe"] == "closed"
    assert res["cells"][ann.cols]["row"] == 1  # row-major
    assert as_grid(res)[0][0] == "closed"
