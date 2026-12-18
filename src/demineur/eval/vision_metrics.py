"""Métriques de détection de grille, classification de cases et vision bout en bout.

Toutes les métriques sont calculées globalement (`all`) ET séparément pour `capture` et `photo`.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np
from PIL import Image

from ..schema import BoardState
from ..vision.base import VisionModel
from .golden_set import (
    GoldenManifest,
    GoldenSample,
    Point2D,
    geometry_to_corners,
    resolve_sample_image,
)

CELL_CLASSES: tuple[str, ...] = ("?", "F", ".", "1", "2", "3", "4", "5", "6", "7", "8", "*")


@runtime_checkable
class DetailedVisionModel(Protocol):
    """Hook optionnel pour les modèles P1 exposant les 4 coins (ex: homographie sur photos)."""

    def analyze_with_details(self, png: bytes) -> tuple[BoardState, dict[str, Any]]: ...


@dataclass
class GridMetrics:
    evaluated_boards: int = 0
    boards_with_corners: int = 0
    mean_corner_error_px: float | None = None
    max_corner_error_px: float | None = None
    mean_corner_error_cell_ratio: float | None = None
    unshifted_boards: int = 0
    unshifted_rate: float = 0.0
    dimension_match_rate: float = 0.0


@dataclass
class ClassificationMetrics:
    total_cells: int = 0
    correct_cells: int = 0
    cell_accuracy: float = 0.0
    macro_f1: float = 0.0
    classes: list[str] = field(default_factory=lambda: list(CELL_CLASSES))
    confusion_matrix: list[list[int]] = field(default_factory=list)
    per_class: dict[str, dict[str, float | int]] = field(default_factory=dict)
    confusion_3_vs_8: dict[str, float | int] = field(default_factory=dict)
    top_confusions: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class LatencyMetrics:
    count: int = 0
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    max_ms: float = 0.0


@dataclass
class FailureCase:
    sample_id: str
    source: str
    kind: str  # "exception" | "grid_dimension" | "grid_shift" | "cell_misclassification"
    row: int | None = None
    col: int | None = None
    expected: str | None = None
    predicted: str | None = None
    corner_error_px: float | None = None
    detail: str | None = None
    crop_path: str | None = None


@dataclass
class SubsetEvaluation:
    source: str
    total_boards: int
    exact_board_matches: int
    exact_board_rate: float
    crashes: int
    grid: GridMetrics
    classification: ClassificationMetrics
    latency: LatencyMetrics


@dataclass
class VisionEvaluationReport:
    model_name: str
    manifest_version: str
    shift_threshold_ratio: float
    by_source: dict[str, SubsetEvaluation]
    failure_cases: list[FailureCase]

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


def compute_corner_errors(
    gt_corners: Sequence[Point2D],
    pred_corners: Sequence[Point2D],
) -> tuple[float, float]:
    """Retourne (erreur moyenne px, erreur max px) sur les 4 coins (TL, TR, BR, BL)."""
    if len(gt_corners) != 4 or len(pred_corners) != 4:
        raise ValueError("Les coins doivent contenir exactement 4 points (TL, TR, BR, BL)")
    dists = [
        math.hypot(px - gx, py - gy)
        for (gx, gy), (px, py) in zip(gt_corners, pred_corners)
    ]
    return float(sum(dists) / 4.0), float(max(dists))


def estimate_cell_size_from_corners(
    corners: Sequence[Point2D],
    rows: int,
    cols: int,
) -> float:
    """Estime la taille moyenne d'une case (px) à partir des 4 coins (TL, TR, BR, BL)."""
    tl, tr, br, bl = corners
    top_w = math.hypot(tr[0] - tl[0], tr[1] - tl[1])
    bot_w = math.hypot(br[0] - bl[0], br[1] - bl[1])
    left_h = math.hypot(bl[0] - tl[0], bl[1] - tl[1])
    right_h = math.hypot(br[0] - tr[0], br[1] - tr[1])
    return ((top_w + bot_w) / (2.0 * cols) + (left_h + right_h) / (2.0 * rows)) / 2.0


def compute_latency_metrics(latencies_ms: Sequence[float]) -> LatencyMetrics:
    if not latencies_ms:
        return LatencyMetrics()
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return LatencyMetrics(
        count=int(arr.size),
        mean_ms=float(np.mean(arr)),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        max_ms=float(np.max(arr)),
    )


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str] = CELL_CLASSES,
) -> ClassificationMetrics:
    """Calcule matrice de confusion, F1 par classe et focus 3 contre 8."""
    cls_list = list(classes)
    idx = {c: i for i, c in enumerate(cls_list)}
    n_cls = len(cls_list)
    mat = np.zeros((n_cls, n_cls), dtype=np.int64)

    for gt, pr in zip(y_true, y_pred):
        if gt in idx and pr in idx:
            mat[idx[gt], idx[pr]] += 1

    total = int(mat.sum())
    correct = int(np.trace(mat))
    acc = (correct / total) if total > 0 else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for i, c in enumerate(cls_list):
        tp = int(mat[i, i])
        support = int(mat[i, :].sum())
        pred_total = int(mat[:, i].sum())
        precision = tp / pred_total if pred_total > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[c] = {
            "support": support,
            "predicted": pred_total,
            "tp": tp,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
        if support > 0:
            f1s.append(f1)

    macro_f1 = float(sum(f1s) / len(f1s)) if f1s else 0.0

    # Focus spécifique 3 vs 8
    i3, i8 = idx["3"], idx["8"]
    c_3_as_8 = int(mat[i3, i8])
    c_8_as_3 = int(mat[i8, i3])
    total_3 = int(mat[i3, :].sum())
    total_8 = int(mat[i8, :].sum())
    total_3_and_8 = total_3 + total_8
    confusion_3_vs_8 = {
        "true_3_pred_8": c_3_as_8,
        "true_8_pred_3": c_8_as_3,
        "support_3": total_3,
        "support_8": total_8,
        "rate_3_as_8": (c_3_as_8 / total_3) if total_3 > 0 else 0.0,
        "rate_8_as_3": (c_8_as_3 / total_8) if total_8 > 0 else 0.0,
        "mutual_confusion_rate": (
            (c_3_as_8 + c_8_as_3) / total_3_and_8 if total_3_and_8 > 0 else 0.0
        ),
    }

    # Top paires de confusions hors diagonale
    off_diag: list[dict[str, Any]] = []
    for i in range(n_cls):
        for j in range(n_cls):
            if i != j and mat[i, j] > 0:
                off_diag.append(
                    {
                        "expected": cls_list[i],
                        "predicted": cls_list[j],
                        "count": int(mat[i, j]),
                    }
                )
    off_diag.sort(key=lambda item: item["count"], reverse=True)

    return ClassificationMetrics(
        total_cells=total,
        correct_cells=correct,
        cell_accuracy=acc,
        macro_f1=macro_f1,
        classes=cls_list,
        confusion_matrix=mat.tolist(),
        per_class=per_class,
        confusion_3_vs_8=confusion_3_vs_8,
        top_confusions=off_diag[:10],
    )


def _save_cell_crop(
    img_path: Path,
    gt: BoardState,
    row: int,
    col: int,
    out_dir: Path,
    sample_id: str,
) -> str | None:
    if gt.geometry is None:
        return None
    g = gt.geometry
    x1 = max(0, int(round(g.x0 + col * g.cell)))
    y1 = max(0, int(round(g.y0 + row * g.cell)))
    x2 = int(round(g.x0 + (col + 1) * g.cell))
    y2 = int(round(g.y0 + (row + 1) * g.cell))
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(img_path) as im:
        crop = im.crop((x1, y1, min(im.width, x2), min(im.height, y2)))
        crop_file = out_dir / f"{sample_id}_r{row}_c{col}.png"
        crop.save(crop_file)
    return str(crop_file)


def _run_vision_once(
    vision: VisionModel,
    png: bytes,
) -> tuple[BoardState, list[Point2D] | None, float]:
    t0 = time.perf_counter()
    if isinstance(vision, DetailedVisionModel):
        pred, details = vision.analyze_with_details(png)
        pred_corners = details.get("corners")
    else:
        pred = vision.analyze(png)
        pred_corners = None
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if pred_corners is None:
        pred_corners = geometry_to_corners(pred)
    return pred, pred_corners, elapsed_ms


def evaluate_vision(
    vision: VisionModel,
    manifest: GoldenManifest,
    manifest_path: str | Path,
    *,
    model_name: str | None = None,
    shift_threshold_ratio: float = 0.25,
    failure_crops_dir: str | Path | None = None,
    max_failure_cases: int = 200,
) -> VisionEvaluationReport:
    """Évalue un modèle de vision sur un golden set en séparant captures et photos."""
    name = model_name or type(vision).__name__
    crops_path = Path(failure_crops_dir) if failure_crops_dir is not None else None

    # Accumulateurs par bucket ("capture", "photo", "all")
    buckets: dict[str, dict[str, Any]] = {}
    for key in ("capture", "photo", "all"):
        buckets[key] = {
            "total": 0,
            "exact": 0,
            "crashes": 0,
            "dim_matches": 0,
            "unshifted": 0,
            "corner_means": [],
            "corner_maxes": [],
            "corner_ratios": [],
            "y_true": [],
            "y_pred": [],
            "latencies": [],
        }

    failures: list[FailureCase] = []

    def _add_failure(fc: FailureCase) -> None:
        if len(failures) < max_failure_cases:
            failures.append(fc)

    for sample in manifest.samples:
        img_path = resolve_sample_image(manifest_path, sample)
        png = img_path.read_bytes()
        gt = sample.ground_truth
        gt_corners = sample.expected_corners()
        gt_cell = (
            gt.geometry.cell
            if gt.geometry is not None
            else (
                estimate_cell_size_from_corners(gt_corners, gt.rows, gt.cols)
                if gt_corners is not None
                else None
            )
        )

        target_keys = (sample.source, "all")
        for k in target_keys:
            buckets[k]["total"] += 1

        try:
            pred, pred_corners, elapsed_ms = _run_vision_once(vision, png)
        except Exception as exc:  # noqa: BLE001
            for k in target_keys:
                buckets[k]["crashes"] += 1
            _add_failure(
                FailureCase(
                    sample_id=sample.id,
                    source=sample.source,
                    kind="exception",
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        for k in target_keys:
            buckets[k]["latencies"].append(elapsed_ms)

        dim_ok = (pred.rows == gt.rows) and (pred.cols == gt.cols)
        if dim_ok:
            for k in target_keys:
                buckets[k]["dim_matches"] += 1
        else:
            _add_failure(
                FailureCase(
                    sample_id=sample.id,
                    source=sample.source,
                    kind="grid_dimension",
                    expected=f"{gt.rows}x{gt.cols}",
                    predicted=f"{pred.rows}x{pred.cols}",
                )
            )

        # Détection de grille (coins + décalage)
        unshifted = False
        mean_err: float | None = None
        if gt_corners is not None and pred_corners is not None:
            mean_err, max_err = compute_corner_errors(gt_corners, pred_corners)
            ratio = (max_err / gt_cell) if (gt_cell and gt_cell > 0) else None
            for k in target_keys:
                buckets[k]["corner_means"].append(mean_err)
                buckets[k]["corner_maxes"].append(max_err)
                if ratio is not None:
                    buckets[k]["corner_ratios"].append(ratio)
            if dim_ok and ratio is not None and ratio < shift_threshold_ratio:
                unshifted = True
            elif dim_ok:
                _add_failure(
                    FailureCase(
                        sample_id=sample.id,
                        source=sample.source,
                        kind="grid_shift",
                        corner_error_px=round(mean_err, 2),
                        detail=f"max_err={max_err:.2f}px (seuil={shift_threshold_ratio}x cell)",
                    )
                )
        elif gt_corners is None and dim_ok:
            # Si la vérité terrain n'a pas de géométrie, on ne compte pas de décalage géométrique
            unshifted = True

        if unshifted:
            for k in target_keys:
                buckets[k]["unshifted"] += 1

        # Classification & exact board match
        if dim_ok:
            board_exact = True
            for r in range(gt.rows):
                for c in range(gt.cols):
                    g_ch = gt.grid[r][c]
                    p_ch = pred.grid[r][c]
                    for k in target_keys:
                        buckets[k]["y_true"].append(g_ch)
                        buckets[k]["y_pred"].append(p_ch)
                    if g_ch != p_ch:
                        board_exact = False
                        crop_file = (
                            _save_cell_crop(img_path, gt, r, c, crops_path, sample.id)
                            if crops_path is not None
                            else None
                        )
                        _add_failure(
                            FailureCase(
                                sample_id=sample.id,
                                source=sample.source,
                                kind="cell_misclassification",
                                row=r,
                                col=c,
                                expected=g_ch,
                                predicted=p_ch,
                                corner_error_px=(
                                    round(mean_err, 2) if mean_err is not None else None
                                ),
                                crop_path=crop_file,
                            )
                        )
            if board_exact:
                for k in target_keys:
                    buckets[k]["exact"] += 1

    by_source: dict[str, SubsetEvaluation] = {}
    for key, b in buckets.items():
        total = b["total"]
        c_means = b["corner_means"]
        c_maxes = b["corner_maxes"]
        c_ratios = b["corner_ratios"]
        grid_m = GridMetrics(
            evaluated_boards=total,
            boards_with_corners=len(c_means),
            mean_corner_error_px=float(np.mean(c_means)) if c_means else None,
            max_corner_error_px=float(np.max(c_maxes)) if c_maxes else None,
            mean_corner_error_cell_ratio=float(np.mean(c_ratios)) if c_ratios else None,
            unshifted_boards=b["unshifted"],
            unshifted_rate=(b["unshifted"] / total) if total > 0 else 0.0,
            dimension_match_rate=(b["dim_matches"] / total) if total > 0 else 0.0,
        )
        cls_m = compute_classification_metrics(b["y_true"], b["y_pred"])
        lat_m = compute_latency_metrics(b["latencies"])
        by_source[key] = SubsetEvaluation(
            source=key,
            total_boards=total,
            exact_board_matches=b["exact"],
            exact_board_rate=(b["exact"] / total) if total > 0 else 0.0,
            crashes=b["crashes"],
            grid=grid_m,
            classification=cls_m,
            latency=lat_m,
        )

    return VisionEvaluationReport(
        model_name=name,
        manifest_version=manifest.version,
        shift_threshold_ratio=shift_threshold_ratio,
        by_source=by_source,
        failure_cases=failures,
    )


def evaluate_single_sample_bytes(
    vision: VisionModel,
    sample: GoldenSample,
    png: bytes,
    *,
    shift_threshold_ratio: float = 0.25,
) -> dict[str, Any]:
    """Évalue un seul échantillon à partir d'octets PNG (utile pour les tests de robustesse)."""
    gt = sample.ground_truth
    gt_corners = sample.expected_corners()
    gt_cell = (
        gt.geometry.cell
        if gt.geometry is not None
        else (
            estimate_cell_size_from_corners(gt_corners, gt.rows, gt.cols)
            if gt_corners is not None
            else None
        )
    )
    try:
        pred, pred_corners, elapsed_ms = _run_vision_once(vision, png)
    except Exception as exc:  # noqa: BLE001
        return {
            "crashed": True,
            "error": f"{type(exc).__name__}: {exc}",
            "exact_match": False,
            "dim_match": False,
            "unshifted": False,
            "cell_accuracy": 0.0,
            "corner_error_px": None,
            "latency_ms": 0.0,
        }

    dim_ok = (pred.rows == gt.rows) and (pred.cols == gt.cols)
    mean_err: float | None = None
    unshifted = False
    if gt_corners is not None and pred_corners is not None:
        mean_err, max_err = compute_corner_errors(gt_corners, pred_corners)
        if dim_ok and gt_cell and gt_cell > 0 and (max_err / gt_cell) < shift_threshold_ratio:
            unshifted = True
    elif gt_corners is None and dim_ok:
        unshifted = True

    if dim_ok:
        total = gt.rows * gt.cols
        correct = sum(
            1
            for r in range(gt.rows)
            for c in range(gt.cols)
            if gt.grid[r][c] == pred.grid[r][c]
        )
        cell_acc = correct / total if total > 0 else 0.0
        exact = correct == total
    else:
        cell_acc = 0.0
        exact = False

    return {
        "crashed": False,
        "error": None,
        "exact_match": exact,
        "dim_match": dim_ok,
        "unshifted": unshifted,
        "cell_accuracy": cell_acc,
        "corner_error_px": mean_err,
        "latency_ms": elapsed_ms,
    }
