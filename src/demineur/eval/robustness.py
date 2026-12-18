"""Tests de robustesse : perturbations d'images (flou, rotation, luminosité, grille tronquée)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from ..vision.base import VisionModel
from .golden_set import GoldenManifest, resolve_sample_image
from .vision_metrics import evaluate_single_sample_bytes


def _decode(png: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Image PNG invalide")
    return img


def _encode(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Impossible d'encoder l'image en PNG")
    return buf.tobytes()


def apply_blur(png: bytes, *, kernel_size: int = 5, sigma: float = 0.0) -> bytes:
    """Applique un flou gaussien (taille de noyau impaire >= 1)."""
    k = max(1, kernel_size | 1)
    img = _decode(png)
    return _encode(cv2.GaussianBlur(img, (k, k), sigma))


def apply_rotation(png: bytes, *, angle_deg: float = 3.0) -> bytes:
    """Fait pivoter l'image autour de son centre en préservant la couleur de bord."""
    img = _decode(png)
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    border = tuple(int(v) for v in img[0, 0])
    rotated = cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )
    return _encode(rotated)


def apply_brightness(png: bytes, *, alpha: float = 1.0, beta: float = 0.0) -> bytes:
    """Modifie contraste (`alpha`) et luminosité (`beta` dans [-255, 255])."""
    img = _decode(png)
    adjusted = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return _encode(adjusted)


def apply_truncated_grid(
    png: bytes,
    *,
    crop_fraction: float = 0.15,
    side: str = "right",
) -> bytes:
    """Tronque une fraction de l'image sur un côté (`left`, `right`, `top`, `bottom`)."""
    if not (0.0 < crop_fraction < 0.8):
        raise ValueError("crop_fraction doit être dans ]0, 0.8[")
    img = _decode(png)
    h, w = img.shape[:2]
    if side == "right":
        cut = max(1, int(round(w * (1.0 - crop_fraction))))
        cropped = img[:, :cut]
    elif side == "left":
        cut = int(round(w * crop_fraction))
        cropped = img[:, cut:]
    elif side == "bottom":
        cut = max(1, int(round(h * (1.0 - crop_fraction))))
        cropped = img[:cut, :]
    elif side == "top":
        cut = int(round(h * crop_fraction))
        cropped = img[cut:, :]
    else:
        raise ValueError(f"Côté inconnu: {side!r} (attendu: left, right, top, bottom)")
    return _encode(cropped)


@dataclass(frozen=True)
class RobustnessScenario:
    name: str
    category: str  # "blur" | "rotation" | "brightness" | "truncated_grid"
    transform: Callable[[bytes], bytes]


DEFAULT_ROBUSTNESS_SCENARIOS: tuple[RobustnessScenario, ...] = (
    RobustnessScenario("blur_light_k3", "blur", lambda b: apply_blur(b, kernel_size=3)),
    RobustnessScenario("blur_medium_k5", "blur", lambda b: apply_blur(b, kernel_size=5)),
    RobustnessScenario("rotation_pos2deg", "rotation", lambda b: apply_rotation(b, angle_deg=2.0)),
    RobustnessScenario("rotation_neg5deg", "rotation", lambda b: apply_rotation(b, angle_deg=-5.0)),
    RobustnessScenario(
        "brightness_dark", "brightness", lambda b: apply_brightness(b, alpha=0.75, beta=-20.0)
    ),
    RobustnessScenario(
        "brightness_bright", "brightness", lambda b: apply_brightness(b, alpha=1.15, beta=25.0)
    ),
    RobustnessScenario(
        "truncated_right_30pct",
        "truncated_grid",
        lambda b: apply_truncated_grid(b, crop_fraction=0.30, side="right"),
    ),
    RobustnessScenario(
        "truncated_bottom_30pct",
        "truncated_grid",
        lambda b: apply_truncated_grid(b, crop_fraction=0.30, side="bottom"),
    ),
)


@dataclass
class ScenarioResult:
    name: str
    category: str
    total: int
    crashes: int
    crash_rate: float
    exact_board_rate: float
    mean_cell_accuracy: float
    unshifted_rate: float
    mean_corner_error_px: float | None


@dataclass
class RobustnessReport:
    model_name: str
    by_source: dict[str, list[ScenarioResult]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "by_source": {
                src: [asdict(r) for r in results] for src, results in self.by_source.items()
            },
        }


def evaluate_robustness(
    vision: VisionModel,
    manifest: GoldenManifest,
    manifest_path: str,
    *,
    scenarios: Sequence[RobustnessScenario] = DEFAULT_ROBUSTNESS_SCENARIOS,
    model_name: str | None = None,
    shift_threshold_ratio: float = 0.25,
) -> RobustnessReport:
    """Exécute les scénarios de robustesse en séparant `capture`, `photo` et `all`."""
    name = model_name or type(vision).__name__
    samples_bytes = [
        (sample, resolve_sample_image(manifest_path, sample).read_bytes())
        for sample in manifest.samples
    ]

    by_source: dict[str, list[ScenarioResult]] = {"capture": [], "photo": [], "all": []}

    for sc in scenarios:
        buckets: dict[str, list[dict[str, Any]]] = {"capture": [], "photo": [], "all": []}
        for sample, raw_png in samples_bytes:
            perturbed = sc.transform(raw_png)
            res = evaluate_single_sample_bytes(
                vision,
                sample,
                perturbed,
                shift_threshold_ratio=shift_threshold_ratio,
            )
            buckets[sample.source].append(res)
            buckets["all"].append(res)

        for src, items in buckets.items():
            n = len(items)
            crashes = sum(1 for it in items if it["crashed"])
            exact = sum(1 for it in items if it["exact_match"])
            unshifted = sum(1 for it in items if it["unshifted"])
            cell_accs = [it["cell_accuracy"] for it in items]
            corner_errs = [
                it["corner_error_px"] for it in items if it["corner_error_px"] is not None
            ]
            by_source[src].append(
                ScenarioResult(
                    name=sc.name,
                    category=sc.category,
                    total=n,
                    crashes=crashes,
                    crash_rate=(crashes / n) if n else 0.0,
                    exact_board_rate=(exact / n) if n else 0.0,
                    mean_cell_accuracy=float(np.mean(cell_accs)) if cell_accs else 0.0,
                    unshifted_rate=(unshifted / n) if n else 0.0,
                    mean_corner_error_px=float(np.mean(corner_errs)) if corner_errs else None,
                )
            )

    return RobustnessReport(model_name=name, by_source=by_source)
