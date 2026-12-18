"""Explicabilité des erreurs de classification : Grad-CAM (PyTorch), SHAP et Occlusion Map.

Permet d'analyser visuellement les cas d'échec (notamment les confusions 3 vs 8) :
- `compute_gradcam` : pour un CNN PyTorch (nécessite `torch`).
- `compute_shap_image` : wrapper SHAP pour tout modèle image (nécessite `shap`).
- `compute_occlusion_sensitivity` : méthode universelle sans dépendance lourde (NumPy/OpenCV),
  fonctionne avec n'importe quel classifieur `predict_proba(img_rgb) -> dict[str, float]`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """Normalise une carte d'attribution dans [0, 1] en float32."""
    arr = np.asarray(heatmap, dtype=np.float32)
    arr = np.maximum(arr, 0.0)
    max_val = float(arr.max()) if arr.size else 0.0
    if max_val > 1e-8:
        arr = arr / max_val
    return arr


def render_heatmap_overlay(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    *,
    alpha: float = 0.45,
) -> np.ndarray:
    """Superpose une heatmap [0, 1] sur une image RGB uint8 et retourne une image RGB uint8."""
    h, w = image_rgb.shape[:2]
    hm = normalize_heatmap(heatmap)
    hm_resized = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)
    hm_uint8 = np.uint8(np.clip(hm_resized * 255.0, 0, 255))
    colored_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image_rgb, 1.0 - alpha, colored_rgb, alpha, 0.0)
    return overlay


def save_explanation_panel(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    out_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Enregistre côte à côte l'image originale et sa superposition Grad-CAM/SHAP/Occlusion."""
    overlay = render_heatmap_overlay(image_rgb, heatmap)
    panel = np.concatenate([image_rgb, overlay], axis=1)
    panel_bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
    if title:
        # Agrandit si le crop est très petit (ex: 34x34) pour rendre le visuel lisible
        scale = max(1, int(round(160 / max(1, image_rgb.shape[0]))))
        if scale > 1:
            panel_bgr = cv2.resize(
                panel_bgr,
                (panel_bgr.shape[1] * scale, panel_bgr.shape[0] * scale),
                interpolation=cv2.INTER_NEAREST,
            )
        header = np.full((28, panel_bgr.shape[1], 3), 245, dtype=np.uint8)
        cv2.putText(
            header,
            title[:48],
            (6, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
        panel_bgr = np.vstack([header, panel_bgr])
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), panel_bgr)
    return target


def compute_occlusion_sensitivity(
    predict_proba: Callable[[np.ndarray], dict[str, float]],
    image_rgb: np.ndarray,
    *,
    target_class: str,
    patch_size: int = 8,
    stride: int = 4,
    baseline_value: int | tuple[int, int, int] = 128,
) -> np.ndarray:
    """Calcule une carte de sensibilité par occlusion (compatible avec tout classifieur P1).

    Mesure la baisse de probabilité de `target_class` lorsque chaque patch local est masqué.
    """
    h, w = image_rgb.shape[:2]
    base_prob = float(predict_proba(image_rgb).get(target_class, 0.0))
    importance = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)

    ps = max(1, min(patch_size, h, w))
    st = max(1, stride)

    for y in range(0, h, st):
        y2 = min(h, y + ps)
        for x in range(0, w, st):
            x2 = min(w, x + ps)
            occluded = image_rgb.copy()
            occluded[y:y2, x:x2] = baseline_value
            prob = float(predict_proba(occluded).get(target_class, 0.0))
            drop = max(0.0, base_prob - prob)
            importance[y:y2, x:x2] += drop
            counts[y:y2, x:x2] += 1.0

    counts = np.maximum(counts, 1.0)
    return normalize_heatmap(importance / counts)


def compute_gradcam(
    model: Any,
    target_layer: Any,
    input_tensor: Any,
    *,
    class_idx: int | None = None,
) -> np.ndarray:
    """Calcule une heatmap Grad-CAM [0, 1] pour un modèle CNN PyTorch.

    Nécessite `torch` (installé dans l'environnement d'entraînement/évaluation P1).
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch (`torch`) est requis pour `compute_gradcam`. "
            "Installez torch ou utilisez `compute_occlusion_sensitivity`."
        ) from exc

    activations: list[Any] = []
    gradients: list[Any] = []

    def _fwd_hook(_module, _inp, output):
        activations.append(output.detach())

    def _bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(_bwd_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        if class_idx is None:
            class_idx = int(torch.argmax(logits, dim=1).item())
        score = logits[:, class_idx].sum()
        score.backward()

        acts = activations[0][0]   # (C, H', W')
        grads = gradients[0][0]    # (C, H', W')
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=0))
        return normalize_heatmap(cam.cpu().numpy())
    finally:
        h_fwd.remove()
        h_bwd.remove()


def compute_shap_image(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    image_rgb: np.ndarray,
    *,
    max_evals: int = 200,
    class_idx: int = 0,
) -> np.ndarray:
    """Calcule une carte d'attribution SHAP (partition masker) si `shap` est installé."""
    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "Le package `shap` est requis pour `compute_shap_image`. "
            "Installez `shap` ou utilisez `compute_occlusion_sensitivity`."
        ) from exc

    masker = shap.maskers.Image("blur(8,8)", image_rgb.shape)
    explainer = shap.Explainer(predict_fn, masker)
    shap_values = explainer(image_rgb[None, ...], max_evals=max_evals)
    vals = np.asarray(shap_values.values[0])
    if vals.ndim == 4:
        vals = vals[..., class_idx]
    sal = np.sum(np.maximum(vals, 0.0), axis=-1)
    return normalize_heatmap(sal)
