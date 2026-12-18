"""Training of the cell classifiers, tracked in MLflow (experiment ``cell-classification``)."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .. import tracking
from ..classes import CLASSES, NUM_CLASSES
from ..dataset.cells import load_cells
from .baseline import BASELINES
from .metrics import evaluate, log_to_mlflow, scalar_metrics
from .models import ARCH_DEFAULTS, build_model

EXPERIMENT = "cell-classification"


def cell_params(cells_dir: Path) -> dict:
    """How the crops were cut: the pipeline must cut them the same way."""
    import json

    p = json.loads((cells_dir / "summary.json").read_text())["params"]
    return {"cell_px": p["out_px"], "margin": p["margin"]}


# ----------------------------------------------------------- augmentation
def gpu_augment(x: torch.Tensor) -> torch.Tensor:
    """Batch augmentation on the GPU. ``x``: float (B, 3, H, W) in [0, 1].

    Small affine (mimics corner errors), exposure/contrast/white balance/gamma,
    blur, low resolution, noise. No flips: mirrored digits do not exist.
    """
    b, dev = x.shape[0], x.device

    def u(lo, hi, *shape):
        return torch.empty(b, *shape, device=dev).uniform_(lo, hi)

    ang = u(-6, 6) * math.pi / 180
    sc = u(0.9, 1.1)
    theta = torch.stack([
        torch.stack([sc * torch.cos(ang), -sc * torch.sin(ang), u(-0.1, 0.1)], 1),
        torch.stack([sc * torch.sin(ang), sc * torch.cos(ang), u(-0.1, 0.1)], 1),
    ], 1)
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False),
                      padding_mode="border", align_corners=False)

    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * u(0.6, 1.4, 1, 1, 1) + mean * u(0.6, 1.3, 1, 1, 1)
    x = x * u(0.85, 1.15, 3, 1, 1)
    x = x.clamp(1e-4, 1) ** u(0.75, 1.35, 1, 1, 1)

    gray = torch.rand(b, device=dev) < 0.05
    x[gray] = x[gray].mean(1, keepdim=True).expand(-1, 3, -1, -1)

    h = x.shape[-1]
    low = torch.rand(b, device=dev) < 0.3
    if low.any():
        s = int(h * float(np.random.uniform(0.4, 0.8)))
        x[low] = F.interpolate(F.interpolate(x[low], size=(s, s), mode="area"), size=(h, h), mode="bilinear",
                               align_corners=False)
    blur = torch.rand(b, device=dev) < 0.25
    if blur.any():
        k = torch.tensor([1.0, 2.0, 1.0], device=dev)
        k = (k[:, None] * k[None]) / 16
        x[blur] = F.conv2d(F.pad(x[blur], (1, 1, 1, 1), mode="replicate"), k.expand(3, 1, 3, 3), groups=3)
    x = x + torch.randn_like(x) * u(0, 0.04, 1, 1, 1)
    return x.clamp(0, 1)


def to_input(xb_uint8: torch.Tensor, input_px: int, mean, std, augment: bool = False) -> torch.Tensor:
    x = xb_uint8.permute(0, 3, 1, 2).float() / 255
    if augment:
        x = gpu_augment(x)
    if x.shape[-1] != input_px:
        x = F.interpolate(x, size=(input_px, input_px), mode="bilinear", align_corners=False)
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def sample_weights(y: np.ndarray, mode: str) -> np.ndarray:
    """Per-sample weights for re-balancing: 7 and 8 are much rarer than closed cells."""
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(float)
    if mode == "none":
        return np.ones(len(y))
    power = {"sqrt": 0.5, "inverse": 1.0}[mode]
    w = 1.0 / np.maximum(counts, 1) ** power
    return w[y]


# --------------------------------------------------------------- training
@dataclass
class TrainConfig:
    arch: str = "small_cnn"
    epochs: int = 15
    batch_size: int = 256
    lr: float | None = None
    weight_decay: float = 1e-4
    sampler: str = "sqrt"  # none | sqrt | inverse
    label_smoothing: float = 0.05
    pretrained: bool = True
    seed: int = 0
    device: str | None = None
    # fp16 mixed precision. Off by default: on some GPU/cuDNN combinations (seen on
    # a T600 with torch 2.16+cu132) the fp16 backward returns inf and nothing trains.
    amp: bool = False


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, input_px: int, mean, std, device, batch: int = 1024,
                  amp: bool = False) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(to_input(xb, input_px, mean, std))
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NUM_CLASSES), np.float32)


def train_classifier(cells_dir: str | Path, out_path: str | Path, cfg: TrainConfig) -> dict:
    cells_dir, out_path = Path(cells_dir), Path(out_path)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    d = ARCH_DEFAULTS[cfg.arch]
    lr = cfg.lr or d["lr"]
    tr, va, te = (load_cells(cells_dir / f"{s}.npz") for s in ("train", "val", "test"))

    model = build_model(cfg.arch, pretrained=cfg.pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    steps = max(1, len(tr["y"]) // cfg.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=cfg.epochs * steps, pct_start=0.15)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    weights = torch.from_numpy(sample_weights(tr["y"], cfg.sampler))
    X_tr = torch.from_numpy(tr["X"])
    y_tr = torch.from_numpy(tr["y"])

    params = {**asdict(cfg), "lr": lr, "input_px": d["input_px"], "n_params": n_params, "device": str(device),
              "train_cells": len(tr["y"]), "val_cells": len(va["y"]), "test_cells": len(te["y"]),
              "data_fingerprint": tracking.file_fingerprint([cells_dir / f"{s}.npz" for s in ("train", "val", "test")])}
    best_f1, best_state = -1.0, None
    with tracking.run(EXPERIMENT, cfg.arch, params, tags={"family": "neural"}):
        for epoch in range(cfg.epochs):
            model.train()
            t0, total = time.time(), 0.0
            order = torch.multinomial(weights, steps * cfg.batch_size, replacement=True)
            for i in range(steps):
                idx = order[i * cfg.batch_size:(i + 1) * cfg.batch_size]
                xb = to_input(X_tr[idx].to(device, non_blocking=True), d["input_px"], d["mean"], d["std"], augment=True)
                yb = y_tr[idx].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    loss = loss_fn(model(xb), yb)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.item()
            pv = predict_proba(model, va["X"], d["input_px"], d["mean"], d["std"], device, amp=use_amp)
            mv = evaluate(va["y"], pv, va["board_id"], va["kind"])
            import mlflow

            mlflow.log_metrics({"train_loss": total / steps, "epoch_seconds": time.time() - t0,
                                **scalar_metrics(mv, "val_")}, step=epoch)
            print(f"[{cfg.arch}] epoch {epoch + 1}/{cfg.epochs} loss {total / steps:.4f} "
                  f"val acc {mv['accuracy']:.4f} macro-F1 {mv['macro_f1']:.4f} boards {mv.get('board_accuracy', 0):.3f}")
            if mv["macro_f1"] > best_f1:
                best_f1 = mv["macro_f1"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        t0 = time.time()
        pt = predict_proba(model, te["X"], d["input_px"], d["mean"], d["std"], device, amp=use_amp)
        speed = len(te["y"]) / max(time.time() - t0, 1e-6)
        mt = evaluate(te["y"], pt, te["board_id"], te["kind"])
        mt["cells_per_second"] = speed
        log_to_mlflow(mt, "test_", f"{cfg.arch} - test")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"arch": cfg.arch, "input_px": d["input_px"], "mean": d["mean"], "std": d["std"],
                    "classes": CLASSES, "state_dict": best_state, "test_metrics": scalar_metrics(mt),
                    **cell_params(cells_dir)}, out_path)
        mlflow.log_artifact(str(out_path))
    return mt


def train_baseline(cells_dir: str | Path, out_path: str | Path, kind: str, seed: int = 0) -> dict:
    import mlflow

    cells_dir, out_path = Path(cells_dir), Path(out_path)
    tr, te = load_cells(cells_dir / "train.npz"), load_cells(cells_dir / "test.npz")
    clf = BASELINES[kind](seed=seed)
    params = {"arch": kind, "seed": seed, "train_cells": len(tr["y"]), "test_cells": len(te["y"]),
              "data_fingerprint": tracking.file_fingerprint([cells_dir / f"{s}.npz" for s in ("train", "test")])}
    with tracking.run(EXPERIMENT, kind, params, tags={"family": "baseline"}):
        t0 = time.time()
        clf.fit(tr["X"], tr["y"])
        mlflow.log_metric("fit_seconds", time.time() - t0)
        t0 = time.time()
        p = clf.predict_proba(te["X"])
        mt = evaluate(te["y"], p, te["board_id"], te["kind"])
        mt["cells_per_second"] = len(te["y"]) / max(time.time() - t0, 1e-6)
        log_to_mlflow(mt, "test_", f"{kind} - test")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        for k, v in cell_params(cells_dir).items():
            setattr(clf, k, v)
        clf.save(out_path)
        mlflow.log_artifact(str(out_path))
    return mt
