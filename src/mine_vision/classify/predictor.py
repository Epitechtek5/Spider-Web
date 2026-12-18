"""Load any trained cell classifier behind one interface: ``predict_proba(crops)``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..classes import CLASSES


class TorchCellClassifier:
    def __init__(self, path: str | Path, device: str | None = None):
        from .models import build_model

        ck = torch.load(path, map_location="cpu", weights_only=False)
        if list(ck["classes"]) != CLASSES:
            raise ValueError(f"{path}: trained with classes {ck['classes']}, expected {CLASSES}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = build_model(ck["arch"], pretrained=False).to(self.device).eval()
        self.model.load_state_dict(ck["state_dict"])
        self.input_px, self.mean, self.std = ck["input_px"], ck["mean"], ck["std"]
        self.name = ck["arch"]
        self.cell_px, self.margin = ck.get("cell_px", 32), ck.get("margin", 0.08)

    def predict_proba(self, crops: np.ndarray) -> np.ndarray:
        from .train import predict_proba

        return predict_proba(self.model, crops, self.input_px, self.mean, self.std, self.device)


def load_classifier(path: str | Path, device: str | None = None):
    path = Path(path)
    if path.suffix == ".pt":
        return TorchCellClassifier(path, device)
    if path.suffix in (".pkl", ".joblib"):
        import joblib

        obj = joblib.load(path)["obj"]
        obj.name = obj.kind
        return obj
    raise ValueError(f"unknown classifier file {path}")
