"""Evaluation shared by every cell classifier (baselines and CNNs)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from ..classes import CLASSES, NUM_CLASSES, RARE_CLASSES


def evaluate(y_true: np.ndarray, proba: np.ndarray, board_id: np.ndarray | None = None,
             kind: np.ndarray | None = None) -> dict:
    """Cell metrics + board-level accuracy (a board is right only if all its cells are)."""
    y_pred = proba.argmax(1)
    labels = list(range(NUM_CLASSES))
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None,
                                                      zero_division=0)
    present = support > 0
    m = {
        "accuracy": float((y_pred == y_true).mean()) if len(y_true) else 0.0,
        "macro_f1": float(f[present].mean()) if present.any() else 0.0,
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
    }
    for i, c in enumerate(CLASSES):
        if support[i]:
            m[f"f1_{c}"] = float(f[i])
            m[f"recall_{c}"] = float(r[i])
    rare = [CLASSES.index(c) for c in RARE_CLASSES if support[CLASSES.index(c)]]
    if rare:
        m["rare_678_recall"] = float(np.mean([r[i] for i in rare]))
    if board_id is not None and len(board_id):
        ok = defaultdict(lambda: True)
        for b, t, pr in zip(board_id, y_true, y_pred):
            ok[b] &= bool(t == pr)
        m["board_accuracy"] = float(np.mean(list(ok.values())))
    if kind is not None and len(kind):
        for k in np.unique(kind):
            sel = kind == k
            m[f"accuracy_{k}"] = float((y_pred[sel] == y_true[sel]).mean())
    conf = proba.max(1)
    m["mean_confidence"] = float(conf.mean()) if len(conf) else 0.0
    m["_confusion"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return m


def scalar_metrics(m: dict, prefix: str = "") -> dict:
    return {f"{prefix}{k}": v for k, v in m.items() if not k.startswith("_") and isinstance(v, (int, float))}


def confusion_figure(cm: list[list[int]], title: str = ""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES), CLASSES, rotation=45)
    ax.set_yticks(range(NUM_CLASSES), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def log_to_mlflow(m: dict, prefix: str, title: str) -> None:
    import json

    import mlflow

    mlflow.log_metrics(scalar_metrics(m, prefix))
    mlflow.log_figure(confusion_figure(m["_confusion"], title), f"{prefix}confusion.png")
    mlflow.log_text(json.dumps(m, indent=1), f"{prefix}metrics.json")
