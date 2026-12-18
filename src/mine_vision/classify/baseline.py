"""Non-learned / shallow baselines.

- ``TemplateClassifier``: normalised cross-correlation against a few templates
  per class (k-means centres, because one mean template per class would be a
  blur of every theme).
- ``HistogramClassifier``: HSV colour histograms (centre + border regions,
  Hellinger-normalised) and a k-nearest-neighbours vote.
"""

from __future__ import annotations

import cv2
import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import KNeighborsClassifier

from ..classes import NUM_CLASSES


def _balanced_subsample(y: np.ndarray, per_class: int, rng: np.random.Generator) -> np.ndarray:
    idx = []
    for c in np.unique(y):
        cidx = np.flatnonzero(y == c)
        idx.append(rng.choice(cidx, min(per_class, len(cidx)), replace=False))
    return np.concatenate(idx)


def _softmax(z: np.ndarray, t: float) -> np.ndarray:
    z = z * t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class TemplateClassifier:
    kind = "template"

    def __init__(self, size: int = 16, templates_per_class: int = 12, temperature: float = 20.0, seed: int = 0):
        self.size, self.k, self.t, self.seed = size, templates_per_class, temperature, seed
        self.templates: np.ndarray | None = None  # (T, D)
        self.template_cls: np.ndarray | None = None

    def _feat(self, X: np.ndarray) -> np.ndarray:
        x = np.stack([cv2.resize(c, (self.size, self.size), interpolation=cv2.INTER_AREA) for c in X])
        x = x.reshape(len(X), -1).astype(np.float32)
        x -= x.mean(1, keepdims=True)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)

    def fit(self, X: np.ndarray, y: np.ndarray, max_per_class: int = 4000) -> "TemplateClassifier":
        rng = np.random.default_rng(self.seed)
        idx = _balanced_subsample(y, max_per_class, rng)
        f, yy = self._feat(X[idx]), y[idx]
        temps, cls = [], []
        for c in range(NUM_CLASSES):
            fc = f[yy == c]
            if len(fc) == 0:
                continue
            k = min(self.k, len(fc))
            centres = MiniBatchKMeans(k, random_state=self.seed, n_init=3).fit(fc).cluster_centers_ if k > 1 else fc
            centres = centres / (np.linalg.norm(centres, axis=1, keepdims=True) + 1e-6)
            temps.append(centres)
            cls += [c] * len(centres)
        self.templates, self.template_cls = np.concatenate(temps).astype(np.float32), np.array(cls)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        ncc = self._feat(X) @ self.templates.T  # (N, T)
        score = np.full((len(X), NUM_CLASSES), -1.0, np.float32)
        for c in np.unique(self.template_cls):
            score[:, c] = ncc[:, self.template_cls == c].max(1)
        return _softmax(score, self.t)

    def save(self, path) -> None:
        joblib.dump({"kind": self.kind, "obj": self}, path)


class HistogramClassifier:
    kind = "histogram"

    def __init__(self, bins=(12, 4, 4), k: int = 9, seed: int = 0):
        self.bins, self.k, self.seed = bins, k, seed
        self.knn: KNeighborsClassifier | None = None

    def _hist(self, crop: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        h, w = hsv.shape[:2]
        centre = np.zeros((h, w), np.uint8)
        centre[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 1
        feats = []
        for m in (centre, 1 - centre):
            hist = cv2.calcHist([hsv], [0, 1, 2], m, list(self.bins), [0, 180, 0, 256, 0, 256]).ravel()
            feats.append(np.sqrt(hist / max(hist.sum(), 1)))  # Hellinger
        return np.concatenate(feats)

    def _feat(self, X: np.ndarray) -> np.ndarray:
        return np.stack([self._hist(c) for c in X]).astype(np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray, max_per_class: int = 4000) -> "HistogramClassifier":
        idx = _balanced_subsample(y, max_per_class, np.random.default_rng(self.seed))
        self.knn = KNeighborsClassifier(self.k, weights="distance", n_jobs=-1).fit(self._feat(X[idx]), y[idx])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros((len(X), NUM_CLASSES), np.float32)
        out[:, self.knn.classes_] = self.knn.predict_proba(self._feat(X))
        return out

    def save(self, path) -> None:
        joblib.dump({"kind": self.kind, "obj": self}, path)


BASELINES = {"template": TemplateClassifier, "histogram": HistogramClassifier}
