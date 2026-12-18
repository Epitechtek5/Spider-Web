"""MLflow helpers: one local tracking store for the whole project."""

from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

import mlflow

DEFAULT_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


def setup(experiment: str) -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(DEFAULT_URI)
    mlflow.set_experiment(experiment)


def file_fingerprint(paths: list[str | Path]) -> str:
    """Short hash of data files: ties a run to the exact dataset version."""
    h = hashlib.md5()
    for p in sorted(str(x) for x in paths):
        if Path(p).is_file():
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()[:12]


@contextmanager
def run(experiment: str, run_name: str, params: dict | None = None, tags: dict | None = None):
    setup(experiment)
    with mlflow.start_run(run_name=run_name) as r:
        if params:
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        if Path("dvc.lock").exists():
            mlflow.log_artifact("dvc.lock")  # exact data versions used for this run
        mlflow.set_tags(tags or {})
        yield r
