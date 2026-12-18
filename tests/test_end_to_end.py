"""Tiny end-to-end run through the CLI: generate → split → cells → train (baseline) → predict."""

import json

import numpy as np

from mine_vision.cli import main


def test_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    import mine_vision.tracking as tracking

    monkeypatch.setattr(tracking, "DEFAULT_URI", f"sqlite:///{tmp_path}/mlflow.db")

    main(["generate", "--out", "data/synthetic", "--n-boards", "24", "--workers", "1", "--photo-frac", "0.3"])
    main(["split", "--roots", "data/synthetic", "--out", "data/splits.json", "--val", "0.2", "--test", "0.2"])
    splits = json.loads((tmp_path / "data/splits.json").read_text())
    assert splits["train"] and splits["test"]
    main(["cells", "--splits", "data/splits.json", "--out", "data/cells"])
    with np.load(tmp_path / "data/cells/train.npz") as d:
        assert d["X"].shape[1:] == (32, 32, 3) and len(d["X"]) == len(d["y"])
    main(["train", "--arch", "template", "--cells", "data/cells", "--out", "models/template.pkl",
          "--metrics", "metrics/template.json"])
    m = json.loads((tmp_path / "metrics/template.json").read_text())
    assert 0 <= m["accuracy"] <= 1

    from mine_vision.schema import BoardAnnotation, image_path

    jp = next(p for s in ("test", "val", "train") for p in splits[s] if p.endswith("_s.json"))
    ann = BoardAnnotation.load(jp)
    main(["predict", str(image_path(jp, ann)), "--classifier", "models/template.pkl", "--out", "pred.json",
          "--rows", str(ann.rows), "--cols", str(ann.cols)])
    pred = json.loads((tmp_path / "pred.json").read_text())
    assert (pred["rows"], pred["cols"]) == (ann.rows, ann.cols)
    assert len(pred["cells"]) == ann.rows * ann.cols
