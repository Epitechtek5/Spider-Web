"""Command line: ``mine-vision <command> --help``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def _detector(name: str, weights: str | None):
    if name == "classic":
        from .grid.classic import ClassicGridDetector

        return ClassicGridDetector()
    if name == "yolo":
        from .grid.keypoints import KeypointGridDetector

        if not weights:
            sys.exit("--weights is required with --detector yolo")
        return KeypointGridDetector(weights)
    sys.exit(f"unknown detector {name}")


def cmd_generate(a):
    from .synth.generate import SynthConfig, generate_dataset

    cfg = SynthConfig(n_boards=a.n_boards, photo_frac=a.photo_frac, views_per_photo_board=a.views,
                      rare_boost=a.rare_boost, seed=a.seed)
    n = generate_dataset(a.out, cfg, workers=a.workers)
    print(f"{n} images written to {a.out}")


def cmd_split(a):
    from .dataset.split import make_splits, save_splits

    s = make_splits(a.roots, group=a.group, val=a.val, test=a.test,
                    holdout_sources=tuple(x for x in a.holdout_sources.split(",") if x), seed=a.seed)
    save_splits(s, a.out)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "cells"} for k, v in s["stats"].items()}, indent=1))


def cmd_cells(a):
    from .dataset.cells import build_cell_dataset

    s = build_cell_dataset(a.splits, a.out, out_px=a.px, margin=a.margin, jitter_copies=a.jitter_copies,
                           jitter=a.jitter, max_per_class=a.max_per_class, seed=a.seed)
    print(json.dumps(s, indent=1))


def cmd_train(a):
    from .classify.train import TrainConfig, train_baseline, train_classifier

    if a.arch in ("template", "histogram"):
        m = train_baseline(a.cells, a.out or f"models/{a.arch}.pkl", a.arch, seed=a.seed)
    else:
        cfg = TrainConfig(arch=a.arch, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, sampler=a.sampler,
                          pretrained=not a.no_pretrained, seed=a.seed, device=a.device, amp=a.amp)
        m = train_classifier(a.cells, a.out or f"models/{a.arch}.pt", cfg)
    from .classify.metrics import scalar_metrics

    sm = scalar_metrics(m)
    if a.metrics:
        Path(a.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(a.metrics).write_text(json.dumps(sm, indent=1))
    print(json.dumps({k: round(v, 4) for k, v in sm.items()}, indent=1))


def cmd_export_yolo(a):
    from .grid.keypoints import export_yolo_pose

    print(export_yolo_pose(a.splits, a.out, max_side=a.max_side))


def cmd_train_yolo(a):
    from .grid.keypoints import train_yolo_pose

    best = train_yolo_pose(a.data, model=a.model, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device)
    if a.copy_to:
        import shutil

        Path(a.copy_to).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, a.copy_to)
    print(best)


def cmd_eval_grid(a):
    from .grid.evaluate import evaluate_detector

    res = evaluate_detector(_detector(a.detector, a.weights), a.splits, split=a.split, limit=a.limit,
                            known_dims=a.known_dims)
    res = {g: {k: round(float(v), 4) for k, v in m.items()} for g, m in res.items()}
    if a.metrics:
        Path(a.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(a.metrics).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_predict(a):
    from .classify.predictor import load_classifier
    from .io_utils import read_rgb, write_rgb
    from .pipeline import BoardReader, BoardNotFound, draw_result

    reader = BoardReader(_detector(a.detector, a.weights), load_classifier(a.classifier))
    img = read_rgb(a.image)
    try:
        res = reader.read(img, a.rows, a.cols)
    except BoardNotFound as e:
        sys.exit(str(e))
    txt = json.dumps(res, indent=None if a.compact else 1)
    if a.out:
        Path(a.out).write_text(txt)
    else:
        print(txt)
    if a.viz:
        write_rgb(a.viz, draw_result(img, res))


def cmd_annotate(a):
    from .dataset.annotate import Annotator

    clf = None
    if a.classifier:
        from .classify.predictor import load_classifier

        clf = load_classifier(a.classifier)
    Annotator(a.folder, source=a.source, classifier=clf, redo=a.redo).run()


def main(argv=None):
    p = argparse.ArgumentParser(prog="mine-vision", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="synthetic boards with ground truth")
    g.add_argument("--out", default="data/synthetic")
    g.add_argument("--n-boards", type=int, default=1000)
    g.add_argument("--photo-frac", type=float, default=0.5)
    g.add_argument("--views", type=int, default=2, help="photos per photographed board")
    g.add_argument("--rare-boost", type=float, default=0.35)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--workers", type=int, default=None)
    g.set_defaults(func=cmd_generate)

    g = sub.add_parser("split", help="group-aware train/val/test split")
    g.add_argument("--roots", nargs="+", default=["data/synthetic", "data/real"])
    g.add_argument("--out", default="data/splits.json")
    g.add_argument("--group", choices=["board", "source"], default="board")
    g.add_argument("--val", type=float, default=0.15)
    g.add_argument("--test", type=float, default=0.15)
    g.add_argument("--holdout-sources", default="", help="comma-separated sources forced into test")
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=cmd_split)

    g = sub.add_parser("cells", help="cut annotated boards into labelled cell crops")
    g.add_argument("--splits", default="data/splits.json")
    g.add_argument("--out", default="data/cells")
    g.add_argument("--px", type=int, default=32)
    g.add_argument("--margin", type=float, default=0.08)
    g.add_argument("--jitter-copies", type=int, default=1)
    g.add_argument("--jitter", type=float, default=0.15)
    g.add_argument("--max-per-class", type=int, default=12)
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=cmd_cells)

    g = sub.add_parser("train", help="train a cell classifier (tracked in MLflow)")
    g.add_argument("--arch", required=True,
                   choices=["template", "histogram", "small_cnn", "mobilenet_v3_small", "mobilenet_v3_large",
                            "efficientnet_b0"])
    g.add_argument("--cells", default="data/cells")
    g.add_argument("--out", default=None)
    g.add_argument("--epochs", type=int, default=15)
    g.add_argument("--batch-size", type=int, default=256)
    g.add_argument("--lr", type=float, default=None)
    g.add_argument("--sampler", choices=["none", "sqrt", "inverse"], default="sqrt")
    g.add_argument("--no-pretrained", action="store_true")
    g.add_argument("--amp", action="store_true", help="fp16 mixed precision (check that it trains on your GPU)")
    g.add_argument("--device", default=None)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--metrics", default=None, help="write test metrics as JSON (for DVC)")
    g.set_defaults(func=cmd_train)

    g = sub.add_parser("export-yolo", help="export the splits as an ultralytics pose dataset")
    g.add_argument("--splits", default="data/splits.json")
    g.add_argument("--out", default="data/yolo_pose")
    g.add_argument("--max-side", type=int, default=1024)
    g.set_defaults(func=cmd_export_yolo)

    g = sub.add_parser("train-yolo", help="train the YOLO-pose corner detector")
    g.add_argument("--data", default="data/yolo_pose/data.yaml")
    g.add_argument("--model", default="yolo11n-pose.pt")
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument("--imgsz", type=int, default=640)
    g.add_argument("--batch", type=int, default=16)
    g.add_argument("--device", default=None)
    g.add_argument("--copy-to", default="models/board_pose.pt")
    g.set_defaults(func=cmd_train_yolo)

    g = sub.add_parser("eval-grid", help="evaluate a grid detector on a split (MLflow)")
    g.add_argument("--detector", choices=["classic", "yolo"], default="classic")
    g.add_argument("--weights", default=None)
    g.add_argument("--splits", default="data/splits.json")
    g.add_argument("--split", default="test")
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--known-dims", action="store_true", help="give rows/cols to the detector")
    g.add_argument("--metrics", default=None)
    g.set_defaults(func=cmd_eval_grid)

    g = sub.add_parser("predict", help="read a board: JSON {rows, cols, cells:[{row, col, classe, proba}]}")
    g.add_argument("image")
    g.add_argument("--classifier", required=True, help=".pt (CNN) or .pkl (baseline)")
    g.add_argument("--detector", choices=["classic", "yolo"], default="classic")
    g.add_argument("--weights", default=None, help="YOLO-pose weights")
    g.add_argument("--rows", type=int, default=None)
    g.add_argument("--cols", type=int, default=None)
    g.add_argument("--out", default=None)
    g.add_argument("--viz", default=None, help="save an annotated image")
    g.add_argument("--compact", action="store_true")
    g.set_defaults(func=cmd_predict)

    g = sub.add_parser("annotate", help="annotate real captures (GUI)")
    g.add_argument("folder")
    g.add_argument("--source", default=None, help="default: folder name")
    g.add_argument("--classifier", default=None, help="pre-fill the cells with this model")
    g.add_argument("--redo", action="store_true")
    g.set_defaults(func=cmd_annotate)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
