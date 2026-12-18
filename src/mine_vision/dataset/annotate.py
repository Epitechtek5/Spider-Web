"""Annotation tool for real captures (OpenCV window).

    mine-vision annotate data/real/<source> [--classifier models/small_cnn.pt]

Step 1 - corners and dimensions (proposed by the classic detector)
    drag a corner with the mouse      click to add corners when fewer than 4
    d  auto-detect again              x  clear corners
    j / k  rows - / +                 h / l  cols - / +
    g  re-count rows/cols from the corners (and snap them to the grid)
    t  toggle kind screenshot/photo   ENTER  go to the cells
    w  save corners only (no cells)   n / p  next / previous image   q  quit

Step 2 - cells (pre-filled by --classifier if given; orange = low confidence)
    brush: 0-8 digits, c closed, f flag, m mine; left click / drag paints
    s  save and next image            b  back to step 1    q  quit

Files: ``<board>__<view>.jpg`` share the board ``<board>`` (several photos of
the same game state), otherwise the board is the file stem. The JSON is
written next to the image.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..classes import CLASSES
from ..geometry import warp_board
from ..grid.classic import ClassicGridDetector, refine_quad
from ..io_utils import read_rgb
from ..schema import BoardAnnotation, order_corners

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
KEY_CLASS = {ord(str(d)): str(d) for d in range(9)} | {ord("c"): "closed", ord("f"): "flag", ord("m"): "mine"}
WIN = "mine-vision annotate"
MAX_W, MAX_H = 1400, 900
CELL_VIEW = 36


def _board_id(path: Path, source: str) -> str:
    return f"{source}/{path.stem.split('__')[0]}"


def _default_kind(path: Path) -> str:
    return "photo" if path.suffix.lower() in (".jpg", ".jpeg") else "screenshot"


class Annotator:
    def __init__(self, folder: str | Path, source: str | None = None, classifier=None, redo: bool = False):
        self.folder = Path(folder)
        self.source = source or self.folder.name
        self.classifier = classifier
        self.images = sorted(p for p in self.folder.iterdir() if p.suffix.lower() in IMG_EXT)
        if not redo:  # start with images without cells
            todo = [p for p in self.images if not self._has_cells(p)]
            self.images = todo + [p for p in self.images if p not in todo]
        self.detector = ClassicGridDetector()
        self.drag = None

    @staticmethod
    def _has_cells(p: Path) -> bool:
        j = p.with_suffix(".json")
        return j.exists() and BoardAnnotation.load(j).cells is not None

    # ------------------------------------------------------------- main loop
    def run(self) -> None:
        if not self.images:
            print(f"no image in {self.folder}")
            return
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        i = 0
        while 0 <= i < len(self.images):
            step = self.annotate(self.images[i])
            if step == "quit":
                break
            i += 1 if step == "next" else -1 if i > 0 else 0
        cv2.destroyAllWindows()

    def annotate(self, path: Path) -> str:
        img = read_rgb(path)
        jpath = path.with_suffix(".json")
        ann = BoardAnnotation.load(jpath) if jpath.exists() else None
        st = {"corners": [list(map(float, p)) for p in ann.corners] if ann else [],
              "rows": ann.rows if ann else 9, "cols": ann.cols if ann else 9,
              "kind": ann.kind if ann else _default_kind(path), "cells": ann.cells if ann else None}
        if not st["corners"]:
            self._autodetect(img, st)
        while True:
            r = self.corners_step(path, img, st)
            if r != "cells":
                if r == "save_corners":
                    self._save(path, st, with_cells=False)
                    return "next"
                return r
            r = self.cells_step(path, img, st)
            if r == "back":
                continue
            return r

    def _autodetect(self, img, st) -> None:
        det = self.detector.detect(img)
        if det is not None:
            st["corners"] = det.corners.tolist()
            st["rows"], st["cols"] = det.rows, det.cols

    def _save(self, path: Path, st: dict, with_cells: bool) -> None:
        ann = BoardAnnotation(image=path.name, source=self.source, board_id=_board_id(path, self.source),
                              kind=st["kind"], corners=order_corners(np.array(st["corners"])).tolist(),
                              rows=st["rows"], cols=st["cols"], cells=st["cells"] if with_cells else None)
        ann.save(path.with_suffix(".json"))
        print(f"saved {path.with_suffix('.json')}")

    # ---------------------------------------------------------- step 1
    def corners_step(self, path: Path, img: np.ndarray, st: dict) -> str:
        s = min(1.0, MAX_W / img.shape[1], MAX_H / img.shape[0])
        base = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

        def on_mouse(ev, x, y, flags, _):
            pts = st["corners"]
            if ev == cv2.EVENT_LBUTTONDOWN:
                if pts:
                    d = [np.hypot(px * s - x, py * s - y) for px, py in pts]
                    if min(d) < 15:
                        self.drag = int(np.argmin(d))
                        return
                if len(pts) < 4:
                    pts.append([x / s, y / s])
            elif ev == cv2.EVENT_MOUSEMOVE and self.drag is not None:
                pts[self.drag] = [x / s, y / s]
            elif ev == cv2.EVENT_LBUTTONUP:
                self.drag = None

        cv2.setMouseCallback(WIN, on_mouse)
        while True:
            view = base.copy()
            pts = st["corners"]
            for px, py in pts:
                cv2.circle(view, (int(px * s), int(py * s)), 6, (255, 0, 255), 2)
            if len(pts) == 4:
                self._draw_grid(view, order_corners(np.array(pts)) * s, st["rows"], st["cols"])
            info = f"{path.name}  [{st['kind']}]  rows {st['rows']} (j/k)  cols {st['cols']} (h/l)  " \
                   f"ENTER cells | g recount | d detect | w save corners | n/p | q"
            self._text(view, info)
            cv2.imshow(WIN, cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
            k = cv2.waitKey(20) & 0xFF
            if k == 255:
                continue
            if k == ord("q"):
                return "quit"
            if k == ord("n"):
                return "next"
            if k == ord("p"):
                return "prev"
            if k == ord("x"):
                st["corners"] = []
            elif k == ord("d"):
                self._autodetect(img, st)
            elif k == ord("t"):
                st["kind"] = "photo" if st["kind"] == "screenshot" else "screenshot"
            elif k in (ord("j"), ord("k"), ord("h"), ord("l")):
                key = "rows" if k in (ord("j"), ord("k")) else "cols"
                st[key] = max(1, st[key] + (1 if k in (ord("k"), ord("l")) else -1))
                st["cells"] = None
            elif k == ord("g") and len(pts) == 4:
                det = refine_quad(img, np.array(pts), restrict=True)
                if det is not None:
                    st["corners"], st["rows"], st["cols"] = det.corners.tolist(), det.rows, det.cols
                    st["cells"] = None
            elif k == ord("w") and len(pts) == 4:
                return "save_corners"
            elif k in (13, 10) and len(pts) == 4:
                return "cells"

    # ---------------------------------------------------------- step 2
    def _predict(self, img, st) -> tuple[list[list[str]], np.ndarray]:
        rows, cols = st["rows"], st["cols"]
        conf = np.ones((rows, cols))
        if self.classifier is None:
            return [["closed"] * cols for _ in range(rows)], conf
        from ..geometry import extract_cells

        px = getattr(self.classifier, "cell_px", 32)
        crops = extract_cells(img, np.array(st["corners"]), rows, cols, out_px=px,
                              margin=getattr(self.classifier, "margin", 0.08))
        proba = self.classifier.predict_proba(crops.reshape(-1, px, px, 3))
        lab = np.array(CLASSES)[proba.argmax(1)].reshape(rows, cols).tolist()
        return lab, proba.max(1).reshape(rows, cols)

    def cells_step(self, path: Path, img: np.ndarray, st: dict) -> str:
        rows, cols = st["rows"], st["cols"]
        if st["cells"] is None or len(st["cells"]) != rows or len(st["cells"][0]) != cols:
            st["cells"], conf = self._predict(img, st)
        else:
            conf = np.ones((rows, cols))
        cv_ = max(12, min(CELL_VIEW, MAX_W // cols, (MAX_H - 30) // rows))
        board = warp_board(img, np.array(st["corners"]), rows, cols, cell_px=cv_)
        brush = {"v": "closed", "down": False}

        def paint(x, y):
            r, c = y // cv_, x // cv_
            if 0 <= r < rows and 0 <= c < cols:
                st["cells"][r][c] = brush["v"]
                conf[r, c] = 1.0

        def on_mouse(ev, x, y, flags, _):
            if ev == cv2.EVENT_LBUTTONDOWN:
                brush["down"] = True
                paint(x, y)
            elif ev == cv2.EVENT_MOUSEMOVE and brush["down"]:
                paint(x, y)
            elif ev == cv2.EVENT_LBUTTONUP:
                brush["down"] = False

        cv2.setMouseCallback(WIN, on_mouse)
        while True:
            view = np.full((rows * cv_ + 30, max(cols * cv_, 700), 3), 40, np.uint8)
            view[:rows * cv_, :cols * cv_] = board
            for r in range(rows):
                for c in range(cols):
                    x, y = c * cv_, r * cv_
                    lab = st["cells"][r][c]
                    col = (255, 140, 0) if conf[r, c] < 0.9 else (255, 0, 255)
                    cv2.rectangle(view, (x, y), (x + cv_ - 1, y + cv_ - 1), col, 2 if conf[r, c] < 0.9 else 1)
                    txt = {"closed": "", "flag": "F", "mine": "M", "0": "."}.get(lab, lab)
                    cv2.putText(view, txt, (x + 2, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
            self._text(view, f"brush: {brush['v']}  (0-8 c f m)   s save+next | b back | q quit", y=rows * cv_ + 20)
            cv2.imshow(WIN, cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
            k = cv2.waitKey(20) & 0xFF
            if k == 255:
                continue
            if k in KEY_CLASS:
                brush["v"] = KEY_CLASS[k]
            elif k == ord("s"):
                self._save(path, st, with_cells=True)
                return "next"
            elif k == ord("b"):
                return "back"
            elif k == ord("q"):
                return "quit"

    # ---------------------------------------------------------- drawing
    @staticmethod
    def _draw_grid(view, quad, rows, cols) -> None:
        src = np.array([[0, 0], [cols, 0], [cols, rows], [0, rows]], np.float32)
        hm = cv2.getPerspectiveTransform(src, quad.astype(np.float32))

        def P(x, y):
            return tuple(int(v) for v in cv2.perspectiveTransform(np.array([[[x, y]]], np.float32), hm)[0, 0])

        for r in range(rows + 1):
            cv2.line(view, P(0, r), P(cols, r), (0, 255, 0) if r in (0, rows) else (255, 0, 255), 1, cv2.LINE_AA)
        for c in range(cols + 1):
            cv2.line(view, P(c, 0), P(c, rows), (0, 255, 0) if c in (0, cols) else (255, 0, 255), 1, cv2.LINE_AA)

    @staticmethod
    def _text(view, txt, y=20) -> None:
        cv2.putText(view, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
