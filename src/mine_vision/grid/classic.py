"""Classic OpenCV grid detection: Canny + Hough + warpPerspective + periodicity.

1. Candidate quadrilaterals: Canny edges, a mask of Hough segments closed at
   several scales, contours → convex hull → 4-point polygon.
2. Each candidate is rectified (warpPerspective, with a margin around it).
3. Saturated edge profiles along x and y are periodic on a grid: the period
   comes from the autocorrelation, the phase from a comb filter, and the run
   of strong "teeth" gives the candidate grid lines.
4. 2-D check: a real column of cells also shows the horizontal grid lines
   (and vice versa); outer strips without them (frame, header, counters) are
   trimmed. A robust linear fit of the lines gives the borders → corners and
   rows/cols.
5. Best candidate = strongest, largest grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..geometry import quad_iou
from ..schema import order_corners


@dataclass
class GridDetection:
    corners: np.ndarray  # (4, 2) TL, TR, BR, BL in image pixels
    rows: int
    cols: int
    score: float

    def to_dict(self) -> dict:
        return {"corners": np.round(self.corners, 2).tolist(), "rows": self.rows, "cols": self.cols,
                "score": round(float(self.score), 4)}


# ------------------------------------------------------------- 1-D helpers
def _interp(p: np.ndarray, x) -> np.ndarray:
    return np.interp(x, np.arange(len(p)), p)


def _smooth(p: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.3:
        return p
    return cv2.GaussianBlur(p.reshape(1, -1).astype(np.float32), (0, 0), sigma).ravel()


def _maxfilt(p: np.ndarray, width: float) -> np.ndarray:
    k = max(1, int(width)) | 1
    return cv2.dilate(p.reshape(1, -1).astype(np.float32), np.ones((1, k), np.uint8)).ravel()


def _peak_near(p: np.ndarray, t: float, r: float) -> tuple[float, float]:
    """Sub-pixel position and value of the max of ``p`` in [t-r, t+r]."""
    lo, hi = max(0, int(np.floor(t - r))), min(len(p) - 1, int(np.ceil(t + r)))
    if hi <= lo:
        return t, 0.0
    i = lo + int(np.argmax(p[lo:hi + 1]))
    if 0 < i < len(p) - 1:
        a, b, c = p[i - 1], p[i], p[i + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
        return i + float(np.clip(off, -0.5, 0.5)), float(b)
    return float(i), float(p[i])


def _line_pos(p: np.ndarray, t: float, r: float) -> float:
    """Centre of the edges above half max near ``t`` (middle of a double edge)."""
    lo, hi = max(0, int(np.floor(t - r))), min(len(p) - 1, int(np.ceil(t + r)))
    if hi <= lo:
        return t
    seg = p[lo:hi + 1]
    m = seg.max()
    if m <= 0:
        return t
    idx = np.flatnonzero(seg >= 0.5 * m)
    return lo + (idx[0] + idx[-1]) / 2


def estimate_period(p: np.ndarray, min_period: float, max_period: float) -> float | None:
    """Grid period of a 1-D profile.

    Autocorrelation of the detrended profile; candidates are its local maxima,
    scored by the mean autocorrelation at the lag and its 2nd/3rd multiples
    (a real period repeats, a bevel or digit spacing does not).
    """
    n = len(p)
    k = max(3, int(2 * max_period) | 1)
    x = p - cv2.blur(p.reshape(1, -1).astype(np.float32), (k, 1), borderType=cv2.BORDER_REFLECT).ravel()
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    lo, hi = max(2, int(np.floor(min_period))), min(n - 2, int(np.ceil(max_period)))
    if hi <= lo:
        return None
    lags = [l for l in range(lo, hi + 1) if ac[l] >= ac[l - 1] and ac[l] >= ac[l + 1] and ac[l] > 0]
    if not lags:
        return None

    def score(l: float) -> float:
        ms = [m for m in (1, 2, 3) if m * l < n - 1]
        return float(np.mean(_interp(ac, np.array([m * l for m in ms]))))

    scored = sorted(((score(l), l) for l in lags), reverse=True)
    best_s, lag = scored[0]
    if best_s < 0.05:
        return None
    for k in (5, 4, 3, 2):  # prefer the fundamental over its multiples
        sub = [l for s_, l in scored if abs(l - lag / k) <= 1.5 and s_ >= 0.7 * best_s]
        if sub:
            lag = sub[0]
            break
    return _peak_near(ac, lag, 1.0)[0]


@dataclass
class _Lines:
    """Regularly spaced candidate grid lines along one axis."""

    teeth: np.ndarray  # predicted positions
    strength: np.ndarray  # line contrast vs. the middle of neighbouring cells
    strong: np.ndarray
    period: float
    k1: int  # first / last line of the board
    k2: int
    p: np.ndarray  # profile

    @property
    def n(self) -> int:
        return self.k2 - self.k1

    def borders(self) -> tuple[float, float]:
        """Border positions from a robust linear fit of the interior lines.

        Interior boundaries are exact (centre of a double edge for gapped
        tiles), the outer border of gapped tiles only has its inner edge.
        """
        r = max(1.0, self.period * 0.15)
        ks = np.array([k for k in range(self.k1 + 1, self.k2) if self.strong[k]])
        if len(ks) < 3:
            return _line_pos(self.p, self.teeth[self.k1], r), _line_pos(self.p, self.teeth[self.k2], r)
        pos = np.array([_line_pos(self.p, self.teeth[k], r) for k in ks])
        a, b = np.polyfit(ks, pos, 1)
        keep = np.abs(pos - (a * ks + b)) < 0.15 * self.period
        if keep.sum() >= 3:
            a, b = np.polyfit(ks[keep], pos[keep], 1)
        return a * self.k1 + b, a * self.k2 + b

    def score(self) -> float:
        s = self.strength[self.k1:self.k2 + 1]
        return float(s.mean() / (self.p.std() + 1e-6) * self.strong[self.k1:self.k2 + 1].mean())


def find_lines(p: np.ndarray, region: tuple[float, float], restrict: bool, expected: int | None = None,
               min_cells: int = 4, max_cells: int = 64, min_period: float = 5.0) -> _Lines | None:
    """Grid lines in a 1-D edge profile.

    ``region`` is where the quad says the board is. With ``restrict`` the
    lines must lie within it ± half a cell (the quad is already close to the
    board), otherwise the run may grow beyond it. ``expected`` forces the count.
    """
    L = len(p)
    lo_r, hi_r = region
    span = hi_r - lo_r
    period = span / expected if expected else \
        estimate_period(p, max(min_period, span / max_cells), span / min_cells)
    if not period or period < 3:
        return None
    # Tiles separated by a gap give a double edge per boundary: a max filter
    # merges them without lowering the peaks (a blur would).
    q = _maxfilt(p, 0.25 * period)
    phases = np.arange(0, period, 0.25)
    ks = np.arange(-1, int(L / period) + 2)
    comb = [np.mean(_interp(q, ph + ks * period)) for ph in phases]
    teeth = phases[int(np.argmax(comb))] + ks * period
    teeth = teeth[(teeth >= 0) & (teeth <= L - 1)]
    if len(teeth) < min_cells + 1:
        return None
    r = max(1.0, period * 0.15)
    peak = np.array([_peak_near(q, t, r)[1] for t in teeth])
    off = np.linspace(-0.1, 0.1, 5) * period
    valley = np.array([(_interp(p, t - period / 2 + off).mean() + _interp(p, t + period / 2 + off).mean()) / 2
                       for t in teeth])
    strength = peak - valley
    inside = (teeth >= lo_r - period * 0.5) & (teeth <= hi_r + period * 0.5)
    if inside.sum() < 2:
        return None
    ref = np.median(strength[inside])
    if ref <= 0:
        return None
    strong = strength >= 0.4 * ref

    if restrict:
        idx = np.flatnonzero(strong & inside)
        if len(idx) < 2:
            return None
        k1, k2 = int(idx[0]), int(idx[-1])
    else:  # contiguous run around the middle, one weak line tolerated
        mid = int(np.argmin(np.abs(teeth - (lo_r + hi_r) / 2)))

        def walk(step):
            k, last = mid, mid
            while 0 <= k + step < len(teeth):
                k += step
                if strong[k]:
                    last = k
                elif not (0 <= k + step < len(teeth) and strong[k + step]):
                    break
            return last

        k1, k2 = walk(-1), walk(+1)
    if expected and k2 - k1 != expected:
        k1 = int(np.clip(k1 - (expected - (k2 - k1)) // 2, 0, max(0, len(teeth) - 1 - expected)))
        k2 = min(len(teeth) - 1, k1 + expected)
    lines = _Lines(teeth, strength, strong, period, k1, k2, p)
    return lines if min_cells <= lines.n <= max_cells else None


# ------------------------------------------------------------ 2-D analysis
def _edge_maps(warped: np.ndarray, x_rng, y_rng):
    """Saturated gradient maps: a faint boundary present on every row
    (checkerboards) weighs as much as a strong edge, and digits/frames
    cannot dominate the projections."""
    f = cv2.GaussianBlur(warped.astype(np.float32), (0, 0), 0.8)
    gx = np.abs(cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)).sum(axis=2)
    gy = np.abs(cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)).sum(axis=2)
    y0, y1 = int(max(0, y_rng[0])), int(min(warped.shape[0], y_rng[1]))
    x0, x1 = int(max(0, x_rng[0])), int(min(warped.shape[1], x_rng[1]))
    t = float(np.percentile(np.concatenate([gx[y0:y1, x0:x1].ravel(), gy[y0:y1, x0:x1].ravel()]), 90)) + 1e-3
    return np.clip(gx / t, 0, 1), np.clip(gy / t, 0, 1)


def _strip_gridness(g: np.ndarray, across: _Lines, along: _Lines) -> np.ndarray:
    """For each strip between consecutive ``along`` lines, how well the
    perpendicular lines of ``across`` show up inside it.

    ``g`` responds to the ``across`` lines; its axis 0 runs along ``across``.
    """
    out = []
    pa = along.period
    r = max(1.0, across.period * 0.15)
    lines = across.teeth[across.k1:across.k2 + 1]
    for k in range(along.k1, along.k2):
        a0, a1 = int(along.teeth[k] + 0.2 * pa), int(along.teeth[k + 1] - 0.2 * pa)
        if a1 <= a0:
            out.append(0.0)
            continue
        prof = g[:, a0:a1].mean(axis=1)
        q = _maxfilt(prof, 0.25 * across.period)
        peak = np.array([_peak_near(q, t, r)[1] for t in lines])
        valley = (_interp(prof, lines - across.period / 2) + _interp(prof, lines + across.period / 2)) / 2
        out.append(float(np.mean(peak - valley)))
    return np.array(out)


def _trim(lines: _Lines, gridness: np.ndarray, min_cells: int = 4) -> None:
    """Drop outer strips whose cells do not look like cells (frame, header)."""
    ref = np.median(gridness)
    lo, hi = 0, len(gridness) - 1
    while hi - lo + 1 > min_cells and gridness[lo] < 0.5 * ref:
        lo += 1
    while hi - lo + 1 > min_cells and gridness[hi] < 0.5 * ref:
        hi -= 1
    lines.k2 = lines.k1 + hi + 1
    lines.k1 = lines.k1 + lo


def _quad_size(q: np.ndarray) -> tuple[float, float]:
    q = order_corners(q)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return w, h


def refine_quad(image: np.ndarray, quad: np.ndarray, rows: int | None = None, cols: int | None = None,
                restrict: bool = False, long_side: int = 1024, margin: float = 0.06) -> GridDetection | None:
    """Rectify ``quad``, find the grid inside, snap the corners to it and count cells."""
    quad = order_corners(quad)
    w, h = _quad_size(quad)
    if w < 10 or h < 10:
        return None
    s = long_side / max(w, h)
    W, H = w * s, h * s
    mx, my = W * margin + 4, H * margin + 4
    dst = np.array([[mx, my], [mx + W, my], [mx + W, my + H], [mx, my + H]], np.float32)
    hm = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(image, hm, (int(W + 2 * mx), int(H + 2 * my)), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    gx, gy = _edge_maps(warped, (mx, mx + W), (my, my + H))
    y0, y1, x0, x1 = int(my), int(my + H), int(mx), int(mx + W)
    px = _smooth(gx[y0:y1].mean(axis=0), 0.7)
    py = _smooth(gy[:, x0:x1].mean(axis=1), 0.7)
    lx = find_lines(px, (mx, mx + W), restrict, expected=cols)
    ly = find_lines(py, (my, my + H), restrict, expected=rows)
    if lx is None or ly is None:
        return None
    if not (rows and cols):
        for _ in range(2):  # 2-D consistency: trim columns, then rows, twice
            if not cols:
                _trim(lx, _strip_gridness(gy, ly, lx))
            if not rows:
                _trim(ly, _strip_gridness(gx.T, lx, ly))
    xs, xe = lx.borders()
    ys, ye = ly.borders()
    cw, ch = (xe - xs) / lx.n, (ye - ys) / ly.n
    if not 0.5 < cw / ch < 2.0:  # the warp is isotropic: this is the cell aspect ratio
        return None
    rect = np.array([[xs, ys], [xe, ys], [xe, ye], [xs, ye]], np.float32)
    corners = cv2.perspectiveTransform(rect.reshape(-1, 1, 2), np.linalg.inv(hm)).reshape(4, 2)
    score = min(lx.score(), ly.score()) * (lx.n * ly.n) ** 0.25
    return GridDetection(corners, ly.n, lx.n, score)


# ------------------------------------------------------------- candidates
def _to_quad(cnt: np.ndarray) -> np.ndarray | None:
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
        if len(approx) < 4:
            break
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)  # oriented bounding box


def candidate_quads(image: np.ndarray, max_side: int = 1000, max_candidates: int = 30) -> list[np.ndarray]:
    h0, w0 = image.shape[:2]
    s = min(1.0, max_side / max(h0, w0))
    img = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else image
    h, w = img.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    med = float(np.median(gray))
    edges = cv2.Canny(gray, max(10, 0.4 * med), max(30, 1.0 * med + 30))

    masks = [cv2.dilate(edges, np.ones((3, 3), np.uint8))]
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                            minLineLength=max(15, int(0.04 * min(h, w))), maxLineGap=4)
    if lines is not None:
        lm = np.zeros((h, w), np.uint8)
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            cv2.line(lm, (int(x1), int(y1)), (int(x2), int(y2)), 255, 2)
        for k in (5, 11, 25):
            masks.append(cv2.morphologyEx(lm, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)))

    quads: list[tuple[float, np.ndarray]] = []
    min_area = 0.01 * h * w
    for m in masks:
        contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cv2.convexHull(cnt)) < min_area:
                continue
            q = _to_quad(cnt)
            if q is not None and cv2.contourArea(q) >= min_area:
                quads.append((cv2.contourArea(q), q / s))
    quads.append((float(h * w), np.array([[0, 0], [w0, 0], [w0, h0], [0, h0]], np.float32)))

    kept: list[np.ndarray] = []
    for _, q in sorted(quads, key=lambda t: -t[0]):
        if all(quad_iou(q, k) < 0.95 for k in kept):
            kept.append(order_corners(q))
        if len(kept) >= max_candidates:
            break
    return kept


# -------------------------------------------------------------------- API
class ClassicGridDetector:
    """OpenCV-only detector. ``detect`` returns None when no grid is found."""

    name = "classic"

    def __init__(self, max_candidates: int = 30):
        self.max_candidates = max_candidates

    def detect(self, image: np.ndarray, rows: int | None = None, cols: int | None = None) -> GridDetection | None:
        best: GridDetection | None = None
        for q in candidate_quads(image, max_candidates=self.max_candidates):
            det = refine_quad(image, q, rows, cols, long_side=768)
            if det is None:
                continue
            det = refine_quad(image, det.corners, rows, cols, restrict=True) or det
            if best is None or det.score > best.score:
                best = det
        return best
