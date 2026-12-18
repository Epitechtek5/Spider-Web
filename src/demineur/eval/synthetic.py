"""Générateur synthétique de captures/photos de démineur + modèle de vision de référence.

Sert exclusivement à tester la chaîne de métriques, la robustesse, la non-régression et la CI
tant que les modèles de P1 et les vraies captures/photos ne sont pas encore dans le dépôt.
"""
from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np

from ..schema import BoardState, Geometry
from .golden_set import Point2D

# Palette inspirée du démineur de Google (BGR pour OpenCV)
BG_COLOR = (238, 240, 242)
HIDDEN_LIGHT = (81, 215, 170)   # #aad751
HIDDEN_DARK = (73, 209, 162)    # #a2d149
REVEALED_LIGHT = (159, 194, 229)  # #e5c29f
REVEALED_DARK = (153, 184, 215)   # #d7b899
FLAG_COLOR = (7, 54, 242)       # rouge vif
MINE_COLOR = (30, 30, 30)

DIGIT_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "1": (210, 118, 25),   # bleu
    "2": (60, 142, 56),    # vert
    "3": (47, 47, 211),    # rouge
    "4": (162, 31, 123),   # violet
    "5": (0, 143, 255),    # orange
    "6": (167, 151, 0),    # cyan foncé
    "7": (66, 66, 66),     # gris foncé
    "8": (120, 120, 120),  # gris clair
}


def render_board_image(
    state: BoardState,
    *,
    canvas_size: tuple[int, int] = (520, 420),
    source: str = "capture",
    seed: int = 0,
    perspective_strength: float = 0.0,
) -> tuple[bytes, list[Point2D]]:
    """Rend un `BoardState` en PNG et renvoie `(png_bytes, corners_tl_tr_br_bl)`.

    Si `perspective_strength > 0` (ex: `0.04` pour une photo prise de biais), applique une
    homographie projective déterministe et projette exactement les 4 coins de vérité terrain.
    """
    w, h = canvas_size
    g = state.geometry or Geometry(x0=40, y0=40, cell=34)
    cell = int(round(g.cell))
    x0 = int(round(g.x0))
    y0 = int(round(g.y0))

    img = np.full((h, w, 3), BG_COLOR, dtype=np.uint8)

    for r in range(state.rows):
        for c in range(state.cols):
            ch = state.grid[r][c]
            cx1 = x0 + c * cell
            cy1 = y0 + r * cell
            cx2 = cx1 + cell
            cy2 = cy1 + cell
            is_even = (r + c) % 2 == 0

            if ch in ("?", "F"):
                bg = HIDDEN_LIGHT if is_even else HIDDEN_DARK
            else:
                bg = REVEALED_LIGHT if is_even else REVEALED_DARK
            cv2.rectangle(img, (cx1, cy1), (cx2, cy2), bg, thickness=-1)

            if ch == "F":
                # Mât + fanion rouge
                pole_x = cx1 + cell // 2
                cv2.line(img, (pole_x, cy1 + 6), (pole_x, cy2 - 6), (50, 50, 50), 2)
                pts = np.array(
                    [
                        [pole_x, cy1 + 6],
                        [pole_x + cell // 3, cy1 + cell // 3],
                        [pole_x, cy1 + cell // 2],
                    ],
                    dtype=np.int32,
                )
                cv2.fillPoly(img, [pts], FLAG_COLOR)
            elif ch == "*":
                cv2.circle(
                    img,
                    (cx1 + cell // 2, cy1 + cell // 2),
                    max(4, cell // 4),
                    MINE_COLOR,
                    thickness=-1,
                )
            elif ch in DIGIT_COLORS_BGR:
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = cell / 42.0
                thickness = max(2, cell // 14)
                (tw, th), _ = cv2.getTextSize(ch, font, scale, thickness)
                tx = cx1 + (cell - tw) // 2
                ty = cy1 + (cell + th) // 2
                cv2.putText(
                    img, ch, (tx, ty), font, scale, DIGIT_COLORS_BGR[ch], thickness, cv2.LINE_AA
                )

    corners: list[Point2D] = [
        (float(x0), float(y0)),
        (float(x0 + state.cols * cell), float(y0)),
        (float(x0 + state.cols * cell), float(y0 + state.rows * cell)),
        (float(x0), float(y0 + state.rows * cell)),
    ]

    if perspective_strength > 0.0:
        rng_p = np.random.default_rng(seed + 999)
        src_quad = np.array(
            [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
            dtype=np.float32,
        )
        max_dx = w * perspective_strength
        max_dy = h * perspective_strength
        jitter = np.array(
            [
                [rng_p.uniform(0.0, max_dx), rng_p.uniform(0.0, max_dy)],
                [-rng_p.uniform(0.0, max_dx), rng_p.uniform(0.0, max_dy)],
                [-rng_p.uniform(0.0, max_dx), -rng_p.uniform(0.0, max_dy)],
                [rng_p.uniform(0.0, max_dx), -rng_p.uniform(0.0, max_dy)],
            ],
            dtype=np.float32,
        )
        dst_quad = src_quad + jitter
        homography = cv2.getPerspectiveTransform(src_quad, dst_quad)
        img = cv2.warpPerspective(
            img,
            homography,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=BG_COLOR,
        )
        pts_in = np.array(corners, dtype=np.float32).reshape(-1, 1, 2)
        pts_out = cv2.perspectiveTransform(pts_in, homography).reshape(-1, 2)
        corners = [(float(px), float(py)) for px, py in pts_out]

    if source == "photo":
        # Simule une photo d'écran : léger bruit capteur, vignette/éclairage et flou léger
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, 5.0, img.shape)
        yy, xx = np.mgrid[0:h, 0:w]
        grad = 1.0 + 0.08 * ((xx / max(1, w)) - 0.5) - 0.06 * ((yy / max(1, h)) - 0.5)
        img_f = img.astype(np.float32) * grad[:, :, None] + noise
        img = np.clip(img_f, 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0.5)

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Échec d'encodage PNG")
    return buf.tobytes(), corners


def _decode_png(png: bytes) -> np.ndarray:
    arr = np.frombuffer(png, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Octets PNG invalides ou image illisible")
    return img


class SyntheticReferenceVision:
    """Modèle de vision de référence (OpenCV) pour les images rendues par `render_board_image`.

    Permet d'exécuter de vrais tests de métriques, de robustesse et de non-régression sur des
    octets PNG avant l'intégration des modèles de P1.
    """

    def __init__(self, cell_size: int = 34):
        self.cell_size = cell_size
        self._templates = self._build_digit_templates(cell_size)

    @staticmethod
    def _build_digit_templates(cell: int) -> dict[str, np.ndarray]:
        templates: dict[str, np.ndarray] = {}
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = cell / 42.0
        thickness = max(2, cell // 14)
        for digit in "12345678":
            canvas = np.zeros((cell, cell), dtype=np.uint8)
            (tw, th), _ = cv2.getTextSize(digit, font, scale, thickness)
            tx = (cell - tw) // 2
            ty = (cell + th) // 2
            cv2.putText(canvas, digit, (tx, ty), font, scale, 255, thickness, cv2.LINE_AA)
            templates[digit] = canvas
        return templates

    def _detect_board_bbox(self, img: np.ndarray) -> tuple[int, int, int, int]:
        # Fond neutre gris clair (saturation faible), plateau coloré (vert ou beige)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = (hsv[:, :, 1] > 35).astype(np.uint8) * 255
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        ys, xs = np.where(mask > 0)
        if xs.size == 0 or ys.size == 0:
            raise ValueError("Impossible de détecter le plateau dans l'image")
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        return x1, y1, x2, y2

    def _classify_cell(self, patch: np.ndarray) -> str:
        ph, pw = patch.shape[:2]
        if ph < 8 or pw < 8:
            return "?"
        inner = patch[3:-3, 3:-3] if ph > 10 and pw > 10 else patch
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        # Vert = case cachée / drapeau (hue OpenCV ~35-70)
        green_mask = (hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 75) & (hsv[:, :, 1] > 50)
        green_ratio = float(np.mean(green_mask))
        if green_ratio > 0.35:
            # Drapeau rouge sur fond vert (hue < 12 ou > 165 et saturation élevée)
            red_ratio = float(
                np.mean(((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] > 120))
            )
            return "F" if red_ratio > 0.03 else "?"

        # Case révélée (fond beige) : estimer la couleur dominante du fond par la médiane
        bg_bgr = np.median(inner.reshape(-1, 3), axis=0)
        diff = np.linalg.norm(patch.astype(np.float32) - bg_bgr[None, None, :], axis=2)
        fg_mask = (diff > 35).astype(np.uint8) * 255
        fg_mask[:2, :] = 0
        fg_mask[-2:, :] = 0
        fg_mask[:, :2] = 0
        fg_mask[:, -2:] = 0

        fg_ratio = float(np.mean(fg_mask > 0))
        if fg_ratio < 0.025:
            return "."

        # Mine (cercle très sombre)
        fg_pixels = patch[fg_mask > 0]
        mean_bgr = fg_pixels.mean(axis=0)
        if float(mean_bgr.mean()) < 45 and fg_ratio > 0.12:
            return "*"

        # Matching de gabarit + proximité couleur pour 1-8
        resized = cv2.resize(
            fg_mask, (self.cell_size, self.cell_size), interpolation=cv2.INTER_AREA
        )
        best_digit = "1"
        best_score = -1e9
        for digit, tmpl in self._templates.items():
            # Corrélation normalisée sur le masque binaire
            a = resized.astype(np.float32) / 255.0
            b = tmpl.astype(np.float32) / 255.0
            denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
            shape_sim = float(np.sum(a * b) / denom)
            color_dist = float(np.linalg.norm(mean_bgr - np.array(DIGIT_COLORS_BGR[digit])))
            score = shape_sim - 0.002 * color_dist
            if score > best_score:
                best_score = score
                best_digit = digit
        return best_digit

    def analyze_with_details(self, png: bytes) -> tuple[BoardState, dict[str, Any]]:
        img = _decode_png(png)
        x1, y1, x2, y2 = self._detect_board_bbox(img)
        bw, bh = x2 - x1, y2 - y1
        cols = max(1, int(round(bw / self.cell_size)))
        rows = max(1, int(round(bh / self.cell_size)))
        cell_w = bw / cols
        cell_h = bh / rows
        cell = (cell_w + cell_h) / 2.0

        grid: list[str] = []
        has_mine = False
        for r in range(rows):
            row_chars: list[str] = []
            ry1 = int(round(y1 + r * cell_h))
            ry2 = int(round(y1 + (r + 1) * cell_h))
            for c in range(cols):
                cx1 = int(round(x1 + c * cell_w))
                cx2 = int(round(x1 + (c + 1) * cell_w))
                ch = self._classify_cell(img[ry1:ry2, cx1:cx2])
                if ch == "*":
                    has_mine = True
                row_chars.append(ch)
            grid.append("".join(row_chars))

        state = BoardState(
            status="lost" if has_mine else "playing",
            rows=rows,
            cols=cols,
            grid=grid,
            geometry=Geometry(x0=float(x1), y0=float(y1), cell=float(cell)),
        )
        corners: list[Point2D] = [
            (float(x1), float(y1)),
            (float(x2), float(y1)),
            (float(x2), float(y2)),
            (float(x1), float(y2)),
        ]
        return state, {"corners": corners}

    def analyze(self, png: bytes) -> BoardState:
        state, _ = self.analyze_with_details(png)
        return state


class ColorOnlyBaselineVision(SyntheticReferenceVision):
    """Baseline naïve basée uniquement sur la couleur moyenne (sans gabarits de forme).

    Sert de plancher de comparaison dans le benchmark multi-approches P1 : rapide, mais
    confond les chiffres de couleurs proches (ex: 3/rouge, 7/8 gris).
    """

    def _classify_cell(self, patch: np.ndarray) -> str:
        ph, pw = patch.shape[:2]
        if ph < 8 or pw < 8:
            return "?"
        inner = patch[3:-3, 3:-3] if ph > 10 and pw > 10 else patch
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        green_mask = (hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 75) & (hsv[:, :, 1] > 50)
        if float(np.mean(green_mask)) > 0.35:
            red_ratio = float(
                np.mean(((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] > 120))
            )
            return "F" if red_ratio > 0.03 else "?"

        bg_bgr = np.median(inner.reshape(-1, 3), axis=0)
        diff = np.linalg.norm(patch.astype(np.float32) - bg_bgr[None, None, :], axis=2)
        fg_mask = (diff > 35).astype(np.uint8) * 255
        if float(np.mean(fg_mask > 0)) < 0.025:
            return "."
        mean_bgr = patch[fg_mask > 0].mean(axis=0)
        if float(mean_bgr.mean()) < 45 and float(np.mean(fg_mask > 0)) > 0.12:
            return "*"
        # Proximité couleur uniquement (sans forme)
        return min(
            DIGIT_COLORS_BGR,
            key=lambda d: float(np.linalg.norm(mean_bgr - np.array(DIGIT_COLORS_BGR[d]))),
        )


def decode_png_to_rgb(png: bytes) -> np.ndarray:
    """Décode des octets PNG en tableau RGB uint8 (utilitaire partagé)."""
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
