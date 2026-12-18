"""Put a rendered board inside a window and a screen: a synthetic *screenshot*."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .themes import Theme, _font, _shade, available_fonts


def random_background(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    """Desktop-like / textured background, RGB uint8 (h, w, 3)."""
    kind = rng.choice(["solid", "gradient", "noise", "desktop"], p=[0.2, 0.25, 0.25, 0.3])
    c1, c2 = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
    if kind == "solid":
        bg = np.broadcast_to(c1, (h, w, 3)).copy()
    elif kind == "gradient":
        t = np.linspace(0, 1, w if rng.random() < 0.5 else h)
        line = (1 - t)[:, None] * c1 + t[:, None] * c2
        bg = np.broadcast_to(line[None] if len(t) == w else line[:, None], (h, w, 3)).copy()
    elif kind == "noise":
        small = rng.integers(0, 256, (max(2, h // 64), max(2, w // 64), 3)).astype(np.uint8)
        bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        sat = rng.uniform(0.1, 0.6)  # real rooms/desktops are far less saturated than RGB noise
        bg = bg * sat + bg.mean(axis=2, keepdims=True) * (1 - sat)
    else:
        bg = np.broadcast_to(c1, (h, w, 3)).copy()
        img = Image.fromarray(bg.astype(np.uint8))
        d = ImageDraw.Draw(img)
        fonts = available_fonts()
        for _ in range(int(rng.integers(3, 15))):
            x0, y0 = rng.integers(0, w), rng.integers(0, h)
            x1, y1 = x0 + rng.integers(20, max(21, w // 2)), y0 + rng.integers(10, max(11, h // 3))
            d.rectangle((x0, y0, x1, y1), fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
            if fonts and rng.random() < 0.5:
                d.text((x0 + 4, y0 + 2), "Lorem ipsum 123", fill=tuple(int(v) for v in rng.integers(0, 256, 3)),
                       font=_font(str(rng.choice(fonts)), int(rng.integers(10, 22))))
        bg = np.asarray(img)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _counter(d: ImageDraw.ImageDraw, x: float, y: float, h: float, rng, fonts) -> float:
    w = h * 1.8
    d.rectangle((x, y, x + w, y + h), fill=(0, 0, 0))
    txt = f"{int(rng.integers(0, 1000)):03d}"
    font = _font(str(rng.choice(fonts)) if fonts else None, max(6, int(h * 0.8)))
    d.text((x + w / 2, y + h / 2), txt, fill=(255, 0, 0), font=font, anchor="mm")
    return w


def compose_window(board: Image.Image, t: Theme, s: int, rng: np.random.Generator):
    """Board → window with frame and header. Returns (window, (x, y) offset of the board)."""
    bw, bh = board.size
    border = int(rng.integers(0, max(2, s)))
    sunk = int(rng.integers(2, 5)) if t.sunken_border else 0
    header_h = 0 if t.header_style == "none" else int(rng.uniform(1.2, 2.8) * s)
    title_h = int(rng.integers(18, 32)) if rng.random() < 0.5 else 0
    W = bw + 2 * (border + sunk)
    H = bh + 2 * (border + sunk) + header_h + title_h
    win = Image.new("RGB", (W, H), t.frame)
    d = ImageDraw.Draw(win)
    fonts = available_fonts()

    if title_h:
        d.rectangle((0, 0, W, title_h), fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
        if fonts:
            d.text((8, title_h / 2), "Minesweeper", fill=(255, 255, 255),
                   font=_font(str(rng.choice(fonts)), max(8, title_h // 2)), anchor="lm")
    hy = title_h
    if header_h:
        d.rectangle((0, hy, W, hy + header_h), fill=t.header)
        ch = header_h * 0.6
        if t.header_style == "counters":
            y = hy + (header_h - ch) / 2
            _counter(d, border + sunk + 4, y, ch, rng, fonts)
            cw = ch * 1.8
            _counter(d, W - border - sunk - 4 - cw, y, ch, rng, fonts)
            cx = W / 2
            d.ellipse((cx - ch / 2, y, cx + ch / 2, y + ch), fill=(255, 220, 0), outline=(0, 0, 0))
        elif fonts:
            font = _font(str(rng.choice(fonts)), max(8, int(header_h * 0.4)))
            d.text((W * 0.3, hy + header_h / 2), f"{int(rng.integers(0, 99))}", fill=(255, 255, 255), font=font, anchor="mm")
            d.text((W * 0.6, hy + header_h / 2), f"{int(rng.integers(0, 999)):03d}", fill=(255, 255, 255), font=font, anchor="mm")

    bx, by = border + sunk, hy + header_h + border + sunk
    if sunk:  # sunken 3D border around the cells (outside the annotated corners)
        dark, light = _shade(t.frame, 0.5), _shade(t.frame, 1.4)
        for i in range(1, sunk + 1):
            d.line([(bx - i, by - i), (bx + bw + i - 1, by - i)], fill=dark)
            d.line([(bx - i, by - i), (bx - i, by + bh + i - 1)], fill=dark)
            d.line([(bx - i, by + bh + i - 1), (bx + bw + i - 1, by + bh + i - 1)], fill=light)
            d.line([(bx + bw + i - 1, by - i), (bx + bw + i - 1, by + bh + i - 1)], fill=light)
    win.paste(board, (bx, by))
    return win, (bx, by)


def compose_screenshot(window: Image.Image, offset: tuple[int, int], board_size: tuple[int, int],
                       rng: np.random.Generator, max_side: int = 1600):
    """Window → full screenshot on a background. Returns (RGB array, corners 4x2)."""
    ww, wh = window.size
    if rng.random() < 0.2:  # tight crop of the game only
        canvas = np.asarray(window).copy()
        ox, oy = 0, 0
    else:
        cw = int(ww * rng.uniform(1.05, 1.8)) + 10
        ch = int(wh * rng.uniform(1.05, 1.6)) + 10
        canvas = random_background(cw, ch, rng)
        ox, oy = int(rng.integers(0, cw - ww + 1)), int(rng.integers(0, ch - wh + 1))
        canvas[oy:oy + wh, ox:ox + ww] = np.asarray(window)
    bx, by = offset[0] + ox, offset[1] + oy
    bw, bh = board_size
    corners = np.array([[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]], dtype=np.float32)

    # display scaling / zoom
    scale = rng.uniform(0.7, 1.4)
    scale = min(scale, max_side / max(canvas.shape[:2]))
    if abs(scale - 1) > 0.02:
        interp = [cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_NEAREST, cv2.INTER_CUBIC][int(rng.integers(4))]
        canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=interp)
        corners *= scale
    return canvas, corners
