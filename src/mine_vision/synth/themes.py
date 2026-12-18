"""Visual themes and cell drawing for synthetic boards.

Themes are generic families of styles seen across clones (bevelled grey,
flat checkerboard, dark mode, rounded tiles). Every colour/size is jittered
per board (domain randomisation), so the models learn the *structure* of a
cell rather than one exact rendering.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

RGB = tuple[int, int, int]

# ----------------------------------------------------------------------- fonts
_FONT_DIRS = [
    "/usr/share/fonts", "/usr/local/share/fonts", "~/.fonts", "~/.local/share/fonts",
    "C:/Windows/Fonts", "/Library/Fonts", "/System/Library/Fonts",
]
_FONT_HINTS = ("bold", "bd.", "black", "heavy", "semibold")
_FONT_FAMILIES = ("dejavusans", "liberationsans", "notosans-", "roboto", "arial", "verdana",
                  "tahoma", "opensans", "ubuntu", "cantarell", "freesans", "segoeui", "montserrat")


@lru_cache(maxsize=1)
def available_fonts() -> tuple[str, ...]:
    """Bold sans-serif TTF fonts found on the machine (plus $MINE_VISION_FONTS)."""
    dirs = list(_FONT_DIRS)
    if os.environ.get("MINE_VISION_FONTS"):
        dirs.insert(0, os.environ["MINE_VISION_FONTS"])
    found = []
    for d in dirs:
        root = Path(d).expanduser()
        if not root.is_dir():
            continue
        for p in root.rglob("*.[ot]tf"):
            n = p.name.lower().replace(" ", "")
            if any(f in n for f in _FONT_FAMILIES) and any(h in n for h in _FONT_HINTS) \
                    and "italic" not in n and "oblique" not in n and "condensed" not in n:
                found.append(str(p))
    return tuple(sorted(found)[:40])


@lru_cache(maxsize=512)
def _font(path: str | None, size: int):
    if path is None:
        return ImageFont.load_default(size=size)
    return ImageFont.truetype(path, size=size)


# 5x7 pixel digits, drawn for the "pixel" look of old clones.
_BITMAP = {
    1: ["..#..", ".##..", "#.#..", "..#..", "..#..", "..#..", "#####"],
    2: [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    3: ["####.", "....#", "....#", ".###.", "....#", "....#", "####."],
    4: ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    5: ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    6: [".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."],
    7: ["#####", "....#", "...#.", "..#..", "..#..", ".#...", ".#..."],
    8: [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
}


def _bitmap_digit(d: int, height: int, bold: bool) -> Image.Image:
    m = np.array([[ch == "#" for ch in row] for row in _BITMAP[d]], dtype=np.uint8)
    if bold:
        m = m | np.pad(m, ((0, 0), (1, 0)))[:, :-1]
    img = Image.fromarray(m * 255)
    w = max(1, round(height * m.shape[1] / m.shape[0]))
    return img.resize((w, height), Image.NEAREST)


# ---------------------------------------------------------------------- theme
@dataclass
class Theme:
    name: str
    closed_style: str = "bevel"  # bevel | flat | checker | rounded
    open_style: str = "lines"  # lines | checker | gap
    closed: RGB = (192, 192, 192)
    closed2: RGB = (182, 182, 182)
    bevel_light: RGB = (255, 255, 255)
    bevel_dark: RGB = (128, 128, 128)
    bevel_frac: float = 0.12
    open: RGB = (192, 192, 192)
    open2: RGB = (185, 185, 185)
    line: RGB = (128, 128, 128)
    line_w: int = 1
    gap_frac: float = 0.0
    gap_color: RGB = (40, 40, 40)
    radius_frac: float = 0.0
    digits: dict[int, RGB] = field(default_factory=dict)
    font: str | None = None  # TTF path; None → bitmap digits
    bitmap_bold: bool = True
    digit_scale: float = 0.65
    flag: RGB = (255, 0, 0)
    pole: RGB = (0, 0, 0)
    flag_base: bool = True
    mine: RGB = (0, 0, 0)
    exploded_bg: RGB = (255, 0, 0)
    frame: RGB = (192, 192, 192)
    header: RGB = (192, 192, 192)
    header_style: str = "counters"  # counters | bar | none
    sunken_border: bool = True


CLASSIC_DIGITS = {1: (0, 0, 255), 2: (0, 128, 0), 3: (255, 0, 0), 4: (0, 0, 128),
                  5: (128, 0, 0), 6: (0, 128, 128), 7: (0, 0, 0), 8: (128, 128, 128)}
MATERIAL_DIGITS = {1: (25, 118, 210), 2: (56, 142, 60), 3: (211, 47, 47), 4: (123, 31, 162),
                   5: (255, 143, 0), 6: (0, 151, 167), 7: (66, 66, 66), 8: (158, 158, 158)}
BRIGHT_DIGITS = {1: (100, 170, 255), 2: (110, 220, 120), 3: (255, 110, 110), 4: (200, 130, 255),
                 5: (255, 190, 80), 6: (80, 220, 230), 7: (235, 235, 235), 8: (160, 160, 170)}


def _jit(c: RGB, rng: np.random.Generator, amount: float = 12) -> RGB:
    shift = rng.normal(0, amount / 2) + rng.normal(0, amount / 3, size=3)
    return tuple(int(v) for v in np.clip(np.asarray(c) + shift, 0, 255))


def _shade(c: RGB, f: float) -> RGB:
    return tuple(int(v) for v in np.clip(np.asarray(c, float) * f, 0, 255))


def sample_theme(rng: np.random.Generator, name: str | None = None) -> Theme:
    """Draw a randomised theme from one of the families."""
    families = ["classic_bevel", "web_bevel", "checker_green", "flat_dark", "rounded_light"]
    name = name or str(rng.choice(families, p=[0.3, 0.15, 0.25, 0.15, 0.15]))
    fonts = available_fonts()
    ttf = str(rng.choice(fonts)) if fonts else None

    if name in ("classic_bevel", "web_bevel"):
        g = int(rng.integers(170, 215))
        base = _jit((g, g, g), rng, 10)
        t = Theme(name, closed_style="bevel", open_style="lines", closed=base, open=_jit(base, rng, 6),
                  bevel_light=_shade(base, rng.uniform(1.2, 1.5)), bevel_dark=_shade(base, rng.uniform(0.5, 0.7)),
                  bevel_frac=rng.uniform(0.08, 0.16), line=_shade(base, rng.uniform(0.55, 0.8)),
                  digits=CLASSIC_DIGITS, font=None if name == "classic_bevel" else ttf,
                  bitmap_bold=bool(rng.random() < 0.7), frame=base, header=base,
                  header_style="counters")
    elif name == "checker_green":
        light = _jit((170, 215, 81), rng, 14)
        t = Theme(name, closed_style="checker", open_style="checker", closed=light,
                  closed2=_shade(light, rng.uniform(0.9, 0.96)), open=_jit((229, 194, 159), rng, 12),
                  digits=MATERIAL_DIGITS, font=ttf, flag=_jit((242, 54, 7), rng), flag_base=False,
                  header=_jit((74, 117, 44), rng), frame=_jit((74, 117, 44), rng), header_style="bar",
                  sunken_border=False)
        t.open2 = _shade(t.open, rng.uniform(0.9, 0.96))
    elif name == "flat_dark":
        bg = _jit((30, 32, 38), rng, 10)
        t = Theme(name, closed_style=str(rng.choice(["flat", "rounded"])), open_style="gap",
                  closed=_jit((70, 76, 90), rng, 16), open=_jit((45, 48, 56), rng, 8), gap_color=bg,
                  gap_frac=rng.uniform(0.04, 0.1), radius_frac=rng.uniform(0.0, 0.25),
                  digits=BRIGHT_DIGITS, font=ttf, flag=_jit((240, 80, 80), rng), pole=(220, 220, 220),
                  flag_base=bool(rng.random() < 0.5), mine=(230, 230, 230), exploded_bg=(160, 40, 40),
                  frame=bg, header=bg, header_style=str(rng.choice(["bar", "none"])), sunken_border=False)
    else:  # rounded_light
        hue = rng.uniform(0, 1)
        tile = tuple(int(v) for v in 255 * np.array(_hsv(hue, rng.uniform(0.2, 0.5), rng.uniform(0.65, 0.9))))
        bg = _jit((235, 238, 242), rng, 8)
        t = Theme(name, closed_style="rounded", open_style="gap", closed=tile,
                  open=_jit((248, 248, 250), rng, 6), gap_color=bg, gap_frac=rng.uniform(0.05, 0.12),
                  radius_frac=rng.uniform(0.1, 0.35), digits=MATERIAL_DIGITS, font=ttf,
                  flag_base=bool(rng.random() < 0.5), frame=bg, header=bg,
                  header_style=str(rng.choice(["bar", "none"])), sunken_border=False)

    t = replace(t, digits={k: _jit(v, rng, 18) for k, v in t.digits.items()},
                digit_scale=rng.uniform(0.5, 0.8), line_w=int(rng.choice([1, 1, 2])))
    return t


def _hsv(h: float, s: float, v: float) -> tuple[float, float, float]:
    import colorsys

    return colorsys.hsv_to_rgb(h, s, v)


# -------------------------------------------------------------------- drawing
def _draw_tile(d: ImageDraw.ImageDraw, box, color, t: Theme, s: int, style: str) -> None:
    x0, y0, x1, y1 = box
    if style in ("flat", "rounded", "gap"):
        g = max(1, round(s * t.gap_frac))
        r = round(s * t.radius_frac) if style != "flat" else 0
        d.rounded_rectangle((x0 + g, y0 + g, x1 - g, y1 - g), radius=r, fill=color)
    else:
        d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=color)


def _draw_bevel(d: ImageDraw.ImageDraw, box, t: Theme, s: int) -> None:
    x0, y0, x1, y1 = box
    b = max(1, round(s * t.bevel_frac))
    x1, y1 = x1 - 1, y1 - 1
    d.rectangle((x0, y0, x1, y1), fill=t.closed)
    d.polygon([(x0, y0), (x1, y0), (x1 - b, y0 + b), (x0 + b, y0 + b), (x0 + b, y1 - b), (x0, y1)], fill=t.bevel_light)
    d.polygon([(x1, y1), (x0, y1), (x0 + b, y1 - b), (x1 - b, y1 - b), (x1 - b, y0 + b), (x1, y0)], fill=t.bevel_dark)


def _draw_digit(img: Image.Image, d: ImageDraw.ImageDraw, box, n: int, t: Theme, s: int) -> None:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    color = t.digits[n]
    if t.font is None:
        h = max(5, round(s * t.digit_scale))
        mask = _bitmap_digit(n, h, t.bitmap_bold)
        img.paste(color, (round(cx - mask.width / 2), round(cy - h / 2)), mask)
    else:
        size = max(6, round(s * t.digit_scale * 1.15))
        d.text((cx, cy), str(n), fill=color, font=_font(t.font, size), anchor="mm")


def _draw_flag(d: ImageDraw.ImageDraw, box, t: Theme, s: int) -> None:
    x0, y0 = box[0], box[1]
    px = x0 + s * 0.55
    w = max(1, round(s * 0.07))
    d.line([(px, y0 + s * 0.2), (px, y0 + s * 0.75)], fill=t.pole, width=w)
    d.polygon([(px, y0 + s * 0.18), (px - s * 0.34, y0 + s * 0.34), (px, y0 + s * 0.5)], fill=t.flag)
    if t.flag_base:
        d.rectangle((x0 + s * 0.28, y0 + s * 0.7, x0 + s * 0.74, y0 + s * 0.8), fill=t.pole)


def _draw_mine(d: ImageDraw.ImageDraw, box, t: Theme, s: int) -> None:
    x0, y0 = box[0], box[1]
    cx, cy, r = x0 + s / 2, y0 + s / 2, s * 0.26
    w = max(1, round(s * 0.07))
    for a in np.linspace(0, np.pi, 4, endpoint=False):
        dx, dy = np.cos(a) * s * 0.38, np.sin(a) * s * 0.38
        d.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=t.mine, width=w)
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=t.mine)
    hl = s * 0.08
    d.rectangle((cx - r * 0.5, cy - r * 0.5, cx - r * 0.5 + hl, cy - r * 0.5 + hl), fill=(255, 255, 255))


def render_board(cells: list[list[str]], theme: Theme, s: int, rng: np.random.Generator) -> Image.Image:
    """Render the cell grid only: an image of exactly (cols*s, rows*s)."""
    rows, cols = len(cells), len(cells[0])
    t = theme
    bg = t.gap_color if t.open_style == "gap" else t.line
    img = Image.new("RGB", (cols * s, rows * s), bg)
    d = ImageDraw.Draw(img)
    exploded = None
    mines = [(r, c) for r in range(rows) for c in range(cols) if cells[r][c] == "mine"]
    if mines and rng.random() < 0.8:
        exploded = mines[rng.integers(len(mines))]

    for r in range(rows):
        for c in range(cols):
            lab = cells[r][c]
            box = (c * s, r * s, (c + 1) * s, (r + 1) * s)
            odd = (r + c) % 2 == 1
            if lab in ("closed", "flag"):
                if t.closed_style == "bevel":
                    _draw_bevel(d, box, t, s)
                else:
                    color = t.closed2 if (t.closed_style == "checker" and odd) else t.closed
                    _draw_tile(d, box, color, t, s, t.closed_style)
                if lab == "flag":
                    _draw_flag(d, box, t, s)
                continue
            # revealed cell
            color = t.open2 if (t.open_style == "checker" and odd) else t.open
            if lab == "mine" and (r, c) == exploded:
                color = t.exploded_bg
            if t.open_style == "lines":
                d.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=color)
                d.line([(box[0], box[1]), (box[2] - 1, box[1])], fill=t.line, width=t.line_w)
                d.line([(box[0], box[1]), (box[0], box[3] - 1)], fill=t.line, width=t.line_w)
            else:
                _draw_tile(d, box, color, t, s, t.open_style)
            if lab == "mine":
                _draw_mine(d, box, t, s)
            elif lab != "0":
                _draw_digit(img, d, box, int(lab), t, s)
    return img
