"""Photo-specific augmentations: a screenshot → a phone photo of a screen.

Every geometric step also transforms the board corners, so the annotation
stays exact. Effects: perspective, bezel, room background, screen subpixel
moiré, glare/reflections, exposure, white balance, vignetting, blur, sensor
noise and JPEG compression.
"""

from __future__ import annotations

import cv2
import numpy as np

from .synth.scene import random_background


def _apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), h).reshape(-1, 2)


def subpixel_moire(img: np.ndarray, rng: np.random.Generator, strength: float | None = None):
    """Upsample x3 and keep one channel per sub-column (LCD stripes).

    After the perspective warp resamples this, real aliasing moiré appears.
    Returns (image, scale factor applied to coordinates).
    """
    strength = rng.uniform(0.1, 0.4) if strength is None else strength
    up = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST).astype(np.float32)
    mask = np.zeros((1, up.shape[1], 3), np.float32)
    for ch in range(3):
        mask[0, ch::3, ch] = 1.0
    up = up * (1 - strength + strength * 3 * mask)
    return np.clip(up, 0, 255).astype(np.uint8), 3.0


def moire_overlay(img: np.ndarray, rng: np.random.Generator, mask: np.ndarray) -> np.ndarray:
    """Two gratings with close frequencies → visible low-frequency beat pattern."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    f = rng.uniform(0.25, 0.6)
    a1, a2 = rng.uniform(0, np.pi), None
    a2 = a1 + rng.uniform(0.01, 0.08)
    g = np.cos(f * (xx * np.cos(a1) + yy * np.sin(a1))) * np.cos(f * (xx * np.cos(a2) + yy * np.sin(a2)))
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    amp = rng.uniform(4, 18)
    tint = rng.uniform(0.6, 1.0, 3).astype(np.float32)
    out = img.astype(np.float32) + amp * g[..., None] * tint * mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def glare(img: np.ndarray, rng: np.random.Generator, mask: np.ndarray) -> np.ndarray:
    """1-2 soft specular highlights + faint reflection of a blurred scene."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(int(rng.integers(1, 3))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        sx, sy = rng.uniform(0.05, 0.35) * w, rng.uniform(0.05, 0.35) * h
        th = rng.uniform(0, np.pi)
        x, y = xx - cx, yy - cy
        xr, yr = x * np.cos(th) + y * np.sin(th), -x * np.sin(th) + y * np.cos(th)
        blob = np.exp(-(xr**2 / (2 * sx**2) + yr**2 / (2 * sy**2)))
        out += rng.uniform(30, 130) * blob[..., None] * mask[..., None]
    if rng.random() < 0.6:  # reflection of the room/photographer
        refl = cv2.GaussianBlur(random_background(w, h, rng), (0, 0), rng.uniform(8, 25)).astype(np.float32)
        a = rng.uniform(0.05, 0.25)
        out = out * (1 - a * mask[..., None]) + refl * a * mask[..., None] + 10 * a
    return np.clip(out, 0, 255).astype(np.uint8)


def photometric(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32) / 255
    out = out ** rng.uniform(0.7, 1.4)  # gamma
    out = out * rng.uniform(0.6, 1.3) + rng.uniform(-0.12, 0.12)  # exposure / black level
    out = out * rng.uniform(0.85, 1.15, 3)  # white balance
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2)
    out = out * (1 - rng.uniform(0, 0.5) * r**2)[..., None]  # vignetting
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def degrade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Blur (defocus or motion), sensor noise, JPEG."""
    r = rng.random()
    if r < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.6))
    elif r < 0.6:
        k = int(rng.integers(3, 9))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2] = 1.0 / k
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        ker = cv2.warpAffine(ker, rot, (k, k))
        img = cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))
    sigma = rng.uniform(0, 8)
    if sigma > 0.5:
        img = np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)
    return jpeg(img, int(rng.integers(35, 95)))


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy() if ok else img


def simulate_photo(screen: np.ndarray, corners: np.ndarray, rng: np.random.Generator,
                   out_size: tuple[int, int] | None = None, max_tries: int = 20):
    """Screenshot (RGB) + board corners → (photo RGB, corners in the photo)."""
    corners = corners.astype(np.float32)
    if rng.random() < 0.6 and max(screen.shape[:2]) <= 1100:
        screen, f = subpixel_moire(screen, rng)
        corners = corners * f
    # bezel
    bz = int(max(screen.shape[:2]) * rng.uniform(0.0, 0.05))
    if bz:
        col = tuple(int(v) for v in rng.integers(0, 60, 3))
        screen = cv2.copyMakeBorder(screen, bz, bz, bz, bz, cv2.BORDER_CONSTANT, value=col)
        corners = corners + bz
    sh, sw = screen.shape[:2]

    if out_size is None:
        long, short = int(rng.choice([1024, 1280, 1600])), None
        short = int(long * 0.75)
        out_size = (long, short) if rng.random() < 0.75 else (short, long)
    W, H = out_size

    src = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], np.float32)
    for _ in range(max_tries):
        fill = rng.uniform(0.55, 1.1)
        s = fill * min(W / sw, H / sh)
        w, h = sw * s, sh * s
        cx, cy = W / 2 + rng.uniform(-0.15, 0.15) * W, H / 2 + rng.uniform(-0.15, 0.15) * H
        rect = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], np.float32)
        a = np.deg2rad(rng.uniform(-12, 12))
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
        dst = rect @ rot.T + [cx, cy]
        dst += rng.uniform(-0.12, 0.12, (4, 2)).astype(np.float32) * [w, h]
        hmat = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        new_corners = _apply_h(hmat, corners)
        margin = 4
        inside = np.all((new_corners >= margin) & (new_corners <= [W - margin, H - margin]))
        area = cv2.contourArea(new_corners)
        if inside and area > 0.03 * W * H and cv2.isContourConvex(new_corners.reshape(-1, 1, 2)):
            break
    else:
        raise RuntimeError("could not place the screen in the photo")

    room = cv2.GaussianBlur(random_background(W, H, rng), (0, 0), rng.uniform(2, 10))
    warped = cv2.warpPerspective(screen, hmat, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones((sh, sw), np.float32), hmat, (W, H), flags=cv2.INTER_LINEAR)
    photo = (warped * mask[..., None] + room * (1 - mask[..., None])).astype(np.uint8)

    if rng.random() < 0.35:
        photo = moire_overlay(photo, rng, mask)
    if rng.random() < 0.6:
        photo = glare(photo, rng, mask)
    photo = photometric(photo, rng)
    photo = degrade(photo, rng)
    return photo, new_corners


def screenshot_degrade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild degradations for screenshots (compression of shared captures)."""
    if rng.random() < 0.3:
        img = jpeg(img, int(rng.integers(60, 95)))
    return img
