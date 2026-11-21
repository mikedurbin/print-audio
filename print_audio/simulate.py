"""Fake the print -> photograph channel so distortions can be auditioned without paper.

Stages (all scaled by `severity`, 0 = nearly perfect, 1 = a rough phone snapshot):
  printer: dot gain, toner banding, clustered-dot halftone, toner specks
  paper:   off-white paper, toner that isn't fully black, faint texture
  camera:  perspective tilt, barrel lens distortion, defocus, uneven lighting,
           sensor noise, JPEG compression
"""

import cv2
import numpy as np

from . import layout as L

PRINT_DPI_SCALE = 2  # simulate the printer at 600 dpi


def print_page(page_gray: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """8-bit page (300 dpi) -> reflectance image of the printed sheet at 600 dpi (float32, 1 = white)."""
    ink = 1.0 - page_gray.astype(np.float32) / 255.0
    ink = cv2.resize(ink, None, fx=PRINT_DPI_SCALE, fy=PRINT_DPI_SCALE, interpolation=cv2.INTER_LINEAR)
    h, w = ink.shape

    # dot gain: mid-tones print darker than requested
    ink = 1.0 - (1.0 - ink) ** (1.0 + 0.9 * severity)

    # toner banding: slow density variation down the page (laser drum artifacts)
    y = np.arange(h, dtype=np.float32)[:, None]
    phase = rng.uniform(0, 2 * np.pi, 2)
    band = 1.0 + severity * (0.06 * np.sin(2 * np.pi * y / 1900 + phase[0]) + 0.03 * np.sin(2 * np.pi * y / 230 + phase[1]))
    ink = np.clip(ink * band, 0, 1)

    # clustered-dot halftone at 45 degrees (~106 lpi at 600 dpi); the screen tiles every 8 px
    q = 8
    ty, tx = np.mgrid[0:q, 0:q].astype(np.float32)
    tile = 0.5 + 0.25 * (np.cos(2 * np.pi * (tx + ty) / q) + np.cos(2 * np.pi * (tx - ty) / q))
    thresh = np.tile(tile, (h // q + 1, w // q + 1))[:h, :w]
    thresh += rng.normal(0, 0.04 + 0.06 * severity, thresh.shape).astype(np.float32)  # toner jitter
    toner = (ink > thresh).astype(np.float32)

    # stray toner specks and dropouts
    n_specks = int(400 * severity)
    for _ in range(n_specks):
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        rad = int(rng.integers(1, 4))
        val = 1.0 if rng.random() < 0.7 else 0.0
        cv2.circle(toner, (int(cx), int(cy)), rad, val, -1)

    paper_white, toner_black = 0.93, 0.06 + 0.06 * severity
    refl = paper_white - (paper_white - toner_black) * toner
    refl *= 1.0 + rng.normal(0, 0.01, refl.shape).astype(np.float32)  # paper texture
    return refl


def photograph(sheet: np.ndarray, severity: float, rng: np.random.Generator,
               out_size: tuple[int, int] = (3024, 4032)) -> np.ndarray:
    """Reflectance sheet -> 8-bit grayscale 'phone photo' (JPEG-compressed)."""
    out_w, out_h = out_size
    sh, sw = sheet.shape

    # where the page corners land in the photo: centered, ~88% of frame height, tilted
    page_h_px = 0.88 * out_h
    page_w_px = page_h_px * sw / sh
    cx, cy = out_w / 2 + rng.normal(0, 30), out_h / 2 + rng.normal(0, 30)
    base = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float64) * [page_w_px / 2, page_h_px / 2]
    rot = np.radians(rng.normal(0, 2.0 + 3.0 * severity))
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    dst = base @ R.T + [cx, cy]
    dst += rng.normal(0, 8 + 55 * severity, dst.shape)  # perspective tilt
    src = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], np.float64)
    H = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    Hinv = np.linalg.inv(H)

    # optical low-pass before resampling (lens + sensor footprint), in sheet pixels
    scale = sh / page_h_px
    sheet_blur = cv2.GaussianBlur(sheet, (0, 0), sigmaX=0.5 * scale + 0.6 * severity * scale)

    # output pixel -> (undo barrel distortion) -> ideal pinhole coords -> sheet coords
    k1 = 0.015 + 0.05 * severity
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    norm = max(out_w, out_h) / 2
    nx, ny = (xx - out_w / 2) / norm, (yy - out_h / 2) / norm
    f = 1.0 + k1 * (nx * nx + ny * ny)
    ix, iy = nx * f * norm + out_w / 2, ny * f * norm + out_h / 2
    den = Hinv[2, 0] * ix + Hinv[2, 1] * iy + Hinv[2, 2]
    mx = ((Hinv[0, 0] * ix + Hinv[0, 1] * iy + Hinv[0, 2]) / den).astype(np.float32)
    my = ((Hinv[1, 0] * ix + Hinv[1, 1] * iy + Hinv[1, 2]) / den).astype(np.float32)
    del ix, iy, den, nx, ny, f

    table = 0.18 + 0.05 * rng.random()
    img = cv2.remap(sheet_blur, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=table)
    outside = (mx < 0) | (mx >= sw) | (my < 0) | (my >= sh)
    img[outside] = table + rng.normal(0, 0.02, int(outside.sum()))
    del mx, my, outside

    # lighting: directional gradient, vignette, a soft shadow
    ang = rng.uniform(0, 2 * np.pi)
    gx, gy = (xx - out_w / 2) / out_w, (yy - out_h / 2) / out_h
    light = 1.0 + 0.35 * severity * (np.cos(ang) * gx + np.sin(ang) * gy)
    light *= 1.0 - (0.08 + 0.25 * severity) * (gx * gx + gy * gy) * 2
    sx, sy = rng.uniform(0, out_w), rng.uniform(0, out_h)
    light *= 1.0 - 0.25 * severity * np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * (0.25 * out_w) ** 2)))
    img = img * light.astype(np.float32)
    del xx, yy, gx, gy, light

    # defocus, exposure/gamma, sensor noise
    img = cv2.GaussianBlur(img, (0, 0), sigmaX=0.4 + 1.4 * severity)
    exposure = rng.uniform(0.95, 1.1)
    img = np.clip(img * exposure, 0, 1) ** (1 / 2.2)  # camera encodes with a display gamma
    img += rng.normal(0, 0.008 + 0.02 * severity, img.shape).astype(np.float32)
    img8 = np.clip(img * 255, 0, 255).astype(np.uint8)

    quality = int(95 - 35 * severity)
    ok, buf = cv2.imencode(".jpg", img8, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def simulate(page_gray: np.ndarray, severity: float = 0.5, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    severity = float(np.clip(severity, 0.0, 1.0))
    return photograph(print_page(page_gray, severity, rng), severity, rng)
