"""Page geometry and quality presets shared by the encoder, simulator and decoder.

All coordinates are in "page pixels": a US Letter page rendered at 300 dpi
(2550 x 3300). The decoder rectifies photos back into this same space, so every
measurement here doubles as the decoder's map of where to look.

Polar convention: theta is measured clockwise from 12 o'clock, so
    x = cx + r * sin(theta),  y = cy - r * cos(theta)
Time runs clockwise starting just after the start line at the top.
Frequency runs outward: low frequencies near the center, high near the rim.
"""

from dataclasses import dataclass
import math

DPI = 300
PAGE_W = int(8.5 * DPI)  # 2550
PAGE_H = int(11 * DPI)  # 3300

# --- ArUco registration markers (ids 0..3 = TL, TR, BR, BL) ------------------
MARKER_SIZE = 180  # px (0.6 in)
MARKER_MARGIN = 150  # px from page edge (0.5 in)
MARKER_IDS = (0, 1, 2, 3)


def marker_origin(marker_id: int) -> tuple[int, int]:
    """Top-left pixel of each marker on the page."""
    lo = MARKER_MARGIN
    hx = PAGE_W - MARKER_MARGIN - MARKER_SIZE
    hy = PAGE_H - MARKER_MARGIN - MARKER_SIZE
    return {0: (lo, lo), 1: (hx, lo), 2: (hx, hy), 3: (lo, hy)}[marker_id]


def marker_corners(marker_id: int) -> list[tuple[float, float]]:
    """Corner points in ArUco order (TL, TR, BR, BL of the marker itself)."""
    x, y = marker_origin(marker_id)
    s = MARKER_SIZE
    return [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]


# --- The disc ----------------------------------------------------------------
CX, CY = PAGE_W / 2, 1300.0
CENTER_DOT_R = 28  # solid black dot marking the center
R_IN = 120  # inner edge of the data annulus (lowest frequency)
R_OUT = 1000  # outer edge of the data annulus (highest frequency)
TIMING_R_IN = 1018  # timing ring: alternating black/white segments
TIMING_R_OUT = 1050
TIMING_SEGMENTS = 512  # black/white segments around the full circle (even)
START_LINE_HALF_W = 6  # px; the radial line at 12 o'clock marking t=0
START_LINE_R_OUT = TIMING_R_OUT + 100  # the line sticks out past the ring so it's easy to find
START_GAP = math.radians(1.6)  # angular gap around the start line with no data
THETA_START = START_GAP / 2
THETA_END = 2 * math.pi - START_GAP / 2

# --- Gray calibration strip --------------------------------------------------
GRAY_STEPS = 16
GRAY_PATCH = 120
GRAY_Y = 2440
GRAY_X0 = int(PAGE_W / 2 - GRAY_STEPS * GRAY_PATCH / 2)


def gray_patch_box(i: int) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of calibration patch i (ink level i / (GRAY_STEPS-1))."""
    x0 = GRAY_X0 + i * GRAY_PATCH
    return x0, GRAY_Y, x0 + GRAY_PATCH, GRAY_Y + GRAY_PATCH


# --- Machine-readable header -------------------------------------------------
HEADER_BITS = 48
HEADER_CELL = 40
HEADER_Y = 2610
HEADER_H = 50
HEADER_X0 = int(PAGE_W / 2 - HEADER_BITS * HEADER_CELL / 2)


def header_cell_box(i: int) -> tuple[int, int, int, int]:
    x0 = HEADER_X0 + i * HEADER_CELL
    return x0, HEADER_Y, x0 + HEADER_CELL, HEADER_Y + HEADER_H


# --- Human-readable label ----------------------------------------------------
LABEL_Y = 2720


# --- Quality presets ---------------------------------------------------------
@dataclass(frozen=True)
class Preset:
    id: int
    name: str
    sr: int  # sample rate of the reconstructed audio
    seconds: float  # audio per page
    fmin: float
    fmax: float
    n_bands: int  # radial resolution (mel bands between R_IN and R_OUT)
    n_fft: int
    hop: int
    db_range: float = 72.0  # dynamic range mapped from white (quiet) to black (loud)

    @property
    def frames_per_page(self) -> int:
        return int(round(self.seconds * self.sr / self.hop))


PRESETS = {
    p.name: p
    for p in [
        # Long play: lots of time per page, muffled, smeary.
        Preset(1, "lofi", sr=16000, seconds=30.0, fmin=30, fmax=5500, n_bands=160, n_fft=1024, hop=256),
        Preset(2, "standard", sr=22050, seconds=15.0, fmin=30, fmax=9500, n_bands=256, n_fft=2048, hop=256),
        # Short play: few seconds per page, bright, fine detail.
        Preset(3, "hifi", sr=32000, seconds=6.0, fmin=30, fmax=14500, n_bands=384, n_fft=2048, hop=128),
    ]
}
PRESETS_BY_ID = {p.id: p for p in PRESETS.values()}
