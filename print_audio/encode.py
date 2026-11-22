"""Audio -> printable polar-spectrogram pages."""

from dataclasses import dataclass
import functools
import math
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates
from scipy.signal import resample_poly

from . import layout as L
from .spectro import audio_to_bands_db, db_to_ink, hz_to_mel

HEADER_VERSION = 1


# --- header bits -----------------------------------------------------------
@dataclass
class Header:
    preset_id: int
    page_index: int  # 0-based
    page_count: int
    total_deciseconds: int  # length of the whole recording

    def to_bits(self) -> list[int]:
        fields = [(HEADER_VERSION, 4), (self.preset_id, 4), (self.page_index, 8),
                  (self.page_count, 8), (self.total_deciseconds, 16)]
        bits = []
        for value, width in fields:
            bits += [(value >> (width - 1 - i)) & 1 for i in range(width)]
        bits += _checksum_bits(bits)
        assert len(bits) == L.HEADER_BITS
        return bits

    @classmethod
    def from_bits(cls, bits: list[int]) -> "Header":
        if _checksum_bits(bits[:40]) != list(bits[40:48]):
            raise ValueError("header checksum mismatch")

        def take(a, b):
            return int("".join(str(int(v)) for v in bits[a:b]), 2)

        if take(0, 4) != HEADER_VERSION:
            raise ValueError(f"unknown header version {take(0, 4)}")
        return cls(take(4, 8), take(8, 16), take(16, 24), take(24, 40))


def _checksum_bits(bits: list[int]) -> list[int]:
    data = int("".join(str(int(b)) for b in bits), 2).to_bytes(5, "big")
    c = (sum(data) * 31 + 0x5A) & 0xFF
    return [(c >> (7 - i)) & 1 for i in range(8)]


# --- audio loading -----------------------------------------------------------
def load_audio(path: str, sr: int) -> np.ndarray:
    import soundfile as sf

    x, file_sr = sf.read(path, always_2d=True, dtype="float64")
    x = x.mean(axis=1)
    if file_sr != sr:
        g = math.gcd(int(file_sr), sr)
        x = resample_poly(x, sr // g, int(file_sr) // g)
    return x


# --- rendering ---------------------------------------------------------------
def render_disc(ink: np.ndarray, supersample: int = 2) -> np.ndarray:
    """Render one page's ink (n_bands, n_frames) as a polar image.

    Returns a float32 ink image (1 = black) covering the data annulus's bounding
    box, in page pixels, with top-left at (CX - R_OUT, CY - R_OUT).
    """
    n_bands, n_frames = ink.shape
    size = 2 * L.R_OUT
    s = supersample
    big = np.zeros((size * s, size * s), np.float32)
    dx = ((np.arange(size * s) + 0.5) / s - L.R_OUT).astype(np.float32)
    chunk = 256
    for y0 in range(0, size * s, chunk):
        dy = ((np.arange(y0, min(y0 + chunk, size * s)) + 0.5) / s - L.R_OUT).astype(np.float32)[:, None]
        r = np.hypot(dx[None, :], dy)
        theta = np.mod(np.arctan2(dx[None, :], -dy), 2 * np.pi)  # clockwise from 12 o'clock
        band = (r - L.R_IN) / (L.R_OUT - L.R_IN) * n_bands - 0.5
        frame = (theta - L.THETA_START) / (L.THETA_END - L.THETA_START) * n_frames - 0.5
        vals = map_coordinates(ink, [band.ravel(), frame.ravel()], order=1, mode="nearest").reshape(r.shape)
        inside = (r >= L.R_IN) & (r <= L.R_OUT) & (theta >= L.THETA_START) & (theta <= L.THETA_END)
        big[y0 : y0 + r.shape[0]] = np.where(inside, vals, 0.0)
    return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)


@functools.cache
def _system_font_path() -> str | None:
    """A system sans-serif font (covers dashes, accents etc. that Pillow's built-in font lacks)."""
    try:
        out = subprocess.run(["fc-match", "-f", "%{file}", "sans-serif"], capture_output=True,
                             text=True, timeout=5).stdout.strip()
        return out if out.lower().endswith((".ttf", ".otf", ".ttc")) else None
    except (OSError, subprocess.SubprocessError):
        return None


def _font(size: int):
    path = _system_font_path()
    if path:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render_page(ink: np.ndarray, header: Header, label: str, instructions: bool = True) -> Image.Image:
    """Compose one full printable page (8-bit grayscale, 300 dpi)."""
    page = np.zeros((L.PAGE_H, L.PAGE_W), np.float32)  # ink coverage, 0 = white

    # data annulus
    disc = render_disc(ink)
    x0, y0 = int(L.CX - L.R_OUT), int(L.CY - L.R_OUT)
    page[y0 : y0 + disc.shape[0], x0 : x0 + disc.shape[1]] = disc

    # timing ring, center dot, start line (drawn with supersampled geometry)
    s = 4
    yy, xx = np.mgrid[0 : 2 * L.START_LINE_R_OUT + 20, 0 : 2 * L.START_LINE_R_OUT + 20].astype(np.float64)
    ox, oy = L.CX - L.START_LINE_R_OUT - 10, L.CY - L.START_LINE_R_OUT - 10
    acc = np.zeros(xx.shape, np.float32)
    for sy in range(s):
        for sx in range(s):
            dx = ox + xx + (sx + 0.5) / s - L.CX
            dy = oy + yy + (sy + 0.5) / s - L.CY
            r = np.hypot(dx, dy)
            th = np.mod(np.arctan2(dx, -dy), 2 * np.pi)
            seg = np.floor(th / (2 * np.pi) * L.TIMING_SEGMENTS).astype(int)
            ring = (r >= L.TIMING_R_IN) & (r <= L.TIMING_R_OUT) & (seg % 2 == 0)
            dot = r <= L.CENTER_DOT_R
            # inside the data ring the line tapers so it stays within the empty start gap
            half_w = np.where(r <= L.R_OUT + 10,
                              np.minimum(0.6 * r * math.tan(L.START_GAP / 2), L.START_LINE_HALF_W),
                              L.START_LINE_HALF_W)
            line = (np.abs(dx) <= half_w) & (dy < 0) & (r >= L.R_IN - 30) & (r <= L.START_LINE_R_OUT)
            acc += (ring | dot | line).astype(np.float32)
    acc /= s * s
    sl = (slice(int(oy), int(oy) + acc.shape[0]), slice(int(ox), int(ox) + acc.shape[1]))
    page[sl] = np.maximum(page[sl], acc)

    # gray calibration strip
    for i in range(L.GRAY_STEPS):
        bx0, by0, bx1, by1 = L.gray_patch_box(i)
        page[by0:by1, bx0:bx1] = i / (L.GRAY_STEPS - 1)

    # header bits (black = 1)
    for i, bit in enumerate(header.to_bits()):
        bx0, by0, bx1, by1 = L.header_cell_box(i)
        page[by0:by1, bx0:bx1] = float(bit)

    # registration markers
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for mid in L.MARKER_IDS:
        m = cv2.aruco.generateImageMarker(aruco, mid, L.MARKER_SIZE)
        mx, my = L.marker_origin(mid)
        page[my : my + L.MARKER_SIZE, mx : mx + L.MARKER_SIZE] = 1.0 - m / 255.0

    gray = np.clip(255.0 * (1.0 - page), 0, 255).astype(np.uint8)
    im = Image.fromarray(gray, "L")

    # outlines + text
    d = ImageDraw.Draw(im)
    gx0, gy0, _, gy1 = L.gray_patch_box(0)
    gx1 = L.gray_patch_box(L.GRAY_STEPS - 1)[2]
    d.rectangle([gx0 - 4, gy0 - 4, gx1 + 3, gy1 + 3], outline=0, width=2)
    hx0, hy0, _, hy1 = L.header_cell_box(0)
    hx1 = L.header_cell_box(L.HEADER_BITS - 1)[2]
    d.rectangle([hx0 - 4, hy0 - 4, hx1 + 3, hy1 + 3], outline=0, width=2)
    if label:
        font = _font(44)
        x0, y0, x1, y1 = d.multiline_textbbox((L.PAGE_W / 2, L.LABEL_Y), label, font=font, anchor="ma",
                                              align="center", spacing=14)
        # must stay clear of the bottom corner marks
        if x0 < L.MARKER_MARGIN or x1 > L.PAGE_W - L.MARKER_MARGIN or y1 > L.marker_origin(3)[1] - 30:
            raise ValueError("label too long: use shorter lines (\\n starts a new line) or fewer lines")
        d.multiline_text((L.PAGE_W / 2, L.LABEL_Y), label, fill=0, font=font, anchor="ma",
                         align="center", spacing=14)
    if instructions:
        d.text((L.PAGE_W / 2, L.LABEL_Y + 70),
               "print at actual size or fit-to-page · keep all four corner marks in the photo",
               fill=90, font=_font(30), anchor="ma")
    return im


def _fmt_time(sec: float) -> str:
    return f"{int(sec // 60)}:{sec % 60:04.1f}"


def encode(audio_path: str, preset_name: str = "standard",
           label: str | None = None) -> tuple[list[Image.Image], L.Preset]:
    """label: custom text printed under the disc instead of the technical caption and
    instructions. "{page}" and "{pages}" are filled in; "\\n" starts a new line; "" prints nothing."""
    p = L.PRESETS[preset_name]
    x = load_audio(audio_path, p.sr)
    total_sec = len(x) / p.sr
    db = audio_to_bands_db(x, p)
    ink = db_to_ink(db, p)  # normalized against the loudest moment of the whole file

    fpp = p.frames_per_page
    n_pages = max(1, math.ceil(total_sec / p.seconds - 1e-6))
    if n_pages > 255:
        raise ValueError(f"{n_pages} pages is too many; use a shorter clip or the lofi preset")
    ink = np.pad(ink, ((0, 0), (0, max(0, n_pages * fpp - ink.shape[1]))))[:, : n_pages * fpp]  # pad with silence

    pages = []
    for i in range(n_pages):
        header = Header(p.id, i, n_pages, min(int(round(total_sec * 10)), 65535))
        t0, t1 = i * p.seconds, min((i + 1) * p.seconds, total_sec)
        if label is None:
            text = (f"print-audio · {p.name} · {p.sr / 1000:g} kHz · {p.fmin:g}-{p.fmax:g} Hz · "
                    f"page {i + 1}/{n_pages} · {_fmt_time(t0)} to {_fmt_time(t1)}")
        else:
            text = (label.replace("\\n", "\n").replace("{pages}", str(n_pages))
                    .replace("{page}", str(i + 1)))
        pages.append(render_page(ink[:, i * fpp : (i + 1) * fpp], header, text,
                                 instructions=label is None))
    return pages, p


# --- blank drawing sheets ------------------------------------------------------
GUIDE_GRAY = 215  # faint enough to fall under the decoder's template gate, dark enough to see
NOTE_NAMES = ["C", "D", "E", "F", "G", "A", "B"]
NOTE_SEMITONES = [0, 2, 4, 5, 7, 9, 11]


def note_hz(name: str, octave: int) -> float:
    semis = NOTE_SEMITONES[NOTE_NAMES.index(name)] + 12 * (octave + 1)  # MIDI number
    return 440.0 * 2 ** ((semis - 69) / 12)


def freq_to_radius(f: float, p: L.Preset) -> float:
    lo, hi = hz_to_mel(p.fmin), hz_to_mel(p.fmax)
    return L.R_IN + (float(hz_to_mel(f)) - lo) / (hi - lo) * (L.R_OUT - L.R_IN)


def time_to_theta(t: float, p: L.Preset) -> float:
    return L.THETA_START + t / p.seconds * (L.THETA_END - L.THETA_START)


def _polar_xy(r: float, th: float) -> tuple[float, float]:
    return L.CX + r * math.sin(th), L.CY - r * math.cos(th)


def draw_guides(im: Image.Image, p: L.Preset) -> None:
    """Faint pitch rings and time spokes inside the disc; second marks outside it."""
    d = ImageDraw.Draw(im)
    dot = 1.6

    def dots(points):
        for x, y in points:
            d.ellipse([x - dot, y - dot, x + dot, y + dot], fill=GUIDE_GRAY)

    # pitch rings at every C (octave) the preset can hold, labelled just after the start line
    label_font = _font(24)
    last_label_r = -1e9
    for octave in range(0, 10):
        f = note_hz("C", octave)
        if not p.fmin < f < p.fmax:
            continue
        r = freq_to_radius(f, p)
        n = max(24, int(2 * math.pi * r / 14))
        dots(_polar_xy(r, L.THETA_START + (L.THETA_END - L.THETA_START) * (k + 0.5) / n) for k in range(n))
        if r - last_label_r >= 30:  # inner rings crowd together; label only where there's room
            x, y = _polar_xy(r, L.THETA_START)
            d.text((x + 10, y - 4), f"C{octave} · {f:.0f} Hz", fill=GUIDE_GRAY, font=label_font, anchor="lb")
            last_label_r = r

    # time spokes inside the disc, and ticks + numbers outside the timing ring
    step = 1 if p.seconds <= 15 else 5
    tick_font = _font(30)
    for t in range(0, int(p.seconds) + 1):
        th = time_to_theta(t, p)
        if 0 < t < p.seconds:
            n = int((L.R_OUT - L.R_IN) / 14)
            dots(_polar_xy(L.R_IN + (L.R_OUT - L.R_IN) * (k + 0.5) / n, th) for k in range(n))
        major = t % step == 0
        r0, r1 = L.TIMING_R_OUT + 8, L.TIMING_R_OUT + (28 if major else 18)
        d.line([_polar_xy(r0, th), _polar_xy(r1, th)], fill=0, width=3)
        if major and 0 < t < p.seconds:
            d.text(_polar_xy(L.TIMING_R_OUT + 52, th), f"{t}s", fill=60, font=tick_font, anchor="mm")


def blank_sheet(preset_name: str = "standard", label: str | None = None,
                guides: bool = True) -> tuple[list[Image.Image], L.Preset]:
    """An empty disc to draw on. The header marks it as a template (length 0), which tells
    the decoder to gate out the faint guides."""
    p = L.PRESETS[preset_name]
    ink = np.zeros((p.n_bands, p.frames_per_page))
    header = Header(p.id, 0, 1, 0)
    if label is None:
        text = (f"print-audio drawing sheet · {p.name} · {p.seconds:g} s · {p.fmin:g}-{p.fmax:g} Hz\n"
                "darker = louder · outward = higher · clockwise = later")
    else:
        text = label.replace("\\n", "\n").replace("{pages}", "1").replace("{page}", "1")
    im = render_page(ink, header, text, instructions=False)
    if guides:
        draw_guides(im, p)
    return [im], p
