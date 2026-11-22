"""Photo(s) of printed pages -> audio.

Steps per photo:
  1. find the four ArUco corner marks and rectify the photo back to page pixels
  2. flatten uneven lighting using known-blank paper areas
  3. read the gray strip to map measured brightness -> ink coverage
  4. read the header bits (preset, page number)
  5. refine the disc center (center dot) and angular timing (timing ring)
  6. sample the annulus cell by cell -> mel-band spectrogram
Then all pages are concatenated and Griffin-Lim invents a phase for playback.
"""

from dataclasses import dataclass, field, replace
import warnings

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from . import layout as L
from .encode import Header
from .spectro import griffin_lim, ink_to_magnitude


TEMPLATE_GATE = 0.3  # ink below this is treated as silence on blank drawing sheets
TEMPLATE_GAIN = 1000.0  # fixed playback gain for drawing sheets (see decode())
TEMPLATE_MIN_MARK = 8  # drawing sheets: marks smaller than this many cells are dust, not drawing
TEMPLATE_DB_RANGE = 40.0  # drawings: white-to-black spans 40 dB, so mid-gray is quieter, not silent


class DecodeError(Exception):
    pass


@dataclass
class PageRead:
    header: Header
    ink: np.ndarray  # (n_bands, n_frames)
    rectified: np.ndarray  # ink image of the page, for debugging
    notes: list[str] = field(default_factory=list)


# --- 1. registration -------------------------------------------------------
@dataclass
class CameraModel:
    """page = H(undistort(photo)); undistort scales about the photo center by 1 + k1 r^2 + k2 r^4."""
    H: np.ndarray
    k1: float
    k2: float
    center: tuple[float, float]
    norm: float

    def undistort(self, pts: np.ndarray) -> np.ndarray:
        d = (pts - self.center) / self.norm
        r2 = (d**2).sum(-1, keepdims=True)
        return self.center + d * (1 + self.k1 * r2 + self.k2 * r2 * r2) * self.norm

    def to_page(self, photo_pts: np.ndarray) -> np.ndarray:
        u = self.undistort(photo_pts)
        h = np.concatenate([u, np.ones(u.shape[:-1] + (1,))], -1) @ self.H.T
        return h[..., :2] / h[..., 2:]

    def to_photo(self, page_pts: np.ndarray) -> np.ndarray:
        h = np.concatenate([page_pts, np.ones(page_pts.shape[:-1] + (1,))], -1) @ np.linalg.inv(self.H).T
        u = (h[..., :2] / h[..., 2:] - self.center) / self.norm
        d = u.copy()
        for _ in range(8):  # invert the radial polynomial by fixed-point iteration
            r2 = (d**2).sum(-1, keepdims=True)
            d = u / (1 + self.k1 * r2 + self.k2 * r2 * r2)
        return self.center + d * self.norm


def find_markers(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return matching (photo_points, page_points) for all detected corner-mark corners."""
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(aruco, params).detectMarkers(gray)
    found = {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
    found = {k: v for k, v in found.items() if k in L.MARKER_IDS}
    if len(found) < 3:
        raise DecodeError(f"found {len(found)} of 4 corner marks (ids {sorted(found)}); need at least 3")
    src = np.concatenate([found[k] for k in sorted(found)]).astype(np.float64)
    dst = np.concatenate([np.array(L.marker_corners(k)) for k in sorted(found)]).astype(np.float64)
    return src, dst


def initial_camera(gray: np.ndarray, src: np.ndarray, dst: np.ndarray) -> CameraModel:
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    h, w = gray.shape
    return CameraModel(H, 0.0, 0.0, (w / 2, h / 2), max(w, h) / 2)


def fit_camera(cam: CameraModel, photo_pts: np.ndarray, page_pts: np.ndarray) -> CameraModel:
    """Jointly refine the homography and radial lens distortion."""
    from scipy.optimize import least_squares

    def unpack(v):
        H = np.append(v[:8], 1.0).reshape(3, 3)
        return CameraModel(H, v[8], v[9], cam.center, cam.norm)

    def resid(v):
        return (unpack(v).to_page(photo_pts) - page_pts).ravel()

    v0 = np.concatenate([(cam.H / cam.H[2, 2]).ravel()[:8], [cam.k1, cam.k2]])
    res = least_squares(resid, v0, loss="soft_l1", f_scale=3.0, x_scale="jac")
    return unpack(res.x)


def rectify(gray: np.ndarray, cam: CameraModel) -> np.ndarray:
    """Warp the photo into page pixels (float32, 0..1)."""
    # the mapping is smooth, so evaluate it on a coarse grid and interpolate
    step = 8
    gy = np.arange(0, L.PAGE_H + step, step, dtype=np.float64)
    gx = np.arange(0, L.PAGE_W + step, step, dtype=np.float64)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")
    coarse = (cam.to_photo(np.stack([xx + 0.5, yy + 0.5], -1)) - 0.5).astype(np.float32)
    fy, fx = np.mgrid[0 : L.PAGE_H, 0 : L.PAGE_W].astype(np.float32) / step  # coarse-grid coords
    mx = cv2.remap(np.ascontiguousarray(coarse[..., 0]), fx, fy, cv2.INTER_LINEAR)
    my = cv2.remap(np.ascontiguousarray(coarse[..., 1]), fx, fy, cv2.INTER_LINEAR)
    page = cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return page.astype(np.float32) / 255.0


# --- 2. lighting -------------------------------------------------------------
def _blank_paper_mask() -> np.ndarray:
    """Regions of the page that are always blank paper."""
    m = np.zeros((L.PAGE_H, L.PAGE_W), bool)
    m[60:-60, 60:-60] = True
    pad = 40
    for mid in L.MARKER_IDS:
        x, y = L.marker_origin(mid)
        m[max(0, y - pad) : y + L.MARKER_SIZE + pad, max(0, x - pad) : x + L.MARKER_SIZE + pad] = False
    yy, xx = np.mgrid[0 : L.PAGE_H, 0 : L.PAGE_W]
    m &= np.hypot(xx - L.CX, yy - L.CY) > L.TIMING_R_OUT + 110  # ring + second marks
    m[L.GRAY_Y - 40 : L.marker_origin(3)[1] - 20, :] = False  # strip, header and label text (up to 3 lines)
    return m


_MASK = None


def flatten_lighting(page: np.ndarray) -> np.ndarray:
    """Divide out a smooth (quadratic) illumination field fitted to blank paper."""
    global _MASK
    if _MASK is None:
        _MASK = _blank_paper_mask()
    step = 6
    ys, xs = np.nonzero(_MASK[::step, ::step])
    vals = page[::step, ::step][ys, xs]
    ys, xs = ys * step / L.PAGE_H - 0.5, xs * step / L.PAGE_W - 0.5

    def design(x, y):
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)

    keep = np.ones(len(vals), bool)
    for _ in range(3):  # iteratively ignore specks/smudges
        coef, *_ = np.linalg.lstsq(design(xs[keep], ys[keep]), vals[keep], rcond=None)
        resid = vals - design(xs, ys) @ coef
        keep = np.abs(resid) < 3 * np.std(resid[keep]) + 1e-4
    gy, gx = np.mgrid[0 : L.PAGE_H, 0 : L.PAGE_W].astype(np.float32)
    field_ = design(gx / L.PAGE_W - 0.5, gy / L.PAGE_H - 0.5) @ coef.astype(np.float32)
    return page / np.maximum(field_, 1e-3)


# --- 3. tone calibration -----------------------------------------------------
def tone_curve(flat: np.ndarray):
    """Return a function mapping flattened brightness -> ink coverage, from the gray strip."""
    levels = np.linspace(0, 1, L.GRAY_STEPS)
    measured = []
    for i in range(L.GRAY_STEPS):
        x0, y0, x1, y1 = L.gray_patch_box(i)
        inset = L.GRAY_PATCH // 4
        measured.append(float(np.median(flat[y0 + inset : y1 - inset, x0 + inset : x1 - inset])))
    measured = np.minimum.accumulate(np.array(measured))  # brightness must fall as ink rises
    measured -= np.arange(L.GRAY_STEPS) * 1e-6  # strictly decreasing for interp
    xp, fp = measured[::-1], levels[::-1]

    def to_ink(b):
        return np.interp(b, xp, fp).astype(np.float32)

    return to_ink, measured


# --- 4. header ---------------------------------------------------------------
def read_header(ink_page: np.ndarray) -> Header:
    """Read the bit strip, searching small offsets in case registration is a bit off."""
    last = None
    for dy, dx in sorted(((dy, dx) for dy in range(-16, 17, 4) for dx in range(-16, 17, 4)),
                         key=lambda d: abs(d[0]) + abs(d[1])):
        bits = []
        for i in range(L.HEADER_BITS):
            x0, y0, x1, y1 = L.header_cell_box(i)
            cell = ink_page[y0 + 15 + dy : y1 - 15 + dy, x0 + 13 + dx : x1 - 13 + dx]
            bits.append(int(np.median(cell) > 0.5))
        try:
            return Header.from_bits(bits)
        except ValueError as e:
            last = e
    raise ValueError(str(last))


# --- 5. geometry refinement --------------------------------------------------
def refine_center(ink_page: np.ndarray) -> tuple[float, float]:
    w = 70
    x0, y0 = int(L.CX) - w, int(L.CY) - w
    patch = ink_page[y0 : y0 + 2 * w, x0 : x0 + 2 * w]
    mask = patch > 0.5
    if mask.sum() < 0.5 * np.pi * L.CENTER_DOT_R**2:
        return L.CX, L.CY
    ys, xs = np.nonzero(mask)
    return x0 + xs.mean() + 0.5, y0 + ys.mean() + 0.5


def _polar_sample(img, cx, cy, r, th):
    """Sample img at polar coords (broadcast r, th arrays)."""
    r, th = np.broadcast_arrays(r, th)
    xs = cx + r * np.sin(th)
    ys = cy - r * np.cos(th)
    return map_coordinates(img, [ys.ravel(), xs.ravel()], order=1, mode="nearest").reshape(r.shape)


@dataclass
class RingGeometry:
    """Measured mapping from nominal polar coords to where the print actually landed."""
    cx: float
    cy: float
    knots: np.ndarray  # nominal angles where the ring was measured
    dtheta: np.ndarray  # observed - nominal angle at each knot
    rscale: np.ndarray  # observed / nominal radius at each knot

    def locate(self, r, theta):
        th = theta + np.interp(theta, self.knots, self.dtheta, period=2 * np.pi)
        rr = r * np.interp(theta, self.knots, self.rscale, period=2 * np.pi)
        return rr, th


def measure_ring(ink_page: np.ndarray, cx: float, cy: float) -> tuple[RingGeometry | None, str]:
    """Track every black timing-ring segment to measure angular and radial warp.

    The start line just outside the ring gives the absolute angle; from there we
    walk around the ring, predicting each segment from its neighbour.
    """
    seg = 2 * np.pi / L.TIMING_SEGMENTS
    r_mid = (L.TIMING_R_IN + L.TIMING_R_OUT) / 2

    # rough ring radius: outermost dark band near 12 o'clock (lens distortion can move it a few %)
    th = np.radians(np.concatenate([np.linspace(-20, -3, 120), np.linspace(3, 20, 120)]))
    rs = np.arange(L.TIMING_R_IN - 20, L.TIMING_R_OUT * 1.08, 1.0)
    radial = _polar_sample(ink_page, cx, cy, rs[:, None], th[None, :]).mean(1)
    dark = np.nonzero(radial > 0.2)[0]
    if len(dark) == 0:
        return None, "timing ring not found; using nominal geometry"
    rho = rs[dark[-1]] / L.TIMING_R_OUT

    # absolute reference: the start line, which sticks out past the ring
    th = np.radians(np.linspace(-8, 8, 3201))
    rs = np.linspace(L.TIMING_R_OUT * rho + 15, L.START_LINE_R_OUT * rho - 15, 9)[:, None]
    prof = _polar_sample(ink_page, cx, cy, rs, th[None, :]).mean(0)
    if prof.max() - np.median(prof) < 0.25:
        return None, "start line not found; using nominal geometry"
    delta = float(th[np.argmax(prof)])

    knots, dths, rscales = [], [], []
    t_off = np.linspace(-0.9, 0.9, 37) * seg
    r_prof = np.linspace(-30, 30, 241)
    for k in range(L.TIMING_SEGMENTS // 2):
        nominal = (2 * k + 0.5) * seg
        if min(nominal, 2 * np.pi - nominal) < np.radians(2.5):
            continue  # the start line overlaps here
        pred = nominal + delta
        for _ in range(2):  # angular centroid of the black segment
            vals = _polar_sample(ink_page, cx, cy, (r_mid * rho + np.linspace(-7, 7, 5))[:, None],
                                 (pred + t_off)[None, :]).mean(0)
            w = np.clip(vals - 0.3, 0, None)
            if w.sum() < 1e-3:
                break
            pred = pred + float((w * t_off).sum() / w.sum())
        # outer edge of the segment, along its spoke
        radial = _polar_sample(ink_page, cx, cy, (L.TIMING_R_OUT * rho + r_prof)[:, None],
                               (pred + np.array([-0.2, 0, 0.2]) * seg)[None, :]).mean(1)
        dark = radial > 0.5
        idx = np.nonzero(dark[:-1] & ~dark[1:])[0]
        if len(idx) == 0 or w.sum() < 1e-3:
            continue
        i = idx[np.argmin(np.abs(r_prof[idx]))]  # crossing nearest the prediction
        frac = (radial[i] - 0.5) / max(radial[i] - radial[i + 1], 1e-6)
        r_edge = L.TIMING_R_OUT * rho + r_prof[i] + frac * (r_prof[1] - r_prof[0])
        new_delta, new_rho = pred - nominal, r_edge / L.TIMING_R_OUT
        if abs(new_delta - delta) > 0.4 * seg or abs(new_rho - rho) > 0.01:
            continue  # implausible jump: probably a speck or smudge
        delta, rho = new_delta, new_rho
        knots.append(nominal)
        dths.append(delta)
        rscales.append(rho)

    n_expected = L.TIMING_SEGMENTS // 2 - 4
    if len(knots) < 0.6 * n_expected:
        return None, f"timing ring unreadable ({len(knots)}/{n_expected} segments); using nominal geometry"
    knots, dths, rscales = map(np.array, (knots, dths, rscales))
    # light smoothing (median then mean) - the real warp is smooth
    def smooth(v, k=7):
        pad = np.pad(v, k, mode="wrap")
        med = np.array([np.median(pad[i : i + 2 * k + 1]) for i in range(len(v))])
        pad = np.pad(med, 2, mode="wrap")
        return np.convolve(pad, np.ones(5) / 5, mode="same")[2:-2]
    geo = RingGeometry(cx, cy, knots, smooth(dths), smooth(rscales))
    note = (f"ring: {len(knots)}/{n_expected} segments, rotation {np.degrees(np.median(dths)):+.2f} deg, "
            f"angular warp {np.degrees(np.ptp(geo.dtheta)):.2f} deg p-p, radial scale "
            f"{geo.rscale.min():.4f}-{geo.rscale.max():.4f}")
    return geo, note


# --- 6. sampling the disc ----------------------------------------------------
def sample_disc(ink_page: np.ndarray, p: L.Preset, cx: float, cy: float,
                geo: RingGeometry | None = None) -> np.ndarray:
    n_bands, n_frames = p.n_bands, p.frames_per_page
    sub = 3  # average a 3x3 grid of samples inside each cell
    offs = (np.arange(sub) + 0.5) / sub - 0.5
    b = (np.arange(n_bands)[:, None] + 0.5 + offs[None, :]).ravel()  # fractional band coords
    f = (np.arange(n_frames)[:, None] + 0.5 + offs[None, :]).ravel()
    r = L.R_IN + b / n_bands * (L.R_OUT - L.R_IN)
    th = L.THETA_START + f / n_frames * (L.THETA_END - L.THETA_START)
    rr, tt = np.broadcast_arrays(r[:, None], th[None, :])
    if geo is not None:
        rr, tt = geo.locate(rr, tt)
    vals = _polar_sample(ink_page, cx, cy, rr, tt)
    vals = vals.reshape(n_bands, sub, n_frames, sub).mean(axis=(1, 3))
    return np.clip(vals, 0.0, 1.0)


def _analyze(gray, cam):
    flat = flatten_lighting(rectify(gray, cam))
    to_ink, _ = tone_curve(flat)
    ink_page = to_ink(flat)
    cx, cy = refine_center(ink_page)
    geo, note = measure_ring(ink_page, cx, cy)
    return ink_page, cx, cy, geo, note


def read_page(photo: np.ndarray, preset_override: str | None = None, raw_geometry: bool = False) -> PageRead:
    """raw_geometry: sample the disc using only the corner marks (no lens/ring correction),
    letting the camera's lens distortion through as wow and pitch drift."""
    notes = []
    gray = photo if photo.ndim == 2 else cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    src, dst = find_markers(gray)
    cam = initial_camera(gray, src, dst)
    ink_page, cx, cy, geo, note = _analyze(gray, cam)
    raw = (ink_page, L.CX, L.CY, None)

    if geo is not None:
        # The ring + center dot give ~250 more known points: use them to solve for lens distortion,
        # then re-rectify so the header/strip/disc all line up, and re-measure the residual.
        th_obs = geo.knots + geo.dtheta
        r_obs = L.TIMING_R_OUT * geo.rscale
        obs = np.stack([cx + r_obs * np.sin(th_obs), cy - r_obs * np.cos(th_obs)], -1)
        nom = np.stack([L.CX + L.TIMING_R_OUT * np.sin(geo.knots), L.CY - L.TIMING_R_OUT * np.cos(geo.knots)], -1)
        obs = np.vstack([obs, [[cx, cy]]])
        nom = np.vstack([nom, [[L.CX, L.CY]]])
        photo_pts = np.vstack([src, cam.to_photo(obs)])
        page_pts = np.vstack([dst, nom])
        cam = fit_camera(cam, photo_pts, page_pts)
        notes.append(f"lens k1={cam.k1:+.4f} k2={cam.k2:+.4f}")
        ink_page, cx, cy, geo, note = _analyze(gray, cam)

    try:
        header = read_header(ink_page)
    except ValueError as e:
        if preset_override is None:
            raise DecodeError(f"could not read header ({e}); pass --preset to decode anyway")
        header = Header(L.PRESETS[preset_override].id, 0, 1, 0)
        notes.append(f"header unreadable ({e}); assuming {preset_override}, page 1")
    p = L.PRESETS[preset_override] if preset_override else L.PRESETS_BY_ID[header.preset_id]
    notes.append(f"center offset ({cx - L.CX:+.2f}, {cy - L.CY:+.2f}) px")
    notes.append(note)
    if raw_geometry:
        notes.append("disc sampled with raw corner-mark geometry")
        ink = sample_disc(p=p, ink_page=raw[0], cx=raw[1], cy=raw[2], geo=None)
    else:
        ink = sample_disc(ink_page, p, cx, cy, geo)
    return PageRead(header, ink, ink_page, notes)


def remove_specks(ink: np.ndarray, min_cells: int) -> np.ndarray:
    """Zero out connected marks smaller than min_cells (toner specks, dust)."""
    from scipy.ndimage import label

    labels, n = label(ink > 0, structure=np.ones((3, 3)))
    if n == 0:
        return ink
    sizes = np.bincount(labels.ravel())
    small = sizes < min_cells
    small[0] = False
    return np.where(small[labels], 0.0, ink)


def decode(photos: list[np.ndarray], preset_override: str | None = None, raw_geometry: bool = False,
           gl_iters: int = 80, noise_gate: float | None = None, seed: int = 0,
           despeckle: int = TEMPLATE_MIN_MARK):
    """Decode photos (any order) -> (audio, sample_rate, pages).

    Drawing sheets (blank templates) get extra treatment: faint guides are gated out, specks
    smaller than `despeckle` cells are dropped, darkness spans 40 dB, and playback uses a
    fixed gain so an empty sheet stays quiet."""
    reads = [read_page(ph, preset_override, raw_geometry) for ph in photos]
    reads.sort(key=lambda r: r.header.page_index)
    ids = {r.header.preset_id for r in reads}
    if len(ids) > 1 and not preset_override:
        raise DecodeError(f"photos come from different presets: {ids}")
    p = L.PRESETS[preset_override] if preset_override else L.PRESETS_BY_ID[reads[0].header.preset_id]
    expected = reads[0].header.page_count
    got = [r.header.page_index for r in reads]
    if not preset_override and got != list(range(expected)):
        warnings.warn(f"pages present {[g + 1 for g in got]} of {expected}; missing pages are skipped")

    ink = np.concatenate([r.ink for r in reads], axis=1)
    template = any(r.header.total_deciseconds == 0 for r in reads)
    if noise_gate is None:  # drawing sheets: hide the faint printed guides
        noise_gate = TEMPLATE_GATE if template else 0.0
    if noise_gate > 0:
        ink = np.where(ink < noise_gate, 0.0, (ink - noise_gate) / (1 - noise_gate))
    if template and despeckle > 0:
        ink = remove_specks(ink, despeckle)
    total = reads[0].header.total_deciseconds
    length = int(total / 10 * p.sr) if total and len(reads) == expected else None
    mag = ink_to_magnitude(ink, replace(p, db_range=TEMPLATE_DB_RANGE) if template else p)
    y = griffin_lim(mag, p.n_fft, p.hop, n_iter=gl_iters, seed=seed, length=length)
    peak = np.max(np.abs(y))
    if template:
        # fixed gain so an empty sheet stays quiet instead of amplifying specks to full volume;
        # only scale down if it would clip.
        gain = min(TEMPLATE_GAIN, 0.89 / peak) if peak > 0 else 1.0
    else:
        gain = 0.89 / peak if peak > 0 else 1.0  # recordings: normalize to -1 dBFS
    y = y * gain
    return y.astype(np.float32), p.sr, reads
