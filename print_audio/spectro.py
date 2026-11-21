"""STFT, mel-band pooling and Griffin-Lim phase reconstruction (numpy only)."""

import numpy as np

from .layout import Preset


def _window(n_fft: int) -> np.ndarray:
    return np.hanning(n_fft + 1)[:-1].astype(np.float64)  # periodic Hann


def stft(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Complex STFT, shape (n_fft//2+1, n_frames). Centered (padded by n_fft//2)."""
    pad = n_fft // 2
    x = np.pad(x, (pad, pad))
    n_frames = 1 + max(0, (len(x) - n_fft) // hop)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * _window(n_fft)[None, :]
    return np.fft.rfft(frames, axis=1).T


def istft(spec: np.ndarray, n_fft: int, hop: int, length: int | None = None) -> np.ndarray:
    win = _window(n_fft)
    frames = np.fft.irfft(spec.T, n=n_fft, axis=1) * win[None, :]
    n_frames = frames.shape[0]
    assert n_fft % hop == 0, "overlap-add assumes hop divides n_fft"
    R = n_fft // hop
    blocks = np.zeros((n_frames + R - 1, hop))
    wblocks = np.zeros((n_frames + R - 1, hop))
    f3 = frames.reshape(n_frames, R, hop)
    w2 = (win**2).reshape(R, hop)
    for r in range(R):  # loop over overlap offsets, not frames
        blocks[r : r + n_frames] += f3[:, r, :]
        wblocks[r : r + n_frames] += w2[r]
    y = blocks.ravel() / np.maximum(wblocks.ravel(), 1e-8)
    pad = n_fft // 2
    y = y[pad:]
    if length is not None:
        y = y[:length] if len(y) >= length else np.pad(y, (0, length - len(y)))
    return y


def griffin_lim(mag: np.ndarray, n_fft: int, hop: int, n_iter: int = 80,
                momentum: float = 0.99, seed: int = 0, length: int | None = None) -> np.ndarray:
    """Fast Griffin-Lim (Perraudin et al. 2013): find a signal whose STFT magnitude matches `mag`."""
    rng = np.random.default_rng(seed)
    angles = np.exp(2j * np.pi * rng.random(mag.shape))
    prev = np.zeros_like(mag, dtype=np.complex128)
    n_samples = n_fft + hop * (mag.shape[1] - 1) - n_fft // 2 * 2
    for _ in range(n_iter):
        y = istft(mag * angles, n_fft, hop, length=n_samples)
        rebuilt = stft(y, n_fft, hop)[:, : mag.shape[1]]
        accel = rebuilt - (momentum / (1 + momentum)) * prev
        prev = rebuilt
        angles = accel / np.maximum(np.abs(accel), 1e-12)
    return istft(mag * angles, n_fft, hop, length=length)


# --- mel bands -------------------------------------------------------------
def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def band_centers_hz(p: Preset) -> np.ndarray:
    """Center frequency of each radial band, evenly spaced on the mel scale."""
    lo, hi = hz_to_mel(p.fmin), hz_to_mel(p.fmax)
    m = lo + (np.arange(p.n_bands) + 0.5) * (hi - lo) / p.n_bands
    return mel_to_hz(m)


def band_matrix(p: Preset) -> np.ndarray:
    """(n_bands, n_bins) weights; each row averages power over one mel band.

    Bands narrower than one FFT bin (low frequencies) fall back to linear
    interpolation at the band center so no band is ever empty.
    """
    n_bins = p.n_fft // 2 + 1
    bin_hz = np.arange(n_bins) * p.sr / p.n_fft
    bin_mel = hz_to_mel(bin_hz)
    lo, hi = hz_to_mel(p.fmin), hz_to_mel(p.fmax)
    width = (hi - lo) / p.n_bands
    centers = lo + (np.arange(p.n_bands) + 0.5) * width
    W = np.zeros((p.n_bands, n_bins))
    for b, c in enumerate(centers):
        w = np.clip(1.0 - np.abs(bin_mel - c) / width, 0.0, None)
        if w.sum() < 1.0:  # band thinner than an FFT bin: interpolate instead
            f = mel_to_hz(c) / (p.sr / p.n_fft)
            i = int(np.floor(f))
            frac = f - i
            w = np.zeros(n_bins)
            w[i] = 1 - frac
            if i + 1 < n_bins:
                w[i + 1] = frac
        W[b] = w / w.sum()
    return W


def bands_to_bins(p: Preset) -> np.ndarray:
    """(n_bins, n_bands) linear interpolation from band centers back to FFT bins."""
    n_bins = p.n_fft // 2 + 1
    bin_mel = hz_to_mel(np.arange(n_bins) * p.sr / p.n_fft)
    lo, hi = hz_to_mel(p.fmin), hz_to_mel(p.fmax)
    pos = (bin_mel - lo) / (hi - lo) * p.n_bands - 0.5  # fractional band index
    M = np.zeros((n_bins, p.n_bands))
    for k, x in enumerate(pos):
        if x < -0.5 or x > p.n_bands - 0.5:
            continue  # outside the printed range: silence
        x = float(np.clip(x, 0, p.n_bands - 1))
        i = int(np.floor(x))
        frac = x - i
        M[k, i] = 1 - frac
        if i + 1 < p.n_bands:
            M[k, i + 1] = frac
    return M


def audio_to_bands_db(x: np.ndarray, p: Preset) -> np.ndarray:
    """Mel-band magnitude in dB, shape (n_bands, n_frames)."""
    power = np.abs(stft(x, p.n_fft, p.hop)) ** 2
    band_power = band_matrix(p) @ power
    return 10.0 * np.log10(band_power + 1e-12)


def db_to_ink(db: np.ndarray, p: Preset) -> np.ndarray:
    """Map dB to ink coverage in [0, 1] (0 = white paper/silence, 1 = black/loudest)."""
    top = db.max()
    return np.clip((db - (top - p.db_range)) / p.db_range, 0.0, 1.0)


def ink_to_magnitude(ink: np.ndarray, p: Preset) -> np.ndarray:
    """Inverse of db_to_ink (up to overall level), returning linear STFT magnitudes."""
    db = ink * p.db_range - p.db_range  # loudest = 0 dB
    band_mag = 10.0 ** (db / 20.0)
    band_mag[ink <= 0.0] = 0.0  # pure white is true silence
    return bands_to_bins(p) @ band_mag
