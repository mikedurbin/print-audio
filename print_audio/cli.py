"""print-audio command line: encode / simulate / decode / roundtrip."""

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np


def _save_pages(pages, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, im in enumerate(pages):
        path = out_dir / f"{stem}-p{i + 1:02d}.png"
        im.save(path, dpi=(300, 300))
        paths.append(path)
    pdf = out_dir / f"{stem}.pdf"
    pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=300.0)
    print(f"wrote {len(pages)} page(s): {pdf}")
    return paths


def _write_wav(path: Path, y, sr):
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, y, sr)
    print(f"wrote {path}  ({len(y) / sr:.1f} s @ {sr} Hz)")


def _unrolled(reads) -> np.ndarray:
    """Decoded spectrogram as a flat picture (time left->right, low freq at bottom)."""
    ink = np.concatenate([r.ink for r in reads], axis=1)
    return (255 * (1 - ink[::-1])).astype(np.uint8)


def cmd_encode(a):
    from .encode import blank_sheet, encode

    if a.blank:
        if a.audio:
            sys.exit("--blank makes an empty sheet; don't pass an audio file with it")
        pages, p = blank_sheet(a.preset, a.label, guides=not a.no_guides)
        _save_pages(pages, Path(a.out), f"blank-{p.name}")
        return
    if not a.audio:
        sys.exit("give an audio file to encode, or --blank for an empty drawing sheet")
    pages, p = encode(a.audio, a.preset, a.label)
    _save_pages(pages, Path(a.out), Path(a.audio).stem)


def cmd_simulate(a):
    from .simulate import simulate

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(a.pages):
        page = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
        seed = None if a.seed is None else a.seed + i
        photo = simulate(page, a.severity, seed)
        dst = out / (Path(src).stem + f"-photo-s{a.severity:g}.jpg")
        cv2.imwrite(str(dst), photo, [cv2.IMWRITE_JPEG_QUALITY, 97])
        print(f"wrote {dst}")


def cmd_decode(a):
    from .decode import decode

    photos = [cv2.imread(p, cv2.IMREAD_COLOR) for p in a.photos]
    for p, ph in zip(a.photos, photos):
        if ph is None:
            sys.exit(f"could not read image {p}")
    y, sr, reads = decode(photos, a.preset, a.raw_geometry, a.iters, a.gate)
    for r in reads:
        print(f"page {r.header.page_index + 1}/{r.header.page_count}: " + "; ".join(r.notes))
    _write_wav(Path(a.out), y, sr)
    if a.debug:
        dbg = Path(a.out).with_suffix("")
        cv2.imwrite(f"{dbg}-spectrogram.png", _unrolled(reads))
        print(f"wrote {dbg}-spectrogram.png")


def cmd_roundtrip(a):
    """Encode, then decode both the clean pages and simulated photos of them."""
    from .decode import decode
    from .encode import encode
    from .simulate import simulate

    out = Path(a.out)
    stem = Path(a.audio).stem
    t = time.time()
    pages, p = encode(a.audio, a.preset, a.label)
    page_paths = _save_pages(pages, out, f"{stem}-{p.name}")
    print(f"  encode: {time.time() - t:.1f}s")

    clean = [cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE) for pp in page_paths]
    t = time.time()
    y, sr, reads = decode(clean, gl_iters=a.iters)
    _write_wav(out / f"{stem}-{p.name}-clean.wav", y, sr)
    print(f"  decode (clean pages, i.e. format + phase-reconstruction loss only): {time.time() - t:.1f}s")

    for sev in a.severity:
        t = time.time()
        photos = [simulate(pg, sev, a.seed + i) for i, pg in enumerate(clean)]
        for i, ph in enumerate(photos):
            cv2.imwrite(str(out / f"{stem}-{p.name}-p{i + 1:02d}-photo-s{sev:g}.jpg"), ph,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        y, sr, reads = decode(photos, gl_iters=a.iters, raw_geometry=a.raw_geometry)
        for r in reads:
            print(f"  s={sev:g} page {r.header.page_index + 1}: " + "; ".join(r.notes))
        _write_wav(out / f"{stem}-{p.name}-photo-s{sev:g}.wav", y, sr)
        cv2.imwrite(str(out / f"{stem}-{p.name}-photo-s{sev:g}-spectrogram.png"), _unrolled(reads))
        print(f"  simulate+decode s={sev:g}: {time.time() - t:.1f}s")


LABEL_HELP = ("custom text under the disc, replacing the technical caption and printing instructions; "
              "{page} and {pages} are filled in, \\n starts a new line, '' prints nothing")


def main(argv=None):
    from .layout import PRESETS

    ap = argparse.ArgumentParser(prog="print-audio", description="Audio as printable polar spectrograms.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("encode", help="audio file -> printable PDF/PNG pages")
    e.add_argument("audio", nargs="?")
    e.add_argument("--blank", action="store_true",
                   help="make an empty sheet to draw on (faint pitch rings and second marks as guides)")
    e.add_argument("--no-guides", action="store_true", help="with --blank: leave the disc completely empty")
    e.add_argument("-p", "--preset", choices=list(PRESETS), default="standard")
    e.add_argument("--label", default=None,
                   help=LABEL_HELP)
    e.add_argument("-o", "--out", default="out")
    e.set_defaults(func=cmd_encode)

    s = sub.add_parser("simulate", help="page PNGs -> fake phone photos of the printout")
    s.add_argument("pages", nargs="+")
    s.add_argument("-s", "--severity", type=float, default=0.5, help="0 (pristine) .. 1 (rough)")
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("-o", "--out", default="out")
    s.set_defaults(func=cmd_simulate)

    d = sub.add_parser("decode", help="photos of pages -> audio")
    d.add_argument("photos", nargs="+")
    d.add_argument("-o", "--out", default="out/decoded.wav")
    d.add_argument("-p", "--preset", choices=list(PRESETS), default=None,
                   help="force a preset (only needed if the header can't be read)")
    d.add_argument("--iters", type=int, default=80, help="Griffin-Lim iterations")
    d.add_argument("--gate", type=float, default=None,
                   help="treat ink below this level (0..1) as silence; tames paper hiss "
                        "(default 0, or 0.3 for --blank drawing sheets so the guides stay silent)")
    d.add_argument("--raw-geometry", action="store_true",
                   help="read the disc using only the corner marks, skipping lens/timing-ring correction "
                        "(lets camera distortion through as wow and pitch drift)")
    d.add_argument("--debug", action="store_true", help="also write the decoded spectrogram as a PNG")
    d.set_defaults(func=cmd_decode)

    r = sub.add_parser("roundtrip", help="encode + simulate + decode, writing every stage")
    r.add_argument("audio")
    r.add_argument("-p", "--preset", choices=list(PRESETS), default="standard")
    r.add_argument("--label", default=None,
                   help=LABEL_HELP)
    r.add_argument("-s", "--severity", type=float, nargs="+", default=[0.2, 0.6, 1.0])
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--iters", type=int, default=80)
    r.add_argument("--raw-geometry", action="store_true")
    r.add_argument("-o", "--out", default="out")
    r.set_defaults(func=cmd_roundtrip)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
