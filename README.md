# print-audio

Store audio as a printed **polar spectrogram**, then play it back from a photo of the page.
The point is to get a new kind of lossy "recording medium": printer, paper and camera
flaws turn into sound artifacts that belong to this format.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -e .

# encode -> simulate a print+photo at a few damage levels -> decode, writing every stage to out/
.venv/bin/print-audio roundtrip samples/synth.wav -s 0.2 0.6 1.0

# or step by step
.venv/bin/print-audio encode my.wav -p standard -o out        # -> out/my.pdf + out/my-p01.png ...
.venv/bin/print-audio simulate out/my-p01.png -s 0.5 -o out   # fake phone photo
.venv/bin/print-audio decode photo1.jpg photo2.jpg -o out/back.wav --debug
```

By default each page carries a technical caption (preset, frequency range, timestamps) plus printing
instructions. `--label` replaces both with your own text: `{page}` and `{pages}` are filled in, `\n`
starts a new line (up to 3 lines fit), and `--label ''` leaves the area blank. The decoder doesn't read
the label, so it's purely for humans.

```bash
.venv/bin/print-audio encode song.wav --label 'For Dave, who likes a puzzle\nside {page} of {pages}'
```

### Drawing sheets

```bash
.venv/bin/print-audio encode --blank -p standard -o out    # -> out/blank-standard.pdf
# draw on the printout, photograph it, then:
.venv/bin/print-audio decode drawing.jpg -o out/drawing.wav --debug
```

`--blank` prints an empty disc with all the registration marks. Faint dotted guides show each C
(octave rings, labeled next to the start line) and each second (spokes, numbered outside the ring).
`--no-guides` leaves the disc completely empty. The guides are printed light enough that the decoder
gates them out. The header marks the sheet as a drawing, and the decoder then does four things:

- treats ink below 0.3 as silence (`--gate` overrides this)
- drops specks smaller than about 8 cells as dust
- maps white-to-black onto 40 dB instead of 72, so a mid-gray mark is quieter but still audible
- plays back at a fixed gain instead of normalizing, so an empty sheet stays silent

What to draw:
- **A circle arc** holds a steady pitch. Arcs on several rings make a chord.
- **A spiral** glides in pitch.
- **A radial stroke** is a click or snare hit. It covers every frequency, so it's much louder than a
  ring.
- **Shading** gives quieter noise, and **thickness** sets loudness. A broad marker is about 20 dB
  louder than a ballpoint line, and a fine pen is quieter still.

To try it for real, print the PDF (actual size or fit-to-page both work), photograph each page flat with
all four corner marks visible, and `decode` the photos. Page order doesn't matter, because each page
records its own number.

## Reading the disc

- **Angle = time.** Time runs clockwise from the line at 12 o'clock.
- **Radius = frequency** on a mel scale, with lows at the center and highs at the rim.
- **Darkness = loudness.** White paper is silence and black is the loudest moment in the file
  (72 dB of range).

Putting lows at the center works because of the geometry. The center has the least circumference,
so it gets the fewest pixels per second. Low frequencies change slowly and need the least time detail,
so they lose little there. This is roughly a constant-Q layout.

| preset | per page | sample rate | top freq | radial bands |
|---|---|---|---|---|
| `lofi` | 30 s | 16 kHz | 5.5 kHz | 160 |
| `standard` | 15 s | 22.05 kHz | 9.5 kHz | 256 |
| `hifi` | 6 s | 32 kHz | 14.5 kHz | 384 |

## What's on the page

- **4 ArUco corner marks.** These give the initial perspective correction.
- **Timing ring** (512 segments) and **center dot**. The decoder tracks about 250 ring segments and
  uses them to fit the camera's **lens distortion**. It then re-rectifies the photo and measures any
  remaining angular or radial warp.
- **Start line** at 12 o'clock. It marks t = 0 and fixes the absolute rotation.
- **16-step gray strip.** It calibrates the printer and camera tone curve, so ink density is measured
  rather than assumed.
- **48-bit header.** It holds the preset, page number, page count, total length and a checksum.
- Lighting is flattened by fitting a smooth field to the blank paper margins.

## Where the sound of the format comes from

| on paper / in the photo | in the audio |
|---|---|
| no phase is stored at all | Griffin-Lim reconstruction: phasey, slightly metallic, "underwater" |
| few pixels per second near the center | bass and kick drums smear in time |
| blur along the circle | time smear, like reverb |
| blur along the radius | frequency smear, chorus-like |
| halftone dots, toner noise, JPEG | a quiet broadband "paper hiss" (`--gate 0.05` suppresses it) |
| dot gain crushing dark tones | loud passages compress |
| specks, smudges, pen marks | short tonal bursts at a specific time and pitch |
| lens distortion (`--raw-geometry`) | wow and pitch drift |

The `*-clean.wav` from `roundtrip` decodes the perfect page image. It isolates the format's built-in
loss (mel pooling plus phase reconstruction) from the print-and-photo damage.

## Code map

- `print_audio/layout.py` holds page geometry and presets. It is the contract between encoder and decoder.
- `print_audio/spectro.py` covers STFT, mel bands and Griffin-Lim (numpy only).
- `print_audio/encode.py` renders audio to pages.
- `print_audio/simulate.py` fakes printing (dot gain, banding, halftone, specks) and photographing
  (perspective, barrel lens, defocus, lighting, noise, JPEG).
- `print_audio/decode.py` handles registration, the lens fit, tone calibration, header, ring tracking
  and sampling.
