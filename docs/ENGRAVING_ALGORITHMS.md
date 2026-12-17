# Non-AI Portrait Engraving Architecture & Developer Guide

This document explains the mathematical pipelines, implementation details, parameter trade-offs, and concrete extension paths for both deterministic portrait engraving scripts:

- **`copperplate_engraving.py` ([MELLAN](https://github.com/hamorjoshua/MELLAN))** — Continuous relief-warped intaglio / banknote engraving (black ink lines on white paper, oval vignette, diagonal background ruling), named after 17th-century master engraver Claude Mellan.
- **`woodcut_scratchboard.py` ([WARD](https://github.com/hamorjoshua/WARD))** — High-contrast white-line woodcut / scratchboard relief print (white gouge marks carved into solid black ink, speckled block background, hand-cut rectangular frame), named after American wood engraver Lynd Ward.

Both tools are 100% deterministic and rely solely on `numpy` and `opencv-python`.

---

## 1. Preparing a photograph

Both repositories ship the same `engraving_core.py`. The web worker caches
one prepared photo, discarding it when the source, working size, isolation
or exposure setting changes. The renderer never modifies the cached arrays.

- The default working size is 1600 px along the longer edge. An existing
  alpha channel with transparency supplies the matte, including holes and
  soft edges. Premultiplication before resizing prevents hidden colours
  from appearing along the outline. Opaque images use a 500 px GrabCut proxy.
- For a studio backdrop, median Lab colour and median absolute deviation
  on the upper sides identify reliable background seeds. Hair can extend
  through the top and shoulders can touch the sides. A second GrabCut pass
  uses a soft head-and-shoulders prior if less than 35% of the lower
  centre is selected, including on a uniform studio wall. The retry also
  runs for weak selections on busy backdrops. It must increase coverage
  without swallowing the frame. When the torso was missing, its coverage
  must improve as well. A local linear fit to full-size luminance refines the outline.
  Very small or unsuccessful selections fall back to the whole image.
- A bounded exposure correction uses the first and 99th percentiles inside
  the mask. Correction fades out for both flat and already broad ranges.
  The *Auto exposure* switch controls this step. Bilateral filtering
  smooths grain. Normalized Gaussian convolution
  `blur(luma × mask) / max(blur(mask), 0.03)` prevents the backdrop from
  dominating the illumination and relief maps. Broad blurs use a reduced
  grid to save work in WebAssembly.
- Local tone recovery blends the photograph with a percentile-scaled
  reflectance ratio. *Feature detail* adjusts local contrast and the
  light and dark accents from two scales of fine detail.

## 2. Continuous screens and ink coverage

Both renderers use continuous phase-modulated screens inspired by
Ostromoukhov’s *Digital Facial Engraving* (SIGGRAPH 1999). A smooth field
combines two scales of subject relief, a broad arch that decreases at
shoulder height and seeded low-frequency noise. Each layer adds a
different multiple of the field to its projected coordinates. The
background ruling stays straight.

For a period `P`, the triangle wave
`abs(2 × fract(phase / P) - 1)` measures distance from the nearest stroke
centre in half-periods. The edge ramp spans one output pixel by default.
Its value is limited by the available stroke and gap widths. This keeps
a very fine cut visible and lets a zero-width layer disappear completely.

### MELLAN

The default −7° primary lines cover most of the tone. A +54° screen
appears above darkness 0.56 and a −62° screen above 0.76. For target
ink fraction `D` and secondary and tertiary widths `b` and `c`, the
primary width is `1 - (1 - D) / ((1 - b) × (1 - c))`, limited to 0–0.76.
The product of the three open-paper fractions estimates how much light
remains after crossing. This avoids a step in darkness at either threshold.

Dark creases and point highlights accent facial features. A dark contour
and paper gap separate the figure from the −34° background ruling. Its
default coverage is 0.13. Set it to zero for white paper. The oval uses
radii 0.44 times the width and 0.47 times the height. Its horizontal
centre follows the foreground matte's centre of mass, constrained to
45–55% of the width. This leaves at least 1% of paper on both sides.
An empty or full matte keeps the oval centred.

### WARD

After a soft highlight transition, black and white points and gamma shape
the light to be cut from the block. The +48° cross-gouge takes a fraction
`b` of the lower midtones. The −10° primary cut has width
`(tone - b) / (1 - b)`, compensating for overlap. Short tapered +68° cuts
depend on light in hair and clothing, local edge strength and a seeded
noise field. The darkest pixels stay inked. Bright ridges, an inside
bevel, dark valleys and rescued glints keep the face and silhouette clear.
The optional pinholes and hand-cut frame use the same design coordinates
at both output sizes. Multiplying paper tooth by
`1 - foreground × valley` protects dark lashes, pupils and creases while
leaving the background grain intact.

## 3. Print resolution

`--work-dim` sets the design grid. `--print-scale 2` maps each output
pixel centre back to that grid at `(index + 0.5) / 2 - 0.5`. Soft fields
are interpolated and the periodic screens are evaluated again at these
coordinates. The number of lines stays the same. The high-resolution
image is painted in 128-row strips using global coordinates to limit
temporary memory and avoid seams. During slider drags, the worker reuses half-size
copies of the prepared fields and adjusts the period and displacement.
Releasing the slider restores the requested working size and PNG scale.
The worker transfers grayscale bytes directly to the preview. It encodes
a lossless PNG only on download or share. At 100% zoom, very large
prints span two canvases to stay within mobile canvas size limits.

---

## 4. Parameter Tuning Reference

| Parameter | Script(s) | Effect of Increasing | Effect of Decreasing |
| :--- | :--- | :--- | :--- |
| `--work-dim` | Both | Fits more strokes in the portrait | Faster, chunkier print look |
| `--line-period` | Both | Bolder, more graphic woodcut/poster feel | Finer, banknote-like delicacy |
| `--warp-strength` | Both | Stronger 3D topographic bending over face/folds | Flatter, more mechanical parallel ruling |
| `--shadow-lift` | Copperplate | Opens up dark cheeks and black clothing | Higher contrast, heavier shadows |
| `--crosshatch-threshold` | Copperplate | Cleaner single-line skin; hatching only in deep shadows | Earlier diamond cross-hatching across cheeks |
| `--white-clip` / `--black-clip` | Woodcut | Narrowing the gap increases stark chiaroscuro drama | Widening the gap expands the hatched midtone zone |
| `--bg-angle` | Copperplate | Rotates straight background ruling lines | Rotates opposite direction |

---

## 5. Regional screens and SVG geometry

### Local direction and spacing

Each optional grayscale mask follows the orientation and framing of
the source photo. White applies the local screen, black preserves the
underlying screen and intermediate grays blend their coverage. Keep the
transition narrow to avoid broad patches of double hatching. All
foreground layers in a region rotate together and keep their relative
spacing. Blending the coverages avoids the phase discontinuities that
would result from multiplying absolute coordinates by a varying angle.
Background ruling, grain, silhouettes and frames stay independent.

| Mask, in priority order | Rotation from global screen | Spacing factor |
| --- | ---: | ---: |
| Skin | 0° | 1.00 |
| Hair | −55° | 0.75 |
| Clothing | +30° | 1.30 |

Skin defaults to the original screen so a white skin mask can protect
the face from an overlapping hair or clothing selection. The browser
keeps selections for the current photo only. In Python, pass
`regions={"hair": Region(mask, -55, 0.75)}` with a 2D unsigned 8- or
16-bit mask. Import `Region` from `engraving_core`.

### Vector print

The SVG exporter reconstructs both edges of each varying-width stripe
from the signed offset `(width - triangle_wave) × period / 2`. It combines
the layers in floating point, including the frame, key lines and carved
details. Marching squares traces the half-ink boundary on a 2× design
grid before 8-bit quantization. Shared edge identifiers join strips.
Bilinear saddle decisions preserve diagonal connections and a paper
margin closes strokes at the page boundary.

The resulting closed polygons are simplified to 0.1 design pixels
and stored in 0.05 px units. Even-odd filling keeps holes open in
solid ink. The SVG contains a white sheet and black path geometry.
It scales independently of PNG print size. Very fine marks may fall
between grid samples, and the vector edges can differ slightly from
antialiased PNG pixels. Increase working size for more detail. For a
pen plotter, use outline mode or convert fills to strokes in the
plotter software. The export has no single-line toolpaths.

## 6. Choosing a source portrait

A contrasting wall makes the silhouette easier to isolate. A side
light models the facial planes and a rim light picks out hair and
shoulders. Dark textured fabrics give WARD useful ridges to carve.
If the wall and shirt are indistinguishable, use a transparent PNG
cutout to supply the silhouette directly.
