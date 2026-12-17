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
  through the top and shoulders can touch the sides. If the backdrop varies
  strongly and the selection misses the torso or most of the subject, a
  second pass uses a soft head-and-shoulders prior. The larger selection
  wins. A local linear fit to full-size luminance refines the outline.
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
radii 0.44 times the width and 0.47 times the height.

### WARD

After a soft highlight transition, black and white points and gamma shape
the light to be cut from the block. The +48° cross-gouge takes a fraction
`b` of the lower midtones. The −10° primary cut has width
`(tone - b) / (1 - b)`, compensating for overlap. Short tapered +68° cuts
depend on light in hair and clothing, local edge strength and a seeded
noise field. The darkest pixels stay inked. Bright ridges, an inside
bevel, dark valleys and rescued glints keep the face and silhouette clear.
The optional pinholes and hand-cut frame use the same design coordinates
at both output sizes.

## 3. Print resolution

`--work-dim` sets the design grid. `--print-scale 2` maps each output
pixel centre back to that grid at `(index + 0.5) / 2 - 0.5`. Soft fields
are interpolated and the periodic screens are evaluated again at these
coordinates. The number of lines stays the same. The high-resolution
image is painted in 128-row strips using global coordinates to limit
temporary memory and avoid seams. The worker encodes an 8-bit grayscale
PNG directly. Zoom, preview, download and share use this same result.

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

## 5. High-Impact Paths for Expansion & Improvement

Both scripts represent a clean baseline for fully automatic, single-pass processing. Below are the highest-leverage upgrades to move from "strong algorithmic filter" to "master-engraver control," ordered roughly from easiest to most ambitious.

### 1. Region-Aware Multi-Masking (Highest Visual Impact)
**Current limitation:** A single primary screen angle and warp covers hair, skin, eyes, and clothing simultaneously. Real engravers change stroke direction, spacing, and style per material.
**How to improve:**
- Accept optional grayscale region masks (`--mask-hair`, `--mask-skin`, `--mask-clothes`) painted quickly in Photoshop/Procreate or exported from a lightweight face-parsing pass.
- Assign each region its own screen parameters:
  - **Hair:** Tighter `line_period` (`0.7×`), stronger flow-field alignment (structure tensor tangent), and higher white-ridge gain.
  - **Skin:** Smooth, low-curvature relief warp with a high `crosshatch_threshold` so cheeks stay luminous.
  - **Clothing:** Coarser spacing (`1.2×`), heavier cross-hatching, and an independent diagonal angle so the torso visually separates from the neck and jaw.

### 2. True 3D Geometry-Driven Warp Fields
**Current limitation:** Both scripts approximate 3D surface elevation using blurred image luminance (`relief`). This works well under frontal or side-key studio lighting, but fails if a photo has cast shadows (e.g., a shadow from a hat or tree branch bends the lines as if it were a dent in the face).
**How to improve:**
- Replace the luminance relief map with a **3D facial surface normal or depth map** (for example, fitting a 3D Morphable Model or MediaPipe Face Mesh to extract smooth UV coordinates across the face).
- Evaluating the engraving wave directly in **3D UV texture space** makes lines wrap authentically around the nose bridge, eye sockets, cheekbones, and chin regardless of lighting direction.

### 3. Interactive Directional Guide Curves (Artist-in-the-Loop)
**Current limitation:** Automatic fields cannot infer artistic intent (such as sweeping curves around a cheekbone or radiating strokes along a braid).
**How to improve:**
- Add a lightweight input format (e.g., a JSON list of 5–15 polylines drawn by the user over the photo).
- Interpolate those sparse tangent vectors across the full image via **Radial Basis Functions (RBF)** or **Laplace / harmonic diffusion**, then integrate a smooth scalar phase field `φ(x, y)` whose gradient aligns with the interpolated field (`∇φ ⊥ T`).
- This keeps 100% continuous, unbroken lines while giving the artist exact directional control.

### 4. True Vector (SVG) & Pen-Plotter Export
**Current limitation:** Both scripts output raster PNGs.
**How to improve:**
- Extract the zero-crossings (iso-contours) of each continuous screen `u(x, y) = k * period` using **Marching Squares** (`skimage.measure.find_contours` or custom NumPy lookup).
- For each sampled point along a contour polyline, compute local stroke half-width from `darkness(x, y)` (or `tone(x, y)` in woodcut mode), offset left and right along the curve normal, and emit closed filled `<path>` polygons in an SVG.
- For pen plotters (Axidraw, Cricut), emit centerlines with multi-pass offsets instead of filled polygons.

### 5. Real-Time WebGL Shader Port
**Current limitation:** The offline app reuses photo preparation, but recomputes the screens in a Python worker after each edit.
**How to improve:**
- Because Stages 2–4 in both pipelines are pure per-pixel math over Gaussian blurs, the entire rendering loop translates directly into a **WebGL2 / GLSL fragment shader** (using separable Gaussian blur passes in framebuffers).
- Users can drag sliders for spacing, warp amplitude, chiaroscuro clipping, cross-hatch thresholds, and border grain at 60 FPS in a browser, then export full-resolution PNGs.

### 6. Optimizing Source Portraits (Including AI-Staged Reference Shots)
When pairing these non-AI engraving engines with studio photography or AI-staged three-quarter portraits, source preparation dramatically improves output quality:
- **Plain, contrasting backdrop:** A solid mid-gray or dark neutral background makes GrabCut silhouette extraction nearly flawless.
- **Sculptural side-key lighting + rim light:** Rembrandt or 45° side lighting creates clean tonal planes for the 3D relief warp, while a subtle backlight/rim light along the hair and shoulders gives the woodcut white-ridge detector crisp edges to carve.
- **Clothing contrast:** Dark textured fabrics (wool, denim, knit turtlenecks) work especially well in woodcut mode because the ridge extractor picks up natural folds without overwhelming the face.
