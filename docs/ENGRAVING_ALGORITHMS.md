# Non-AI Portrait Engraving Architecture & Developer Guide

This document explains the mathematical pipelines, implementation details, parameter trade-offs, and concrete extension paths for both deterministic portrait engraving scripts:

- **`copperplate_engraving.py` ([MELLAN](https://github.com/hamorjoshua/MELLAN))** — Continuous relief-warped intaglio / banknote engraving (black ink lines on white paper, oval vignette, diagonal background ruling), named after 17th-century master engraver Claude Mellan.
- **`woodcut_scratchboard.py` ([WARD](https://github.com/hamorjoshua/WARD))** — High-contrast white-line woodcut / scratchboard relief print (white gouge marks carved into solid black ink, speckled block background, hand-cut rectangular frame), named after American wood engraver Lynd Ward.

Both tools are 100% deterministic and rely solely on `numpy` and `opencv-python`.

---

## 1. Core Design Insight: Why Continuous Warped Screens Beat Streamlines

Early non-photorealistic rendering (NPR) prototypes often trace individual streamlines through an Edge Tangent Flow (ETF) field. While streamlines work well for abstract textures or coarse woodcuts, they frequently fail on human portraits because:

1. **Broken strokes destroy facial likeness:** Random seed placement causes lines to start, stop, or fork directly across pupils, eyelids, nostrils, and lips.
2. **Spacing collisions create blotches:** Converging vector fields crowd lines into dark clumps while diverging fields leave awkward white gaps.

Both scripts avoid these failure modes by using **continuous phase-modulated threshold screens** (inspired by Victor Ostromoukhov's SIGGRAPH 1999 *Digital Facial Engraving* framework). Instead of drawing individual curves, each script evaluates an analytic periodic triangle wave over a smoothly warped coordinate field `u(x, y)` and compares it against local image tone:

- Every line remains **unbroken and uniformly spaced**.
- Sub-pixel tonal edges (eyelashes, lip boundaries, collar seams) are reproduced cleanly because stroke thickness varies continuously at every pixel.
- Execution is fully vectorized in NumPy/OpenCV (running in ~2–4 seconds at 1600 px on CPU, and trivially portable to a 60 FPS GPU fragment shader).

---

## 2. Pipeline A: Copperplate / Banknote Engraving — MELLAN (`copperplate_engraving.py`)

**Repository:** [github.com/hamorjoshua/MELLAN](https://github.com/hamorjoshua/MELLAN)

### Visual Model

Intaglio copperplate printing builds tone by cutting black ink grooves of varying width into a white paper surface. Highlights drop out cleanly to pure white; midtones carry single-direction curved lines; shadows add intersecting cross-hatch screens without ever crushing into solid black blobs.

### Stage-by-Stage Breakdown

#### Stage 1: Resolution Normalization & Subject Masking (`estimate_foreground_mask`)
- Input portraits are resized so the longest edge equals `work_dim` (default `1600` px) using `cv2.INTER_CUBIC` when upscaling or `cv2.INTER_AREA` when downscaling. Working at 1600+ px ensures thin anti-aliased lines stay sharp even on small source photos.
- To separate the figure from the background without neural segmentation, `cv2.grabCut` runs on a 500 px downscaled copy using a centered portrait bounding box `(0.05w, 0.03h, 0.90w, 0.96h)` for 5 iterations.
- A 7×7 elliptical morphological closing fills interior holes, and the mask is upsampled and feathered with `GaussianBlur(sigma=4.0)` to produce `fg` and `bg = 1.0 - fg`.

#### Stage 2: Shadow-Recovering Tone Preparation (`prepare_engraving_tones`)
Raw photographs often have high-contrast shadows (e.g., dark navy clothing or a shaded cheek) that crush to solid black under simple thresholding. The script compresses dynamic range while preserving local detail:
1. **Noise suppression:** `cv2.bilateralFilter(d=7, sigmaColor=22, sigmaSpace=22)` smooths skin grain without blurring facial features.
2. **Retinex-style shadow recovery:** A broad illumination estimate `illum = GaussianBlur(smooth, sigma=95.0)` normalizes local brightness via `retinex = (smooth + 0.08) / (illum + 0.42)`, percentile-stretched (1st–99th) and blended with `smooth ** 0.78` using `shadow_lift` (default `0.45`).
3. **Micro-contrast & crease extraction:** An unsharp mask (`sigma=3.0`, gain `0.45`) crisps hair and collar seams. Darkness is computed as `darkness = (1.0 - balanced) * 0.90` so deep shadows keep slight line separation. Separately, a Difference-of-Gaussians (`sigma=1.0` vs. `3.2`, gain `3.0`) extracts fine dark facial creases (`dark_creases`).

#### Stage 3: Continuous 3D Relief Warp Field
To bend lines organically across cheekbones, forehead, nose, and fabric without breaking them, the script constructs a continuous displacement field:
- **Heightmap proxy:** `relief = 0.65 * GaussianBlur(luma, 48.0) + 0.35 * GaussianBlur(luma, 15.0)`. Brighter facial planes act as elevated relief, displacing lines smoothly.
- **Geometric arch:** A gentle horizontal parabola `arch = 0.14 * xn^2 * h * 0.11` gives the lines a subtle convex wrap across the head and torso.
- **Burin imperfection:** A low-frequency cubic-interpolated noise grid (`h // 32`, amplitude `1.2` px) introduces subtle hand-cut irregularity so the plate does not look laser-etched.

#### Stage 4: Multi-Layer Threshold Screens & Compositing (`engrave_portrait`)
Three continuous triangle-wave screens `wave = |((u / period) % 1.0) * 2.0 - 1.0|` are evaluated and thresholded with an anti-aliasing ramp (`aa = 0.14`):

| Layer | Angle | Period Multiplier | Activation Threshold | Max Width Ratio | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Primary** | `-7°` | `1.00×` | `darkness > 0.05` | `0.72` | Full tonal modeling across face, hair, and clothing |
| **Secondary** | `+54°` | `1.08×` | `crosshatch_threshold` (`0.56`) | `0.56` | Classic diamond cross-hatching in mid-dark shadows |
| **Tertiary** | `-62°` | `1.15×` | `deep_shadow_threshold` (`0.76`) | `0.48` | Deepest crevices (neck shadow, dark folds, eye sockets) |
| **Background** | `bg_angle` (`-34°`) | `1.45×` | Constant | `0.18` | Crisp, unwarped diagonal banknote ruling |

Foreground layers combine via `np.minimum(ink1, ink2, ink3)`, dark creases are multiplied in (`0.30 + 0.70 * crease_mask`), foreground and background composite via `fg` and `bg`, and an anti-aliased ellipse (`0.44w × 0.47h`) clips the result to a white oval vignette.

---

## 3. Pipeline B: White-Line Woodcut / Scratchboard — WARD (`woodcut_scratchboard.py`)

**Repository:** [github.com/hamorjoshua/WARD](https://github.com/hamorjoshua/WARD)

### Visual Model

Scratchboard and white-line woodcut invert the tonal logic of copperplate. The plate starts as **solid black ink**; white lines are carved *out* of the black surface to reveal light. Because 60–70% of the frame sits in pure black or pure white, hatching is concentrated exclusively in the midtone transition zones, while dark hair and clothing receive crisp carved white rim highlights.

### Stage-by-Stage Breakdown

#### Stage 1: Chiaroscuro Tone Shaping (`render_woodcut_scratchboard`)
- After GrabCut subject isolation (`fg_bin = fg > 0.45`) and bilateral smoothing (`d=9, 28, 28`), a broad local-illumination lift (`sigma=110.0`, blended at `0.42`) keeps the shaded eye and cheekbone readable while preserving strong dark massing.
- A high-contrast clip `[black_clip, white_clip]` (defaults `0.14` to `0.78`) followed by `contrast_gamma` (`1.15`) pushes lit skin planes to pure `1.0` (paper white) and deep shadows to `0.0` (solid black).

#### Stage 2: Relief-Warped White Gouge Hatching
- Uses a bolder default spacing (`line_period = 11.0` px) and stronger relief warp (`warp_strength = 26.0` px) with slightly higher organic wobble (`2.4` px) to mimic hand-pushed woodcut gouges.
- **Inverted thresholding:** Instead of dark lines widening with darkness, white gouge cuts widen with brightness: `primary_cut = clip((tone - wave1) / 0.10 + 0.5)`.
- **Shadow-band cross-gouging:** A secondary screen at `+48°` (`1.10×` period) is gated by `shadow_band` so it only cuts into lower-midtones (`tone` between `0.12` and `0.48`), preserving clean white highlights and pure black shadow masses.

#### Stage 3: White-Line Ridge & Texture Extraction (Hair & Clothing)
A pure tonal threshold turns dark hair and black sweaters into flat ink silhouettes. To recreate the carved white hair strands and knit texture of real scratchboard:
- **Bright ridge detector:** A positive Difference-of-Gaussians (`GaussianBlur(1.4) - GaussianBlur(5.0)`, gain `7.5`) isolates thin specular highlights along hair locks, collar edges, earrings, and buttons.
- **Dashed gouge texture:** A steep directional wave (`+68°`, `0.85×` period) is broken into short strokes using a medium-scale noise threshold (`dash > 0.46`) and subtly applied to mid-dark foreground regions (`luma < 0.38`) to suggest fabric weave and hair flow.

#### Stage 4: Dark-Valley Anchoring, Ink Snap & Relief Frame (`add_print_border_and_speckles`)
- **Facial feature anchoring:** Negative DoG valleys (`g_med - g_small`, gain `5.2`) lock in pupils, upper eyelids, brows, nostrils, and mouth lines as crisp black ink, while a highlight rescue (`gray > 0.82`) protects specular eye catchlights.
- **High-contrast print snap:** After compositing onto the solid black block (`woodcut * fg_bin`), a tight linear ramp `(canvas - 0.38) / 0.24` converts soft mid-grays into crisp binary-like relief ink edges.
- **Printmaking materiality:** Sparse Gaussian-softened white pinholes (`speckle_density = 0.0022`) simulate paper tooth showing through heavy block ink, and a wobbled white border (`border_frac = 0.032`) frames the block.

---

## 4. Parameter Tuning Reference

| Parameter | Script(s) | Effect of Increasing | Effect of Decreasing |
| :--- | :--- | :--- | :--- |
| `--work-dim` | Both | Finer detail and smoother curves; slightly slower | Faster, chunkier print look |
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

### 5. Real-Time Browser / WebGL Shader Port
**Current limitation:** Tweaking `--line-period`, `--warp-strength`, and tonal clips via CLI requires re-running Python each time.
**How to improve:**
- Because Stages 2–4 in both pipelines are pure per-pixel math over Gaussian blurs, the entire rendering loop translates directly into a **WebGL2 / GLSL fragment shader** (using separable Gaussian blur passes in framebuffers).
- Users can drag sliders for spacing, warp amplitude, chiaroscuro clipping, cross-hatch thresholds, and border grain at 60 FPS in a browser, then export full-resolution PNGs.

### 6. Optimizing Source Portraits (Including AI-Staged Reference Shots)
When pairing these non-AI engraving engines with studio photography or AI-staged three-quarter portraits, source preparation dramatically improves output quality:
- **Plain, contrasting backdrop:** A solid mid-gray or dark neutral background makes GrabCut silhouette extraction nearly flawless.
- **Sculptural side-key lighting + rim light:** Rembrandt or 45° side lighting creates clean tonal planes for the 3D relief warp, while a subtle backlight/rim light along the hair and shoulders gives the woodcut white-ridge detector crisp edges to carve.
- **Clothing contrast:** Dark textured fabrics (wool, denim, knit turtlenecks) work especially well in woodcut mode because the ridge extractor picks up natural folds without overwhelming the face.
