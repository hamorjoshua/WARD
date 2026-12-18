# WARD
Scratchboard/White-Line Wood Engraving

`woodcut_scratchboard.py` turns a portrait photograph into a high-contrast
white-line woodcut / scratchboard relief print. White gouge marks are carved
out of solid black ink. Behind the figure sits a speckled black block inside a hand-cut
white frame. It is named after the American wood engraver Lynd Ward.

The strokes are generated procedurally. By default, a bundled 233 kB
[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
neural network locates five facial landmarks on the device. Turn off
**Follow face contours** under Advanced or pass `--no-guidance` to skip
the detector. The app uses the photograph for all tones and facial
detail. It never uploads a photo or stores landmarks.

[Compare the new and Classic prints](docs/PROOFS.md).

The sister project
[MELLAN](https://github.com/hamorjoshua/MELLAN) renders the inverse style: a
black-line copperplate / banknote engraving.

## Quick start

[Open the WARD studio](https://hamorjoshua.github.io/WARD/) to engrave a photo in your browser. To run the renderer locally:

```bash
pip install -r requirements.txt
python woodcut_scratchboard.py portrait.jpg woodcut.png
```

For a sharper print with the same line pattern, keep the working size fixed
and choose **2× Print** in the app, or use

```bash
python woodcut_scratchboard.py portrait.jpg print.png --print-scale 2
```

For a scalable print, choose **Download SVG** or give the CLI an
`.svg` output path. The file contains black ink outlines and a white
page. It preserves cutouts and variable widths. Pen plotters will
follow both edges of a stroke. The PNG scale setting has no effect on SVG.

```bash
python woodcut_scratchboard.py portrait.jpg print.svg
```

Keep `engraving_core.py`, `engraving_form.py`, `engraving_svg.py` and
the `models/` folder alongside the renderer. The Python packages are
NumPy and OpenCV. Without usable landmarks, local direction follows
the photograph’s edges and broad lighting.

For a laser printer, choose **Printer → Laser** and a print size in the
app, or pass `--laser` with the long edge in inches. The PNG is pure
black and white at the printer's 600 dpi. Lines and gaps too fine for
toner widen to a printable width or drop out. Print it at 100% (actual
size), not fit to page. If your printer prints light, choose **Darker**
(`--laser-tone darker`). Choose **Lighter** if dark areas fill in.

```bash
python woodcut_scratchboard.py portrait.jpg laser.png --laser 6
```

Choose **Ink and paper** or use `--paper` for a textured colour PNG.
The default raster stays 8-bit grayscale. The Python renderer returns
a BGR array when paper is enabled. SVG always preserves the clean ink
geometry, so a single set of controls can produce both masters.

## Adjusting a portrait

Use **Split** to compare the original on the left with the print on the
right. Drag the divider or use the arrow keys. Shift moves it in larger
steps. At **100%**, drag the print to check the eyes and hair.

- If cheeks or clothing lose detail in solid ink, raise **Midtones**.
  Lower it if the face looks washed out. Start with ±0.2. This setting
  carries across styles and affects both PNG and SVG.
- **Advanced → Reduce photo noise** checks for grain before enhancing
  detail. Turn it off for deliberately grainy scans or fine textures
  the filter smooths too much.
- Use **Undo** and **Redo** for settings, style changes, masks and resets.
  Ctrl/⌘ Z undoes the last edit. Add Shift to redo. Up to 30 edits and
  six distinct masks stay in memory for the current photo.

## Local line direction and spacing

Open **Region masks** after choosing a photo. Load grayscale masks
that match the crop and orientation of the portrait. White selects
a region, black leaves the lines alone and gray blends. Use a narrow
feather along edges. **Reset all** clears masks. Undo can recover them
until the edit leaves history, you open a new photo or you reload the app.

```bash
python woodcut_scratchboard.py portrait.jpg print.svg \
  --mask-hair hair.png --hair-angle -55 --hair-spacing 0.75 \
  --mask-clothing coat.png --clothing-angle 30 --clothing-spacing 1.3
```

Rotation is relative to the global line angle. Spacing accepts 0.5–2
times the global period. Use `--mask-skin`, `--skin-angle` and
`--skin-spacing` for skin. The default skin settings protect the
original lines wherever masks overlap. Skin takes precedence over hair,
then clothing. All three masks are optional and independent of the
silhouette supplied by a transparent photo.

## Options

| Flag | Default | What it does |
| :--- | :--- | :--- |
| `--no-guidance` | off | Skip the local face detector |
| `--paper` | off | Render a colour ink and paper proof for raster output |
| `--classic` | off | Use the earlier continuous woodcut screen |
| `--work-dim` | `1600` | Longest edge before print scaling, in px |
| `--line-period` | `11.0` | Gouge spacing in px. Higher means bolder, lower means finer |
| `--warp-strength` | `26.0` | How strongly the gouges bend over the facial relief (px) |
| `--wobble` | `2.4` | Hand-pushed gouge irregularity (px) |
| `--black-clip` | `0.14` | Tone that becomes solid black |
| `--white-clip` | `0.78` | White point with a soft transition to preserve light fabric |
| `--contrast-gamma` | `1.15` | Gamma applied after clipping |
| `--primary-angle` | `22` | Angle of the main gouge screen (degrees) |
| `--speckle-density` | `0.0022` | Paper-tooth pinholes through the black ink |
| `--border-frac` | `0.032` | White frame width as a fraction of the short edge |
| `--texture` | `1.0` | Strength of short tapered cuts in dark fabric and hair (0–2) |
| `--detail` | `1.0` | Contrast of fine features, glints and creases (0–2) |
| `--midtones` | `0` | Darken (−1) or lighten (+1) intermediate tones |
| `--no-denoise` | off | Skip adaptive grain reduction |
| `--no-auto-exposure` | off | Leave the input exposure alone before local tone mapping |
| `--full-image` | off | Process the whole photo without masking the backdrop |
| `--print-scale` | `1` | Render lines at 1× or 2× the working dimensions |
| `--laser` | off | Black-and-white PNG for a laser printer, this many inches on the long edge |
| `--laser-dpi` | `600` | Printer resolution for `--laser` |
| `--laser-tone` | `normal` | `lighter` or `darker` lines for printers that print heavy or light |
| `--seed` | `11` | Seed for wobble, dashes, speckles and frame |
| `-q` | off | Quiet: no progress output |

You can also use it as a library:

```python
import cv2
from woodcut_scratchboard import WoodcutParams, render_woodcut_scratchboard, load_bgr

out = render_woodcut_scratchboard(load_bgr("portrait.jpg"), WoodcutParams(white_clip=0.72))
cv2.imwrite("woodcut.png", out)
```

## Reference test case

`examples/obama.jpg` is the reference portrait. It is the 2009 official
portrait of Barack Obama by Pete Souza, a White House photograph and a US
federal government work in the public domain. `examples/obama_woodcut.png` is its
render at default settings:

```bash
python woodcut_scratchboard.py examples/obama.jpg examples/obama_woodcut.png
```

<p align="center">
  <img src="examples/obama.jpg" width="32%" alt="Reference portrait">
  <img src="examples/obama_woodcut.png" width="32%" alt="Rendered output">
</p>

`tests/test_example.py` runs the pipeline on this photo. It checks that the
grey backdrop is masked out while the face, shirt and dark suit (which runs
off the frame edges) stay in the figure, and it checks the ink coverage of
the render.

## Choosing a print

**Carved** is the default. The light planes open into paper, with groups
of tapered white cuts against solid shadows. **Fine cut** uses a narrower
graver. **Bold cut** widens the marks and darkens the reserves. **Classic**
reproduces the earlier continuous screen with its −10° angle. Try it with
`--classic` to compare a portrait at the same working size.

**Isolate subject** uses GrabCut for opaque photographs. It can pick up
parts of a complex background. Turn it off to keep the scene or supply a
transparent PNG to use its alpha channel as an exact mask. In Python use
`load_photo` for cutouts. The older `load_bgr` helper flattens them on white.

**Working size** controls how many lines fit in the portrait. **2× Print**
keeps that composition, sampling the line geometry at twice the resolution
on both axes. The default 1600 px design produces a 3200 px print. The web
app supports up to 4800 px on the long edge. Large exports need more memory.
The extra pixels sharpen the strokes without inventing photographic detail.

## How it works

The shared engine estimates exposure and illumination from the selected
subject. It limits contrast recovery on nearly flat inputs. The relief,
curvature and seeded wobble shape the screens. Thin lines and gaps use
subpixel coverage at the final output resolution.

WARD splits the white cuts between the main and cross screens to keep
brightness even through the transition. Short marks taper away at the edges
of features. Paper grain fades over dark facial details. Light ridges
and dark valleys pick out hairs, pupils and creases. No outline is carved
around the figure: its edge shows only where the photo has contrast.

See [the algorithm guide](docs/ENGRAVING_ALGORITHMS.md) for the math and
background.

## Web app (installable PWA)

`web/` holds an installable, offline-capable web app for WARD. It runs **this
repository's own `woodcut_scratchboard.py`** in the browser via
[Pyodide](https://pyodide.org) (CPython, NumPy and OpenCV compiled to
WebAssembly), inside a Web Worker. The CLI and browser use the same
renderer. OpenCV versions can differ slightly in decoding and segmentation.

- Choose, take, drop, paste or share a photo. The worker reuses the prepared
  photo as you tune the print. Global settings persist between visits.
- Drag a slider for a half-size preview. Release it for the selected
  print size. Use **Hold original** for a quick look at the photo.
- Download a grayscale PNG or vector SVG. PNG compression runs only
  when you download or share a PNG.
- Photos never leave the device. After the first visit (a one-time download
  of about 28 MB), the app works fully offline.
- Slider defaults are read from the Python dataclass, so the web app and
  the CLI cannot drift apart.

Build and run it locally:

```bash
python web/build.py                 # assembles _site/ (downloads pinned Pyodide once into .cache/)
python -m http.server -d _site 8000 # open http://localhost:8000
```

Pull requests targeting `main` run the Python tests, build the web app and
exercise the studio in Chromium, including an offline reload and export.
Pushes to `main` also publish the build to GitHub Pages. Enable it once under
Settings → Pages → Source: **GitHub Actions**. The app is then served at
`https://hamorjoshua.github.io/WARD/`.

| File | Role |
| :--- | :--- |
| `web/config.js` | App name, Python entry points and slider ranges (includes preset values) |
| `web/app.js` | UI: input, controls, preview, export, install and update prompts |
| `web/preview.js` | Reduces interference patterns when fine lines approach the display resolution |
| `web/worker.js` and `web/engine.py` | Load Pyodide, cache prepared photos and handle export requests |
| `web/regions.js` | Reads local grayscale masks and builds their controls |
| `engraving_svg.py` | Traces ink boundaries into closed SVG paths |
| `web/sw.js` | Service worker: offline caches, update hand-off, share target |
| `web/build.py` | Assembles `_site/` and bundles Pyodide (wheels verified against its lock file) |
| `web/make_icons.py` | Regenerates the icons by running the pipeline on a lit sphere |

### Shared code

WARD is the source for the common engine, SVG exporter, algorithm guide,
web template, worker, controls and shared tests. The app-specific renderer,
configuration, manifest and artwork stay in each repository. MELLAN
includes a snapshot with a WARD commit and per-file SHA-256 hashes.
Its build and test suite check the snapshot without contacting GitHub.

Make common edits in WARD. From a MELLAN checkout, run
`python sync_shared.py --update` to pull the shared files from WARD main,
or `python sync_shared.py --from-repo ../WARD` to use a local commit.
Review the diff and run the tests before merging. A change in WARD
alone cannot silently change an existing MELLAN release.

The [historical print benchmark](benchmarks/README.md)
in WARD compares both engines with nine open-access Cleveland Museum of
Art scans. Its downloads are separate from the PWA.

## Tests

```bash
python -m unittest discover -s tests
```

After building, run the optional browser check with Python Playwright and
Chromium installed (`python tests/browser.py`). It checks SVG fidelity, region boundaries,
slider previews, both print scales, photo replacement, maximum size and
offline reload on a narrow viewport. It starts a temporary loopback server.

## Getting the best results

Use a plain, contrasting backdrop, side-key lighting and a subtle rim light
on the hair and shoulders. The rim light gives the white-ridge detector
crisp edges to carve. Dark textured fabrics such as wool, knit and denim
also carve well. See §6 of the design doc for details.
