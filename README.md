# WARD
Scratchboard/White-Line Wood Engraving

`woodcut_scratchboard.py` turns a portrait photograph into a high-contrast
white-line woodcut / scratchboard relief print. White gouge marks are carved
out of solid black ink, and dark hair and clothing get carved white rim
highlights. Behind the figure sits a speckled black block inside a hand-cut
white frame. It is named after the American wood engraver Lynd Ward.

It does not use AI or neural networks. Its output is fully deterministic,
and it depends only on `numpy` and `opencv-python`. The sister project
[MELLAN](https://github.com/hamorjoshua/MELLAN) renders the inverse style: a
black-line copperplate / banknote engraving.

## Quick start

```bash
pip install -r requirements.txt
python woodcut_scratchboard.py portrait.jpg woodcut.png
```

For a sharper print with the same line pattern, keep the working size fixed
and choose **2× Print** in the app, or use

```bash
python woodcut_scratchboard.py portrait.jpg print.png --print-scale 2
```

Keep `engraving_core.py` beside `woodcut_scratchboard.py`. Both files are bundled
into the offline app.

## Options

| Flag | Default | What it does |
| :--- | :--- | :--- |
| `--work-dim` | `1600` | Longest edge before print scaling, in px |
| `--line-period` | `11.0` | Gouge spacing in px. Higher means bolder, lower means finer |
| `--warp-strength` | `26.0` | How strongly the gouges bend over the facial relief (px) |
| `--wobble` | `2.4` | Hand-pushed gouge irregularity (px) |
| `--black-clip` | `0.14` | Tone that becomes solid black |
| `--white-clip` | `0.78` | White point with a soft transition to preserve light fabric |
| `--contrast-gamma` | `1.15` | Gamma applied after clipping |
| `--primary-angle` | `-10` | Angle of the main gouge screen (degrees) |
| `--speckle-density` | `0.0022` | Paper-tooth pinholes through the black ink |
| `--border-frac` | `0.032` | White frame width as a fraction of the short edge |
| `--texture` | `1.0` | Strength of short tapered cuts in dark fabric and hair (0–2) |
| `--detail` | `1.0` | Contrast of fine features, glints and creases (0–2) |
| `--no-auto-exposure` | off | Leave the input exposure alone before local tone mapping |
| `--full-image` | off | Process the whole photo without masking the backdrop |
| `--print-scale` | `1` | Render lines at 1× or 2× the working dimensions |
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

**Classic** keeps a broad black block. **Fine cut** opens the shadows and
spaces the lines more closely. **Bold cut** uses wider gouges and fewer
short strokes. Turn down *Short cuts* if dark fabric is too busy. Set both
*Frame width* and *Paper speckle* to zero for a clean, frameless print.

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
of features. Light ridges and dark valleys pick out hairs, pupils and
creases. A narrow light bevel separates dark shoulders from the block.

See [the algorithm guide](docs/ENGRAVING_ALGORITHMS.md) for the math and
background.

## Web app (installable PWA)

`web/` holds an installable, offline-capable web app for WARD. It runs **this
repository's own `woodcut_scratchboard.py`** in the browser via
[Pyodide](https://pyodide.org) (CPython, NumPy and OpenCV compiled to
WebAssembly), inside a Web Worker. The CLI and browser use the same
renderer. OpenCV versions can differ slightly in decoding and segmentation.

- Choose, take, drop, paste or share a photo. The worker reuses the prepared
  photo as you tune the print. Settings persist between visits.
- Hold to compare, inspect at 100%, then download or share the same lossless
  grayscale PNG used for the preview.
- Photos never leave the device. After the first visit (a one-time download
  of about 28 MB), the app works fully offline.
- Slider defaults are read from the Python dataclass, so the web app and
  the CLI cannot drift apart.

Build and run it locally:

```bash
python web/build.py                 # assembles _site/ (downloads pinned Pyodide once into .cache/)
python -m http.server -d _site 8000 # open http://localhost:8000
```

**Deploy:** `.github/workflows/pages.yml` runs the tests, builds `_site/` and
publishes it to GitHub Pages on every push to `main`. Enable it once under
Settings → Pages → Source: **GitHub Actions**. The app is then served at
`https://hamorjoshua.github.io/WARD/`.

| File | Role |
| :--- | :--- |
| `web/config.js` | App name, Python entry points and slider ranges (includes preset values) |
| `web/app.js` | UI: input, controls, preview, export, install and update prompts |
| `web/preview.js` | Reduces interference patterns when fine lines approach the display resolution |
| `web/worker.js` | Loads Pyodide and bridges to the Python pipeline |
| `web/sw.js` | Service worker: offline caches, update hand-off, share target |
| `web/build.py` | Assembles `_site/` and bundles Pyodide (wheels verified against its lock file) |
| `web/make_icons.py` | Regenerates the icons by running the pipeline on a lit sphere |

Keep `engraving_core.py`, `tests/browser.py` and the shared web files
(`app.js`, `preview.js`, `worker.js`, `sw.js`, `build.py`, `make_icons.py` and `styles.css`)
in sync between MELLAN and WARD.

## Tests

```bash
python -m unittest discover -s tests
```

After building, run the optional browser check with Python Playwright and
Chromium installed (`python tests/browser.py`). It checks both print scales,
switching photos mid-render, maximum size, and offline reload on a narrow
viewport. It starts a temporary loopback server.

## Getting the best results

Use a plain, contrasting backdrop, side-key lighting and a subtle rim light
on the hair and shoulders. The rim light gives the white-ridge detector
crisp edges to carve. Dark textured fabrics such as wool, knit and denim
also carve well. See §6 of the design doc for details.
