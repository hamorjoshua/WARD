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

A 1600 px render takes about 2 seconds on a laptop CPU.

## Options

| Flag | Default | What it does |
| :--- | :--- | :--- |
| `--work-dim` | `1600` | Longest edge of the working canvas (and output) in px |
| `--line-period` | `11.0` | Gouge spacing in px. Higher means bolder, lower means finer |
| `--warp-strength` | `26.0` | How strongly the gouges bend over the facial relief (px) |
| `--wobble` | `2.4` | Hand-pushed gouge irregularity (px) |
| `--black-clip` | `0.14` | Tone that becomes solid black |
| `--white-clip` | `0.78` | Tone that becomes paper white. Narrow the gap for starker chiaroscuro |
| `--contrast-gamma` | `1.15` | Gamma applied after clipping |
| `--primary-angle` | `-10` | Angle of the main gouge screen (degrees) |
| `--speckle-density` | `0.0022` | Paper-tooth pinholes through the black ink |
| `--border-frac` | `0.032` | White frame width as a fraction of the short edge |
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

## How it works

1. **Chiaroscuro tone:** GrabCut isolates the subject. Bilateral smoothing
   and a broad illumination lift follow, then a hard `[black_clip, white_clip]`
   clip and a gamma push most of the frame to pure black or pure white.
2. **White gouge hatching:** a relief-warped triangle-wave screen is cut
   *white* where `tone > wave`. A +48° cross-gouge screen is gated to the
   lower midtones only.
3. **Ridges and texture:** a positive DoG carves white highlights along hair
   locks, collars and buttons. A dashed +68° gouge suggests weave and hair
   flow in mid-dark regions.
4. **Anchoring and print snap:** negative DoG valleys lock pupils, brows,
   nostrils and the mouth in black, while catchlights are rescued. The
   figure is composited onto a solid black block and snapped to crisp ink
   edges. Last come pinhole speckle and a wobbled white frame
   (`add_print_border_and_speckles`).

For the full write-up, see
[`docs/ENGRAVING_ALGORITHMS.md`](docs/ENGRAVING_ALGORITHMS.md).

### Implementation notes (where the code refines the design doc)

- **GrabCut seeding:** the box is the documented `(0.05w, 0.03h, 0.90w, 0.96h)`,
  but it is passed as a mask. The top strip and the side strips beside the
  head (top 55 %) are hard background, so the backdrop colour model only
  learns the backdrop. Below shoulder height, an edge pixel is seeded as
  probable background only if its Lab colour is close to that backdrop;
  everything else starts as probable foreground. A dark suit cropped by the
  frame (as in the Obama reference) therefore stays in the figure, while a
  backdrop that brightens toward the bottom is
  still masked out. Interior holes are filled, and specks smaller than 2 %
  of the frame are dropped. If GrabCut fails, a centred ellipse is used.
- **Determinism:** OpenCV's global RNG, which GrabCut's k-means uses, is
  seeded before every call. Repeated renders in one process are therefore
  byte-identical.
- **Silhouette:** `fg_bin = fg > 0.45` is feathered by 1 px before the print
  snap, so the figure's outline stays anti-aliased.
- **Speckle:** most pinhole seeds stay sub-pixel paper tooth, and roughly
  15 % open into visible pinholes. This keeps the documented 0.0022 density
  from reading as noise.

## Web app (installable PWA)

`web/` holds an installable, offline-capable web app for WARD. It runs **this
repository's own `woodcut_scratchboard.py`** in the browser via
[Pyodide](https://pyodide.org) (CPython, NumPy and OpenCV compiled to
WebAssembly), inside a Web Worker. The web and CLI renders are the same
algorithm on the same decoder: on the reference portrait they differ by at
most one grey level.

- Add a photo by choosing, taking, dropping or pasting it, or share it from
  the OS share sheet once installed. Live sliders re-render in about 3 s at
  1600 px, and settings persist between visits.
- Use Hold to compare, a 100 % zoom, and PNG download or share.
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
| `web/config.js` | App name, Python entry points and slider ranges (the only WARD-specific file besides `index.html`/manifest/icons) |
| `web/app.js` | UI: input, controls, preview, export, install and update prompts |
| `web/worker.js` | Loads Pyodide and bridges to the Python pipeline |
| `web/sw.js` | Service worker: offline caches, update hand-off, share target |
| `web/build.py` | Assembles `_site/` and bundles Pyodide (wheels verified against its lock file) |
| `web/make_icons.py` | Regenerates the icons by running the pipeline on a lit sphere |

`app.js`, `worker.js`, `sw.js`, `build.py`, `make_icons.py` and `styles.css`
are identical in MELLAN and WARD; keep them in sync.

## Tests

```bash
python -m unittest discover -s tests
```

## Getting the best results

Use a plain, contrasting backdrop, side-key lighting and a subtle rim light
on the hair and shoulders. The rim light gives the white-ridge detector
crisp edges to carve. Dark textured fabrics such as wool, knit and denim
also carve well. See §6 of the design doc for details.
