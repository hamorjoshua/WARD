# Portrait engraving algorithms

- **`copperplate_engraving.py` ([MELLAN](https://github.com/hamorjoshua/MELLAN))** — Continuous relief-warped intaglio / banknote engraving (black ink lines on white paper, oval vignette, diagonal background ruling), named after 17th-century master engraver Claude Mellan.
- **`woodcut_scratchboard.py` ([WARD](https://github.com/hamorjoshua/WARD))** — High-contrast white-line woodcut / scratchboard relief print (white gouge marks carved into solid black ink, speckled block background, hand-cut rectangular frame), named after American wood engraver Lynd Ward.

Geometry and texture are procedural and seeded. The optional YuNet landmark
detector runs locally through OpenCV DNN. OpenCV versions can vary slightly
in segmentation, landmark positions and numerical rounding.

---

## 1. Preparing a photograph

Both repositories ship the same `engraving_core.py`. The web worker caches
one prepared photo, discarding it when the source, working size, isolation,
exposure, noise reduction or face guidance setting changes. The renderer never modifies the cached arrays.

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
- Soft matte pixels of an opaque photo mix figure and wall. Within 4 px
  blurs, the wall's share of each such pixel is replaced by the nearby
  figure tone, as premultiplication does for a cutout. Otherwise the
  wall's tone would trace the silhouette with a light or dark line.
  Pixels away from the figure keep their tones for the face detector.
- *Reduce photo noise* estimates grain from the median absolute response
  to a second difference in both axes inside the subject. Its sampling
  interval approximates the original pixel pitch on enlarged photographs.
  A bilateral pass fades in between estimated noise levels of 2 and 6
  on the 8-bit scale. Clean inputs skip this pass. Fine repetitive textures
  may resemble noise, so the user can disable it.
- A bounded exposure correction uses the first and 99th percentiles inside
  the mask. Correction fades out for both flat and already broad ranges.
  When the gain limit applies, both endpoints move toward the centre
  of the target range. On grainy photos, contrast between local averages
  limits the stretch to avoid amplifying noise on flat surfaces.
  The *Auto exposure* switch controls this step. Bilateral filtering
  smooths grain. Normalized Gaussian convolution
  `blur(luma × mask) / max(blur(mask), 0.03)` prevents the backdrop from
  dominating the illumination and relief maps. Broad blurs use a reduced
  grid to save work in WebAssembly.
- Local tone recovery blends the photograph with a percentile-scaled
  reflectance ratio. *Midtones* adjusts this base `b` by adding
  `0.8 × midtones × b × (1 − b)`. The curve preserves black and white
  and stays increasing for all settings from −1 to 1.
  *Feature detail* adjusts local contrast and the
  light and dark accents from two scales of fine detail.

### Form, light and material

`engraving_form.py` analyzes a proxy up to 384 pixels across. By default
the bundled [YuNet weights](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
supply two eye positions, the nose and both mouth corners for the largest
confident face. The network uses a letterboxed grayscale input, 320 px
square. It estimates positions only. The result stays in memory until
the source changes. The detector can also reseed GrabCut for a missing
crown or an attached piece of a busy background. A supplied alpha cutout
always takes precedence. Use `--no-guidance` to bypass both detector calls.

Eye spacing defines the scale and tilt of the coordinate system. A smooth
surface approximates the brow, sockets, cheeks, bridge, lips and chin.
Soft weights distinguish eyes, high-detail features, probable hair and
fabric. These are geometric estimates. Unusual poses, hats, long hair
and side profiles can confuse them. Iris accents require a dark core in
the photograph. Bright reflections are protected. Without confident
landmarks, the shape prior and eye accents are zero.

A local structure tensor measures directional detail independently of
the illumination field. Project its direction onto the screen tangent
and solve for a smooth change in phase. A discrete cosine transform
solves the regularized least-squares gradient problem on the proxy.
The phase gradient's magnitude is the inverse of the local line pitch.
Where the curvature would bunch the lines below 0.75 or spread them
beyond 1.3 times the nominal spacing, a few further least-squares
passes clamp that magnitude while keeping the line direction. Without
the bound, the nose and lips turn the lines into fingerprint-like whorls.
A bounded cache keeps four angular solutions for slider edits. Both
engines combine these fields with their own facial curvature and a
reduced luminance warp. The depth is an approximation, so a cast
shadow can still affect the line geometry.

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

Classic uses −7° primary lines. A +54° screen
appears above darkness 0.56 and a −62° screen above 0.76. For target
ink fraction `D` and secondary and tertiary widths `b` and `c`, the
primary width is `1 - (1 - D) / ((1 - b) × (1 - c))`, limited to 0–0.76.
The product of the three open-paper fractions estimates how much light
remains after crossing. This avoids a step in darkness at either threshold.

Mellan carries most of the ink in a swelling primary line. A short
average along its tangent damps camera noise while protecting strong
edges. Oscillations indexed by line and travel distance vary the pressure.
Recompute the primary width after reserving ink for secondary cuts,
allowing up to 95% coverage. Stagger secondary endpoints in light
shadows. Stronger crossings over probable hair and clothing distinguish
the materials. Banknote intersects two half-period-shifted rulings to
place lozenges in the open cells. Etching reduces the third screen.

Spiral samples the tone along a single Archimedean curve. Radius grows
by one pitch per revolution. The two edges are offset by at most 46.5%
of a pitch, preserving a white gap between turns. An affine stretch fits
the oval. The SVG joins the two edges into one closed outline. The PNG
evaluates the same table of widths by angle and turn and integrates
coverage across the local edge. Mask rotations would break continuity
and are unavailable for this technique.

Dark creases and point highlights accent facial features. No contour is
drawn at the silhouette. The figure's tones and the change of direction
against the −34° background ruling carry the edge. The ruling's
default coverage is 0.13. Set it to zero for white paper. The oval uses
radii 0.44 times the width and 0.47 times the height. Its horizontal
centre follows the foreground matte's centre of mass, constrained to
45–55% of the width. This leaves at least 1% of paper on both sides.
An empty or full matte keeps the oval centred.

### WARD

After a soft highlight transition, black and white points and gamma shape
the light to be cut from the block. In Classic, the +48° cross-gouge takes a fraction
`b` of the lower midtones. The −10° primary cut has width
`(tone - b) / (1 - b)`, compensating for overlap. Short tapered +68° cuts
depend on light in hair and clothing, local edge strength and a seeded
noise field. The darkest pixels stay inked. Bright ridges, dark valleys
and rescued glints keep the face clear. No bevel is carved at the
silhouette. A dark figure can merge into the block where the photo
has no contrast.
The optional pinholes and hand-cut frame use the same design coordinates
at both output sizes. Multiplying paper tooth by
`1 - foreground × valley` protects dark lashes, pupils and creases while
leaving the background grain intact.

In Carved mode, an edge-aware average groups flat tones before a
smooth contrast curve reserves areas of solid ink and paper. The main
22° strokes turn into a second family in darker planes. The switch
follows the tone averaged over about half a line period, so each plane
takes one direction instead of a mesh of both. Cross cuts thinner than
about 3% of their period are left uncut, keeping deep shadow solid
instead of scratched. Each lane has
its own travel distance, entry, pressure and release. Taper the remaining
slivers of ink too as the highlights widen. Hair and cloth use a greater
share of short strokes. Their density follows the broad light on
those planes rather than random noise, so shaded folds stay solid. The frame, grain and pressure vary in design space.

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

### Laser printers

A laser driver halftones every grey pixel and resamples the image to the
page. Antialiased edges then turn ragged, hairlines break up and narrow
white gaps fill with toner. A laser print instead evaluates the screens
directly at the printer's resolution: the long edge in inches times its
dpi, 600 by default. The scale need not be a whole number. Each screen's
stroke widths pass through printable limits before coverage:

- A darkness setting adjusts for toner that prints light or heavy.
  Normal keeps the widths of the screen proof. Darker adds 0.021 mm of
  ink along every edge and Lighter removes it. MELLAN's ink strokes widen
  or narrow, and WARD's white cuts do the opposite. The paper limit
  below still holds, so Darker never fills in the narrowest gaps.
- Ink narrower than 0.085 mm (2 px at 600 dpi) and paper narrower than
  0.127 mm (3 px) cannot print reliably. A stroke or gap below its limit
  widens to it if it is at least half as wide, and vanishes otherwise.
  Lines end bluntly instead of breaking into dots.
- If a period is too small for both limits, each plane prints solid or
  open.

MELLAN's strokes are ink and WARD's are cut paper. The result is
thresholded at half coverage. Ink specks smaller than the ink limit
squared are removed and paper holes smaller than the paper limit
squared are filled. The 1-bit PNG declares its resolution in a `pHYs`
chunk, so viewers that honour it print at the chosen size. Printing at
100% (actual size) keeps one image pixel per printer dot.

---

The optional raster paper proof tints the ink and sheet, then adds
correlated fibres and broad variations in transfer. WARD spreads the
ink slightly at the edges. MELLAN adds a plate tint and impression.
The effect runs in strips and leaves the SVG master untouched.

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

Except in Spiral mode, the SVG exporter reconstructs both edges of each varying-width stripe
from the signed offset `(width - triangle_wave) × period / 2`. It combines
the layers in floating point, including the frame and carved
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
