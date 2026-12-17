# Historical print comparisons

Run these commands from WARD. The first downloads nine CC0 print scans
from the [Cleveland Museum of Art](https://www.clevelandart.org/open-access)
into `.cache/prints` (about 46 MB). Every scan is checked against the
digest in [references.json](references.json). The app never requests them.

```sh
python benchmarks/measure.py --fetch examples/obama_woodcut.png
python benchmarks/measure.py examples/obama_woodcut.png ../MELLAN/examples/obama_copperplate.png
python benchmarks/measure.py --proof-only --crop 0.21 0.19 0.79 0.69 examples/obama_woodcut.png
```

The last command works with any grayscale or colour PNG. The four
coordinates give the left, top, right and bottom fractions. The default
crop covers the reference face. The museum crops select comparable
details, including the sitter’s face where possible. The reference set
covers wood engraving, expressionist woodcut, and copperplate. It includes
two works by Claude Mellan. The woodcuts are examples of the medium
by other artists. There is no Lynd Ward original in this set.

The script resizes each crop to an 800 px long edge and uses Otsu’s
threshold to compensate for different paper and exposure. The measurements
help locate differences to inspect by eye.

- **Ink** is the fraction of the crop classified as ink.
- **Black** and **White** measure the share of pixel centres surrounded by
  an uninterrupted 11 × 11 patch of ink or paper, respectively.
- **Order** measures the concentration of edge orientations, weighted by
  squared gradient strength. Parallel edges approach 1. Opposing directions
  count as the same orientation.
- **Long** is the fraction of total boundary length in contours longer
  than 120 pixels. A crossing can join separate strokes into one contour.
- **R10** and **R90** are percentiles of the distance from ink ridges to
  paper in pixels. Broad solid areas also contribute to these radii.

## Results on the bundled photograph

| Technique | Ink | Black | White | Order | Long |
| --- | ---: | ---: | ---: | ---: | ---: |
| WARD Classic | .599 | .049 | .005 | .706 | .658 |
| WARD Carved | .605 | .226 | .059 | .596 | .615 |
| MELLAN Classic | .450 | .000 | .003 | .887 | .776 |
| MELLAN Mellan | .428 | .002 | .009 | .785 | .833 |

The woodcut preserves similar total ink coverage while leaving larger
areas of black and white untouched. The copperplate has more long
boundaries. Both outputs retain a stronger dominant direction than many
of the historical crops. These values describe one subject. Composition,
scan resolution, exposure and choice of crop affect all the measures.
They cannot establish stylistic authenticity.

## Visual checks

Review an entire proof at reading size, then compare a 1:1 eye and cheek
crop with the source. Check the direction over the nose, the break at
the lips, catchlights and broad shadow masses. Compare with guidance off
and inspect the silhouette with the background retained. Useful additional
cases include the Grace Hopper portrait from Matplotlib’s sample data,
Dorothea Lange’s [Migrant Mother](https://www.loc.gov/pictures/resource/fsa.8b29516/)
and [this bearded sitter](https://www.loc.gov/pictures/resource/ppmsca.56167/).
The benchmark never uploads photographs.
