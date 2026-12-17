"""Subpixel marching squares over the composed analytical engraving fields.

Trace both sides of a variable-width stroke *before* raster quantization.
Sharing edge IDs across strips gives one closed outline per connected boundary,
including cutouts and islands. Only the final polygons are simplified.
"""
from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np

# Clockwise corners have bits 1,2,4,8. Each pair directs a segment between
# top, right, bottom and left (0..3). Entries 16 and 17 join diagonal ink.
_CASES = np.array([
    [-1, -1, -1, -1], [0, 3, -1, -1], [1, 0, -1, -1], [1, 3, -1, -1],
    [2, 1, -1, -1],   [0, 3, 2, 1],   [2, 0, -1, -1], [2, 3, -1, -1],
    [3, 2, -1, -1],   [0, 2, -1, -1], [1, 0, 3, 2],   [1, 2, -1, -1],
    [3, 1, -1, -1],   [0, 1, -1, -1], [3, 0, -1, -1], [-1, -1, -1, -1],
    [0, 1, 2, 3],     [1, 2, 3, 0],
], dtype=np.int8)


def _trace(shape, paint, scale):
    h, w = shape
    rows, cols = h * scale, w * scale
    previous = np.ones((1, cols + 2), np.float32)
    top = np.full(cols + 1, -1, np.int32)
    points, links = [], []
    count = 0

    for start in range(0, rows, 128):
        stop = min(start + 128, rows)
        value = np.ones((stop - start + 1 + int(stop == rows), cols + 2), np.float32)
        value[0] = previous[0]
        value[1:stop - start + 1, 1:-1] = paint(start, stop, scale)
        previous = value[-1:].copy()
        ink = (value < 0.5).astype(np.uint8)
        kind = ink[:-1, :-1] | ink[:-1, 1:] << 1 | ink[1:, 1:] << 2 | ink[1:, :-1] << 3
        # Resolve saddles from the sign of the bilinear interpolant.
        sy, sx = np.nonzero((kind == 5) | (kind == 10))
        a = (value[sy, sx] - 0.5) * (value[sy+1, sx+1] - 0.5)
        b = (value[sy, sx+1] - 0.5) * (value[sy+1, sx] - 0.5)
        kind[sy, sx] = np.where(kind[sy, sx] == 5, np.where(a > b, 16, 5),
                                np.where(b > a, 17, 10))

        def crossings(dy, dx):
            nonlocal count
            changed = ink[1:, :-1] != ink[1:, 1:] if dx else ink[:-1] != ink[1:]
            y, x = np.nonzero(changed)
            indices = np.full(changed.shape, -1, np.int32)
            indices[y, x] = np.arange(count, count + len(y), dtype=np.int32)
            count += len(y)
            y += dx  # Horizontal crossings on row zero came from the last strip.
            v0 = value[y, x]
            t = (0.5 - v0) / (value[y+dy, x+dx] - v0)
            # The extra row and column of paper close strokes at the page edge.
            border = ((x == 0) | (x == cols)) if dx else ((y+start == 0) | (y+start == rows))
            t[border] = 0.5
            xy = np.empty((len(y), 2), np.float32)
            xy[:, 0] = (x - 0.5 + dx * t) / scale
            xy[:, 1] = (y + start - 0.5 + dy * t) / scale
            points.append(xy)
            return indices

        horizontal = np.vstack((top, crossings(0, 1)))
        vertical = crossings(1, 0)
        top = horizontal[-1].copy()
        y, x = np.nonzero((kind != 0) & (kind != 15))
        edges = np.column_stack((horizontal[y, x], vertical[y, x+1],
                                 horizontal[y+1, x], vertical[y, x]))
        segments = np.take_along_axis(edges, _CASES[kind[y, x]], axis=1)
        links.append(segments[:, :2].copy())
        links.append(segments[_CASES[kind[y, x], 2] >= 0, 2:])

    successor = np.full(count, -1, np.int32)
    for link in links:
        successor[link[:, 0]] = link[:, 1]
    if np.any(successor < 0):
        raise ValueError("Incomplete SVG boundary")
    return np.concatenate(points), successor


def _outlines(points, successor):
    # A compact array of successors avoids a Python object per contour edge.
    links = memoryview(successor)
    for first in range(len(links)):
        if links[first] < 0:
            continue
        chain = []
        i = first
        while links[i] >= 0:
            chain.append(i)
            links[i], i = -1, links[i]
        if i != first:
            raise ValueError("Open SVG boundary")
        polygon = cv2.approxPolyDP(points[chain], 0.10, True).reshape(-1, 2)
        if len(polygon) >= 3:
            yield np.rint(polygon * 20).astype(np.int32)


def export_svg(shape, paint):
    """Return self-contained SVG bytes. PNG print scaling never changes the artwork."""
    points, links = _trace(shape, paint, scale=2)
    return svg_polygons(shape, _outlines(points, links))


def svg_polygons(shape, polygons):
    """Serialize a set of closed outlines in twentieths of a design pixel."""
    h, w = shape
    stream = BytesIO()
    stream.write((f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
                  f'width="{w}" height="{h}">\n<rect width="100%" height="100%" fill="white"/>\n'
                  '<path fill="black" fill-rule="evenodd" transform="scale(0.05)" d="').encode())
    for polygon in polygons:
        stream.write(b'M' + b' '.join(b'%d %d' % (x, y) for x, y in polygon.tolist()) + b'Z\n')
    stream.write(b'"/>\n</svg>\n')
    return stream.getvalue()
