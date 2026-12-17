"""Compare print structure on normalized crops. No network unless --fetch is used."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
FACE = (0.21, 0.19, 0.79, 0.69)


def metrics(image, crop):
    h, w = image.shape
    x0, y0, x1, y1 = np.rint(np.array(crop) * (w, h, w, h)).astype(int)
    patch = image[y0:y1, x0:x1]
    size = 800 / max(patch.shape)
    gray = cv2.resize(patch, None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
    # Relative threshold to account for tinted paper and scan exposure.
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    black = cv2.erode(ink, np.ones((11, 11), np.uint8))
    white = cv2.erode(1-ink, np.ones((11, 11), np.uint8))
    distance = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    ridges = distance[(distance > 0) & (distance == cv2.dilate(distance, np.ones((3, 3), np.uint8)))]
    # Orientation order is 1 for parallel edges, near 0 for a balanced
    # distribution. Squaring doubles angles, so opposite normals agree.
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    strength = gx*gx + gy*gy
    orientation = np.hypot((gx*gx - gy*gy).sum(), (2*gx*gy).sum()) / max(1, strength.sum())
    boundaries = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    lengths = np.array([cv2.arcLength(b, True) for b in boundaries])
    long_edges = lengths[lengths > 120].sum() / max(1, lengths.sum())
    widths = np.percentile(ridges, [10, 90]) if ridges.size else [0, 0]
    return [ink.mean(), black.mean(), white.mean(), orientation, long_edges, *widths]


def reference(entry, cache, fetch):
    path = cache / (str(entry["museum_id"]) + ".jpg")
    if not path.exists() and fetch:
        cache.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(entry["url"], headers={"User-Agent": "PrintBenchmark/1.0"})
        with urllib.request.urlopen(req, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Unexpected scan for {path.name}")
        path.write_bytes(data)
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run with --fetch to cache the museum scans.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Changed scan for {path.name}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="cache CC0 scans from Cleveland")
    parser.add_argument("--cache", type=Path, default=HERE.parent / ".cache/prints")
    parser.add_argument("--proof-only", action="store_true")
    parser.add_argument("--crop", type=float, nargs=4, default=FACE, help="normalized left top right bottom")
    parser.add_argument("proof", type=Path, nargs="*")
    args = parser.parse_args()
    samples = []
    if not args.proof_only:
        for entry in json.loads((HERE / "references.json").read_text()):
            path = reference(entry, args.cache, args.fetch)
            samples.append((path, entry["crop"], f'{entry["artist"]} {path.stem}'))
    for path in args.proof:
        samples.append((path, args.crop, path.name))
    print(f'{"Source":<34}  Ink    Black  White  Order  Long   R10    R90')
    for path, crop, label in samples:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise SystemExit(f"Cannot read {path}")
        values = metrics(img, crop)
        print(f"{label:<34}", " ".join(f"{x:6.3f}" for x in values))


if __name__ == "__main__":
    main()
