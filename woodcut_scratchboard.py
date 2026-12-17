#!/usr/bin/env python3
"""
WARD — deterministic white-line woodcut / scratchboard portrait renderer.

Renders a portrait photograph as a high-contrast relief print: white gouge
lines carved out of solid black ink, carved white rim highlights on dark hair
and clothing, a speckled black block background and a hand-cut white frame.

Like its sibling MELLAN (copperplate engraving), every hatching layer is a
continuous phase-modulated threshold screen evaluated over a smoothly warped
coordinate field, so gouges never break or collide. The tonal logic is
inverted: white cuts widen with brightness instead of black lines widening
with darkness.

Dependencies: numpy, opencv-python.

Usage:
    python woodcut_scratchboard.py portrait.jpg woodcut.png
    python woodcut_scratchboard.py portrait.jpg out.png --white-clip 0.72 --black-clip 0.18
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #

@dataclass
class WoodcutParams:
    work_dim: int = 1600              # longest edge of the working canvas (px)
    line_period: float = 11.0         # gouge spacing (px at work_dim)
    warp_strength: float = 26.0       # relief displacement amplitude (px)
    wobble: float = 2.4               # hand-pushed gouge irregularity (px)
    black_clip: float = 0.14          # tone mapped to solid black
    white_clip: float = 0.78          # tone mapped to paper white
    contrast_gamma: float = 1.15
    primary_angle: float = -10.0
    secondary_angle: float = 48.0
    texture_angle: float = 68.0
    ridge_gain: float = 7.5           # carved white highlight strength
    valley_gain: float = 5.2          # black feature anchoring strength
    speckle_density: float = 0.0022   # fraction of pixels seeded as pinholes
    border_frac: float = 0.032        # white frame width / shortest edge
    seed: int = 11


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def gblur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REFLECT101)


def percentile_stretch(img: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / max(b - a, 1e-6), 0.0, 1.0)


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def resize_to_work_dim(img: np.ndarray, work_dim: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = work_dim / float(max(h, w))
    if abs(scale - 1.0) < 1e-6:
        return img.copy()
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=interp)


def to_bgr(img: np.ndarray) -> np.ndarray:
    """Normalise a decoded image (gray, BGR or BGRA; any depth) to 8-bit BGR.

    Transparent pixels are composited over white paper.
    """
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(img)


def load_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if img.ndim == 2 or img.shape[2] == 3:
        # IMREAD_UNCHANGED ignores EXIF orientation; re-read so phone photos
        # come out upright (alpha images keep the unchanged read).
        upright = cv2.imread(path, cv2.IMREAD_COLOR)
        if upright is not None:
            img = upright
    return to_bgr(img)


def lowfreq_noise(shape: tuple[int, int], cell: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth zero-mean, unit-std noise: a coarse random grid upsampled cubically."""
    h, w = shape
    gh, gw = max(2, h // cell), max(2, w // cell)
    grid = rng.standard_normal((gh, gw)).astype(np.float32)
    noise = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    return (noise - noise.mean()) / (noise.std() + 1e-6)


def phase_coordinate(shape: tuple[int, int], angle_deg: float) -> np.ndarray:
    """Signed distance across lines running at angle_deg (image y points down)."""
    h, w = shape
    t = np.deg2rad(angle_deg)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return xs * np.float32(np.sin(t)) + ys * np.float32(np.cos(t))


def triangle_wave(u: np.ndarray, period: float) -> np.ndarray:
    """0 at gouge centres, 1 halfway between gouges."""
    return np.abs(((u / period) % 1.0) * 2.0 - 1.0)


# --------------------------------------------------------------------------- #
# Subject masking
# --------------------------------------------------------------------------- #

def estimate_foreground_mask(img_bgr: np.ndarray, iterations: int = 5) -> np.ndarray:
    """Soft figure/background mask in [0, 1] via GrabCut on a 500 px proxy."""
    h, w = img_bgr.shape[:2]
    scale = 500.0 / max(h, w)
    small = cv2.resize(img_bgr, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    sh, sw = small.shape[:2]

    # Centred portrait box (0.05w, 0.03h, 0.90w, 0.96h). The strip above it
    # and the side strips beside the head (top 55 %) are hard background, so
    # the backdrop colour model is learned from the backdrop alone.
    # Below shoulder height the frame edges are ambiguous: portraits are
    # cropped through the torso, so a dark suit often touches the frame,
    # while a backdrop lit with a gradient may also reach it. Those edge
    # pixels are seeded as probable background only if their colour matches
    # the hard backdrop; everything else starts as probable foreground.
    x0, y0 = int(0.05 * sw), int(0.03 * sh)
    x1, y1 = x0 + int(0.90 * sw), y0 + int(0.96 * sh)
    shoulder = int(0.55 * sh)
    hard_bg = np.zeros((sh, sw), bool)
    hard_bg[:y0, :] = True
    hard_bg[:shoulder, :x0] = True
    hard_bg[:shoulder, x1:] = True
    edge = np.zeros((sh, sw), bool)
    edge[:, :x0] = True
    edge[:, x1:] = True
    edge[y1:, :] = True

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = lab[hard_bg]
    mu = ref.mean(axis=0)
    sd = np.maximum(ref.std(axis=0), (4.0, 2.0, 2.0))
    backdrop_like = np.sqrt((((lab - mu) / (6.0 * sd)) ** 2).sum(axis=-1)) < 1.0

    mask = np.full((sh, sw), cv2.GC_PR_FGD, np.uint8)
    mask[edge & backdrop_like] = cv2.GC_PR_BGD
    mask[hard_bg] = cv2.GC_BGD

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    # GrabCut seeds its GMMs with k-means on OpenCV's global RNG: pin it so
    # repeated calls in one process give identical masks.
    cv2.setRNGSeed(12345)
    try:
        cv2.grabCut(small, mask, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
        fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        fg = np.zeros((sh, sw), np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg = _clean_mask(fg, min_frac=0.02)

    if fg.mean() < 0.02:
        fg = np.zeros((sh, sw), np.uint8)
        cv2.ellipse(fg, (sw // 2, sh // 2), (int(0.40 * sw), int(0.46 * sh)), 0, 0, 360, 1, -1)

    fg = cv2.resize(fg.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(gblur(fg, 4.0), 0.0, 1.0)


def _clean_mask(fg: np.ndarray, min_frac: float) -> np.ndarray:
    """Fill interior holes and drop specks smaller than `min_frac` of the frame."""
    h, w = fg.shape
    padded = np.pad(1 - fg, 1, constant_values=1).astype(np.uint8)
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 2)
    fg = np.where(padded[1:-1, 1:-1] == 1, 1, fg).astype(np.uint8)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_frac * h * w
    return keep[labels]


# --------------------------------------------------------------------------- #
# Print materiality
# --------------------------------------------------------------------------- #

def add_print_border_and_speckles(canvas: np.ndarray, p: WoodcutParams,
                                  rng: np.random.Generator) -> np.ndarray:
    """Paper-tooth pinholes through the ink and a wobbled, hand-cut white frame."""
    h, w = canvas.shape

    # Sparse white pinholes, softened so they read as paper tooth, not noise.
    seeds = (rng.random((h, w)) < p.speckle_density).astype(np.float32)
    sizes = rng.random((h, w)).astype(np.float32)
    # Most seeds are sub-pixel paper tooth; a few open into visible pinholes.
    small = gblur(seeds * (sizes < 0.85), 0.6)
    large = gblur(seeds * (sizes >= 0.85), 1.1)
    pin = np.clip(small / 0.45 + large / 0.10, 0.0, 1.0)
    canvas = np.maximum(canvas, pin)

    # Hand-cut frame: each edge of the block wanders by a couple of pixels.
    bw = p.border_frac * min(h, w)
    amp = max(1.0, 0.09 * bw)

    def edge_profile(n: int) -> np.ndarray:
        coarse = rng.standard_normal(max(4, n // 90)).astype(np.float32)
        fine = rng.standard_normal(max(4, n // 12)).astype(np.float32)
        c = cv2.resize(coarse[None, :], (n, 1), interpolation=cv2.INTER_CUBIC)[0]
        f = cv2.resize(fine[None, :], (n, 1), interpolation=cv2.INTER_LINEAR)[0]
        return amp * (0.8 * c + 0.25 * f)

    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    top = bw + edge_profile(w)[None, :]
    bottom = (h - 1 - bw) + edge_profile(w)[None, :]
    left = bw + edge_profile(h)[:, None]
    right = (w - 1 - bw) + edge_profile(h)[:, None]

    # Signed distance (px) inside the block; positive = inside.
    d = np.minimum(np.minimum(ys - top, bottom - ys), np.minimum(xs - left, right - xs))
    inside = np.clip(d + 0.5, 0.0, 1.0)
    return canvas * inside + (1.0 - inside)


# --------------------------------------------------------------------------- #
# Main renderer
# --------------------------------------------------------------------------- #

def render_woodcut_scratchboard(img_bgr: np.ndarray, p: WoodcutParams,
                                verbose: bool = False) -> np.ndarray:
    t0 = time.time()
    rng = np.random.default_rng(p.seed)

    img = resize_to_work_dim(img_bgr, p.work_dim)
    h, w = img.shape[:2]
    gray_u8 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = gray_u8.astype(np.float32) / 255.0

    fg = estimate_foreground_mask(img)
    fg_bin = (fg > 0.45).astype(np.float32)
    # A sub-pixel feather keeps the silhouette edge anti-aliased through the snap.
    fg_bin = gblur(fg_bin, 1.0)
    if verbose:
        print(f"[ward] {w}x{h} mask done ({time.time() - t0:.2f}s)")

    # ---- Stage 1: chiaroscuro tone shaping -------------------------------- #
    smooth = cv2.bilateralFilter(gray_u8, d=9, sigmaColor=28, sigmaSpace=28)
    smooth = smooth.astype(np.float32) / 255.0
    illum = gblur(smooth, 110.0)
    lifted = percentile_stretch((smooth + 0.06) / (illum + 0.30), 1.0, 99.0)
    tone = 0.58 * smooth + 0.42 * lifted
    tone = np.clip((tone - p.black_clip) / max(p.white_clip - p.black_clip, 1e-3), 0.0, 1.0)
    tone = np.power(tone, p.contrast_gamma).astype(np.float32)

    # ---- Stage 2: relief-warped white gouge hatching ---------------------- #
    relief = 0.65 * gblur(smooth, 48.0) + 0.35 * gblur(smooth, 15.0)
    relief -= relief.mean()
    xn = (np.arange(w, dtype=np.float32) - 0.5 * w) / (0.5 * w)
    arch = (0.14 * xn ** 2 * h * 0.11)[None, :]
    warp = p.warp_strength * relief + arch + p.wobble * lowfreq_noise((h, w), 32, rng)

    wave1 = triangle_wave(phase_coordinate((h, w), p.primary_angle) + warp, p.line_period)
    primary_cut = np.clip((tone - wave1) / 0.10 + 0.5, 0.0, 1.0)

    # Cross-gouging only in lower midtones: highlights stay clean white and
    # deep shadows stay solid black.
    shadow_band = smoothstep(0.08, 0.16, tone) * (1.0 - smoothstep(0.42, 0.52, tone))
    wave2 = triangle_wave(phase_coordinate((h, w), p.secondary_angle) + warp,
                          p.line_period * 1.10)
    secondary_cut = np.clip((0.40 * tone - wave2) / 0.10 + 0.5, 0.0, 1.0) * shadow_band

    woodcut = np.maximum(primary_cut, secondary_cut)

    # ---- Stage 3: white-line ridges & dashed texture (hair, clothing) ----- #
    ridge = np.clip((gblur(smooth, 1.4) - gblur(smooth, 5.0)) * p.ridge_gain, 0.0, 1.0)
    ridge = smoothstep(0.25, 0.75, ridge)
    woodcut = np.maximum(woodcut, ridge)

    dash = lowfreq_noise((h, w), 14, rng)
    dash = (dash - dash.min()) / (dash.max() - dash.min() + 1e-6)
    dash_mask = smoothstep(0.44, 0.48, dash)
    wave3 = triangle_wave(phase_coordinate((h, w), p.texture_angle) + 0.6 * warp,
                          p.line_period * 0.85)
    texture = np.clip((0.14 - wave3) / 0.10 + 0.5, 0.0, 1.0) * dash_mask
    # Subtle: only mid-dark foreground (hair, fabric, deep shade) gets dashes.
    dark_gate = 1.0 - smoothstep(0.30, 0.38, smooth)
    woodcut = np.maximum(woodcut, 0.85 * texture * dark_gate)

    # ---- Stage 4: dark-valley anchoring, ink snap, frame ------------------ #
    g_small = gblur(gray, 1.2)
    g_med = gblur(gray, 3.5)
    valley = np.clip((g_med - g_small) * p.valley_gain, 0.0, 1.0)
    valley = smoothstep(0.15, 0.60, valley)
    valley *= 1.0 - smoothstep(0.78, 0.86, gray)      # rescue catchlights
    woodcut *= 1.0 - valley

    canvas = woodcut * fg_bin                          # solid black block behind
    canvas = np.clip((canvas - 0.38) / 0.24, 0.0, 1.0)  # high-contrast print snap

    canvas = add_print_border_and_speckles(canvas, p, rng)

    if verbose:
        print(f"[ward] woodcut done ({time.time() - t0:.2f}s)")
    return (np.clip(canvas, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv=None) -> argparse.Namespace:
    d = WoodcutParams()
    ap = argparse.ArgumentParser(
        description="WARD: deterministic white-line woodcut / scratchboard portrait renderer.")
    ap.add_argument("input", help="input portrait image")
    ap.add_argument("output", help="output PNG path")
    ap.add_argument("--work-dim", type=int, default=d.work_dim,
                    help="longest edge of the working canvas in px (default %(default)s)")
    ap.add_argument("--line-period", type=float, default=d.line_period,
                    help="gouge spacing in px (default %(default)s)")
    ap.add_argument("--warp-strength", type=float, default=d.warp_strength,
                    help="relief warp amplitude in px (default %(default)s)")
    ap.add_argument("--wobble", type=float, default=d.wobble,
                    help="hand-cut wobble amplitude in px (default %(default)s)")
    ap.add_argument("--black-clip", type=float, default=d.black_clip,
                    help="tone mapped to solid black (default %(default)s)")
    ap.add_argument("--white-clip", type=float, default=d.white_clip,
                    help="tone mapped to paper white (default %(default)s)")
    ap.add_argument("--contrast-gamma", type=float, default=d.contrast_gamma,
                    help="gamma applied after clipping (default %(default)s)")
    ap.add_argument("--primary-angle", type=float, default=d.primary_angle,
                    help="primary gouge angle in degrees (default %(default)s)")
    ap.add_argument("--speckle-density", type=float, default=d.speckle_density,
                    help="paper-tooth pinhole density (default %(default)s)")
    ap.add_argument("--border-frac", type=float, default=d.border_frac,
                    help="white frame width as a fraction of the short edge (default %(default)s)")
    ap.add_argument("--seed", type=int, default=d.seed, help="noise seed (default %(default)s)")
    ap.add_argument("-q", "--quiet", action="store_true", help="suppress progress output")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    params = WoodcutParams(
        work_dim=a.work_dim, line_period=a.line_period, warp_strength=a.warp_strength,
        wobble=a.wobble, black_clip=a.black_clip, white_clip=a.white_clip,
        contrast_gamma=a.contrast_gamma, primary_angle=a.primary_angle,
        speckle_density=a.speckle_density, border_frac=a.border_frac, seed=a.seed)
    out = render_woodcut_scratchboard(load_bgr(a.input), params, verbose=not a.quiet)
    if not cv2.imwrite(a.output, out):
        print(f"Could not write {a.output}", file=sys.stderr)
        return 1
    if not a.quiet:
        print(f"[ward] wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
