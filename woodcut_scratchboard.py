#!/usr/bin/env python3
"""
WARD — deterministic white-line woodcut / scratchboard portrait renderer.

Renders a portrait photograph as a high-contrast relief print: white gouge
lines carved out of solid black ink, a speckled black block background and a
hand-cut white frame.

The default cuts vary in length, taper and pressure. Shadow planes reserve
solid ink. The classic screen remains available with --classic.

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
from pathlib import Path

import cv2
import numpy as np

from engraving_form import eye_detail, flow, impression
from engraving_core import (Laser, add_laser_args, laser_from_args, write_print, Photo, add_region_args, build_warp, estimate_foreground_mask,
                            gblur, load_bgr, load_photo, load_regions, lowfreq_noise, prepare_photo,
                            print_bands, recover_tones, resize_to_work_dim, smoothstep, to_bgr,
                            validate_controls)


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
    primary_angle: float = 22.0
    secondary_angle: float = 48.0
    texture_angle: float = 68.0
    ridge_gain: float = 7.5           # carved white highlight strength
    valley_gain: float = 5.2          # black feature anchoring strength
    speckle_density: float = 0.0022   # fraction of pixels seeded as pinholes
    border_frac: float = 0.032        # white frame width / shortest edge
    seed: int = 11
    texture: float = 1.0            # short marks in hair and dark fabric
    detail: float = 1.0             # local contrast and feature emphasis
    auto_exposure: bool = True      # restore dim or washed-out source tones
    isolate: bool = True            # separate the figure from the backdrop
    guided: bool = True             # local five-point face guidance
    paper: bool = False             # textured colour PNG
    carved: bool = True
    print_scale: int = 1            # re-screen at 1x or 2x without changing the design
    denoise: bool = True            # adapt to sensor grain before recovering contrast
    midtones: float = 0.0           # darker to lighter, preserving black and white

    def validate(self):
        validate_controls(self)
        if self.contrast_gamma <= 0:
            raise ValueError("contrast_gamma must be positive")
        if not 0 <= self.black_clip < self.white_clip <= 1:
            raise ValueError("black_clip must be below white_clip within [0, 1]")
        if not 0 <= self.speckle_density <= 1:
            raise ValueError("speckle_density must be within [0, 1]")
        if self.border_frac < 0:
            raise ValueError("border_frac must be nonnegative")
        if not 0 <= self.texture <= 2 or not 0 <= self.detail <= 2:
            raise ValueError("texture and detail must be within [0, 2]")


def frame_edges(shape, fraction, rng):
    """Four cut edges, in design pixels, shared by both output scales."""
    h, w = shape
    bw = fraction * min(shape)
    amp = min(bw * 0.25, max(0.6, 0.09 * bw))

    def profile(n):
        def noise(cell, interp):
            values = rng.standard_normal((1, max(4, n // cell))).astype(np.float32)
            return cv2.resize(values, (n, 1), interpolation=interp)[0]

        return bw + amp * (0.8 * noise(90, cv2.INTER_CUBIC) + 0.25 * noise(12, cv2.INTER_LINEAR))

    return profile(w), profile(w), profile(h), profile(h)


def paper_tooth(shape, density, rng):
    """Vary the sizes of pinholes without filling the highlights with grain."""
    seeds = rng.random(shape, dtype=np.float32)
    small = gblur((seeds < density * 0.85).astype(np.float32), 0.6)
    large = gblur((seeds > 1 - density * 0.15).astype(np.float32), 1.1)
    return np.clip(small / 0.45 + large / 0.10, 0.0, 1.0)


def _carving_fields(photo, p, rng):
    y = photo.smooth
    tone = recover_tones(photo, 0.52, p.detail, p.midtones)
    # A soft shoulder retains white cloth seams before the paper clips.
    shoulder = min(0.14, max(0, 1 - p.white_clip), (p.white_clip - p.black_clip) * 0.4)
    tone -= np.maximum(tone - (p.white_clip - shoulder), 0) * 0.47
    tone = np.clip((tone - p.black_clip) / max(p.white_clip - p.black_clip, 1e-3), 0, 1)
    tone **= p.contrast_gamma

    # Two scales distinguish glints and fine hairs from broader folds.
    fine = gblur(photo.gray, 0.85)
    middle = gblur(y, 3.0)
    ridge = (fine - middle) + 0.55 * (y - gblur(y, 7.0))
    dark = 1 - smoothstep(0.15, 0.25, y)
    light = smoothstep(0.24, 1.00, ridge * p.ridge_gain * p.detail * (1 + 0.90 * dark))
    valley = smoothstep(0.145, 0.72, -ridge * p.valley_gain * p.detail)
    # Keep the deepest cuts black even where a cross-gouge runs over a pupil.
    valley = np.maximum(valley, 1 - smoothstep(0.025, 0.085, fine))
    light = np.maximum(light, smoothstep(0.80, 0.94, photo.gray))

    # Short, tapered cuts follow the strength of the local light. No marks
    # in dead black, isolated bright glints, or the edges of facial features.
    if p.carved:
        # Gather the marks on lit planes and folds of hair and cloth. Shaded
        # planes stay solid, so contrast rather than noise places each cut.
        broad = gblur(y, 4 * max(y.shape) / 1600)
        texture = smoothstep(0.04, 0.13, broad) * dark * 0.75
    else:
        dash = lowfreq_noise(y.shape, 13, rng)
        texture = smoothstep(0.035, 0.145, fine) * dark
        texture *= smoothstep(-0.55, 0.65, dash)
    texture *= (1 - smoothstep(0.025, 0.09, np.abs(ridge)))
    texture = np.minimum(0.35, texture * p.texture * 0.225)
    return tone, np.clip(light, 0, 1), valley, texture


_CUT_VARIATION = np.sin(np.arange(4096, dtype=np.float32) * 12.989 + 0.73)


def _gouge(phase, along, pitch, width):
    """Cut successive tapered strokes, each with a different run and pressure."""
    lane = np.floor(phase / pitch).astype(np.int32)
    tool = _CUT_VARIATION[lane & 4095]
    run = along / (pitch * (9.2 + 3.8*tool)) + 7.13 * tool
    travel = run - np.floor(run)
    # A quick entry and a much longer release. Highlights coalesce into
    # areas of uncut paper. Shadow marks stay short and separate.
    stop = 0.60 + 0.42*smoothstep(0.0, 0.50, width)
    tip = smoothstep(0, 0.15, travel) * smoothstep(0, 0.33, stop - travel)
    pressure = (1 - smoothstep(0.38, 0.92, width)) * (1.23*tip - 1)
    cut = np.clip(width * (1 + pressure) + 0.15*tool*tip*width*(1-width), 0, 1)
    # In very light wood the remaining slivers of ink taper as well.
    pale = smoothstep(0.54, 0.87, width)
    cut += pale * ((1 - cut) - (1 - width) * tip * (1.25 + 0.62*tool))
    cut = np.clip(cut, 0, 1)
    offset = (0.064 * pitch) * tip * (travel - 0.37) * (1 - cut)
    return phase + offset, cut


def _wood_fields(photo, p, form, tone, light, valley, texture):
    """Separate solid masses, midtone cuts and fine accents before carving."""
    shape = tone.shape
    focus = form.field("focus", shape) if form.points is not None else 0.0
    # Group neighbouring tones across flat planes, retaining feature edges.
    radius = max(1.0, p.line_period * 0.51)
    broad = gblur(tone, radius)
    local = np.abs(broad - tone)
    group = (1 - focus) * (1 - smoothstep(0.05, 0.21, local))
    grouped = tone + group * 0.84 * (broad - tone)
    mass = smoothstep(0.073, 0.89, grouped)
    tone = grouped + 0.82 * (mass - grouped) * (1 - focus)
    tone += 0.81 * (1 - tone) * smoothstep(0.72, 0.95, tone) * (1-focus)
    # Fade the ruling over actual eyes. Keep the observed dark cores, glints
    # and lid boundaries. Flat skin receives few isolated scratches.
    fine = gblur(photo.gray, 0.67)
    light *= 0.42 + 0.58*np.maximum(focus, smoothstep(0.09, 0.27, local))
    light = np.maximum(light, smoothstep(0.81, 0.95, fine))
    if form.points is not None:
        accent = eye_detail(photo, form)
        eyes = form.field("eyes", shape)
        light = np.maximum(light, eyes * smoothstep(0.43, 0.78, fine + 0.045*accent))
        valley = np.maximum(valley, eyes * (1 - smoothstep(0.12, 0.32, fine + 0.055*accent)))
        texture *= 1 - 0.9 * form.field("face", shape)
    return tone, light, valley, texture


def _block_grain(shape, density, rng):
    """Clusters of broken fibres in dry patches of ink."""
    dry = smoothstep(-0.3, 1.6, lowfreq_noise(shape, 34, rng))
    flecks = rng.random(shape, dtype=np.float32) < density * (0.018 + 0.69*dry)
    grit = cv2.GaussianBlur(flecks.astype(np.float32), (7, 5), 1.03, sigmaY=0.47)
    return np.clip(grit * (1.3 + 2.3*dry), 0, 1)


def render_woodcut_scratchboard(img_bgr: np.ndarray, p: WoodcutParams,
                                verbose: bool = False, *, prepared: Photo | None = None,
                                regions=None, vector: bool = False,
                                laser: Laser | None = None) -> np.ndarray | bytes:
    p.validate()
    t0 = time.time()
    rng = np.random.default_rng(p.seed)
    photo = prepared or prepare_photo(
        img_bgr, p.work_dim, p.isolate, p.auto_exposure, p.guided and p.carved, p.denoise)
    h, w = photo.gray.shape
    if verbose:
        print(f"[ward] {w}x{h} mask done ({time.time() - t0:.2f}s)")

    warp = build_warp(photo, p.warp_strength, p.wobble, rng)
    tone, light, valley, texture = _carving_fields(photo, p, rng)
    if p.carved:
        form = photo.form(p.guided)
        warp *= 0.41
        warp += flow(form, (h, w), p.primary_angle, p.warp_strength, wood=True)
        tone, light, valley, texture = _wood_fields(photo, p, form, tone, light, valley, texture)
    tooth = None
    if p.speckle_density:
        grain = _block_grain if p.carved else paper_tooth
        tooth = grain((h, w), p.speckle_density, rng)
    if p.border_frac > 0:
        top, bottom, left, right = frame_edges((h, w), p.border_frac, rng)

    if p.carved:
        # Choose the cutting direction from the surrounding plane, not from
        # each pixel. A per-pixel blend crosses both families into a mesh.
        side_field = 1 - smoothstep(0.15, 0.21, gblur(tone, p.line_period * 0.55))

    def paint(band):
        t = band.sample(tone)
        bend = band.sample(warp)
        if p.carved:
            hair = cloth = focus = 0.0
            if form.points is not None:
                hair, cloth = band.proxy(form.hair), band.proxy(form.cloth)
                focus = band.proxy(form.focus)
            # Bare highlights and dark reserves frame a series of angled cuts.
            cross = 0.18 * t * smoothstep(0.11, 0.26, t) * (1 - smoothstep(0.28, 0.53, t))
            cross *= (1 - focus) * (0.55 + 0.45 * band.proxy(form.grain))
            # Lay the hair in locks and the dark cloth in coarser facets.
            if form.points is not None:
                cross += (t - cross) * (0.78*hair + 0.53*cloth) * (1-focus) * (1 - smoothstep(0.24, 0.49, t))
            # Change direction across a major shadow plane. Switch families
            # where the gouges already taper to avoid a broad mesh of lines.
            side = band.sample(side_field)
            cross += (t - cross) * 0.94 * side * (1 - focus)
            cross = np.minimum(cross, 0.92*t)
            # Leave deep shadow solid. Hairline cross cuts read as scratches.
            cross *= smoothstep(0.032, 0.08, cross)
            main = (t - cross) / (1 - cross)
            cuts = band.screen(p.primary_angle, p.line_period, bend, main, tool=_gouge)
            second = band.screen(-p.secondary_angle, p.line_period * 1.26,
                                 -0.48*bend, cross, tool=_gouge)
            cuts += (1 - cuts) * second
            if p.texture:
                short = band.sample(texture) * (1 + hair*0.6 + cloth*0.43)
                marks = band.screen(p.texture_angle, p.line_period * 0.69,
                                    0.91*bend, short, tool=_gouge)
                cuts += (1 - cuts) * marks
        else:
            cross = 0.37 * t * smoothstep(0.035, 0.20, t) * (1 - smoothstep(0.28, 0.55, t))
            main = (t - cross) / (1 - cross)
            cuts = band.screen(p.primary_angle, p.line_period, bend, main)
            second = band.screen(p.secondary_angle, p.line_period * 1.10, -0.52 * bend, cross)
            cuts += (1 - cuts) * second
            if p.texture:
                marks = band.screen(p.texture_angle, p.line_period * 0.81, 0.78 * bend,
                                    band.sample(texture))
                cuts += (1 - cuts) * marks
        cuts = np.maximum(cuts, band.sample(light))
        dark_features = band.sample(valley)
        fg = band.sample(photo.fg)
        canvas = cuts * (1 - dark_features) * fg
        if tooth is not None:
            grain = band.sample(tooth) * (1 - fg * dark_features)
            canvas = np.maximum(canvas, grain)
        if p.border_frac > 0:
            def edge(values, coords):
                return np.interp(coords, np.arange(len(values)), values).astype(np.float32)

            dy = np.minimum(band.y - edge(top, band.x), h - 1 - band.y - edge(bottom, band.x))
            dx = np.minimum(band.x - edge(left, band.y), w - 1 - band.x - edge(right, band.y))
            inside = np.clip(np.minimum(dx, dy) * band.scale + 0.5, 0, 1)
            canvas = 1 - (1 - canvas) * inside
        return canvas

    # The screens cut white lines out of the block.
    out = print_bands((h, w), p.print_scale, paint, regions=regions, vector=vector,
                      laser=laser, ink_strokes=False)
    if verbose:
        print(f"[ward] woodcut done ({time.time() - t0:.2f}s)")
    if laser is not None or vector or not p.paper:
        return out
    return impression(out, p.seed, p.print_scale, wood=True)


# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv=None) -> argparse.Namespace:
    d = WoodcutParams()
    ap = argparse.ArgumentParser(
        description="WARD: deterministic white-line woodcut / scratchboard portrait renderer.")
    ap.add_argument("input", help="input portrait image")
    ap.add_argument("output", help="output PNG or SVG path")
    add_region_args(ap)
    add_laser_args(ap)
    ap.add_argument("--no-guidance", action="store_true", help="disable local face detection")
    ap.add_argument("--paper", action="store_true", help="simulate ink and paper in the raster output")
    ap.add_argument("--classic", action="store_true", help="use the original continuous cut screen")
    ap.add_argument("--work-dim", type=int, default=d.work_dim,
                    help="longest edge before print scaling (default %(default)s)")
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
    ap.add_argument("--primary-angle", type=float, default=None,
                    help="primary gouge angle in degrees (22 carved, -10 classic)")
    ap.add_argument("--speckle-density", type=float, default=d.speckle_density,
                    help="paper-tooth pinhole density (default %(default)s)")
    ap.add_argument("--border-frac", type=float, default=d.border_frac,
                    help="white frame width as a fraction of the short edge (default %(default)s)")
    ap.add_argument("--seed", type=int, default=d.seed, help="noise seed (default %(default)s)")
    ap.add_argument("--texture", type=float, default=d.texture,
                    help="density of short cuts in hair and fabric (0 to 2)")
    ap.add_argument("--detail", type=float, default=d.detail,
                    help="local contrast and feature emphasis (0 to 2)")
    ap.add_argument("--midtones", type=float, default=d.midtones,
                    help="darken or lighten midtones (-1 to 1)")
    ap.add_argument("--no-denoise", action="store_true", help="skip adaptive grain reduction")
    ap.add_argument("--no-auto-exposure", action="store_true", help="preserve the source exposure")
    ap.add_argument("--full-image", action="store_true", help="skip subject isolation")
    ap.add_argument("--print-scale", type=int, choices=(1, 2), default=d.print_scale,
                    help="multiply output dimensions while keeping the same composition")
    ap.add_argument("-q", "--quiet", action="store_true", help="suppress progress output")
    args = ap.parse_args(argv)
    if args.primary_angle is None:
        args.primary_angle = -10 if args.classic else d.primary_angle
    return args


def main(argv=None) -> int:
    a = parse_args(argv)
    params = WoodcutParams(
        work_dim=a.work_dim, line_period=a.line_period, warp_strength=a.warp_strength,
        wobble=a.wobble, black_clip=a.black_clip, white_clip=a.white_clip,
        contrast_gamma=a.contrast_gamma, primary_angle=a.primary_angle,
        speckle_density=a.speckle_density, border_frac=a.border_frac, seed=a.seed,
        texture=a.texture, detail=a.detail, isolate=not a.full_image, print_scale=a.print_scale,
        guided=not a.no_guidance, paper=a.paper, carved=not a.classic,
        auto_exposure=not a.no_auto_exposure, denoise=not a.no_denoise, midtones=a.midtones)
    vector = Path(a.output).suffix.lower() == ".svg"
    try:
        laser = laser_from_args(a)
        out = render_woodcut_scratchboard(
            load_photo(a.input), params, verbose=not a.quiet, regions=load_regions(a),
            vector=vector, laser=laser)
        write_print(a.output, out, laser)
    except (ValueError, OSError, cv2.error) as exc:
        print(exc, file=sys.stderr)
        return 1
    if not a.quiet:
        print(f"[ward] wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
