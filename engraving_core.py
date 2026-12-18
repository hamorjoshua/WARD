"""Shared, deterministic photo preparation and print geometry for WARD and MELLAN."""
from __future__ import annotations

from dataclasses import dataclass, fields
from math import isfinite
from numbers import Integral

import cv2
import numpy as np


def validate_controls(params):
    """Check common numeric controls before allocating a working canvas."""
    for field in fields(params):
        if isinstance(field.default, float) and not isfinite(getattr(params, field.name)):
            raise ValueError(f"{field.name} must be finite")
    if not isinstance(params.work_dim, Integral) or params.work_dim <= 0:
        raise ValueError("work_dim must be a positive integer")
    if not isinstance(params.print_scale, Integral) or params.print_scale not in (1, 2):
        raise ValueError("print_scale must be 1 or 2")
    if params.line_period <= 0:
        raise ValueError("line_period must be positive")
    if not -1 <= params.midtones <= 1:
        raise ValueError("midtones must be within [-1, 1]")
    if not isinstance(params.seed, Integral) or params.seed < 0:
        raise ValueError("seed must be a nonnegative integer")


def gblur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Calculate broad lighting fields on a smaller grid, fine detail at full size."""
    if sigma >= 10:
        h, w = img.shape
        step = int(sigma / 4)
        size = (max(1, round(w / step)), max(1, round(h / step)))
        proxy = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(proxy, (0, 0), sigma / step)
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(img, (0, 0), sigma)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def resize_to_work_dim(img: np.ndarray, work_dim: int, *, upscale=cv2.INTER_CUBIC) -> np.ndarray:
    h, w = img.shape[:2]
    scale = work_dim / float(max(h, w))
    if abs(scale - 1.0) < 1e-6:
        return img.copy()
    interp = upscale if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=interp)


def as_u8(img):
    if img.dtype == np.uint16:
        return cv2.convertScaleAbs(img, alpha=1.0 / 257)
    # Normalized floating-point photos already have an absolute black and
    # white point. Min/max stretching would turn a uniform white image black.
    if np.issubdtype(img.dtype, np.floating) and img.min() >= 0 and img.max() <= 1:
        return np.rint(img * 255).astype(np.uint8)
    if img.dtype != np.uint8:
        return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def to_bgr(img: np.ndarray) -> np.ndarray:
    """Normalise a decoded image (gray, BGR or BGRA; any depth) to 8-bit BGR.

    Transparent pixels are composited over white paper.
    """
    img = as_u8(img)
    if img.ndim == 2 or img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = np.rint(img[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(img)


def decode_photo(read, signature):
    """Use the same depth, alpha and orientation rules for file and byte decoders."""
    color = cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH
    # JPEG has no alpha. Apply EXIF orientation on its first and only read.
    jpeg = signature == b"\xff\xd8"
    img = read(color if jpeg else cv2.IMREAD_UNCHANGED)
    if img is not None and not jpeg and (img.ndim == 2 or img.shape[2] == 3):
        # IMREAD_UNCHANGED ignores EXIF orientation in opaque non-JPEG files.
        del img  # Avoid holding two full-size decoded photos at once.
        img = read(color)
        if img is None:
            img = read(cv2.IMREAD_UNCHANGED)
    return as_u8(img) if img is not None else None


def load_photo(path: str) -> np.ndarray:
    """Retain transparent cutouts and honour EXIF rotation on opaque photos."""
    with open(path, "rb") as source:
        signature = source.read(2)
    img = decode_photo(lambda mode: cv2.imread(path, mode), signature)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def load_bgr(path: str) -> np.ndarray:
    """Compatibility loader for callers that want alpha flattened on white."""
    return to_bgr(load_photo(path))


def lowfreq_noise(shape: tuple[int, int], cell: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth zero-mean, unit-std noise: a coarse random grid upsampled cubically."""
    h, w = shape
    gh, gw = max(2, h // cell), max(2, w // cell)
    grid = rng.standard_normal((gh, gw)).astype(np.float32)
    noise = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    return (noise - noise.mean()) / (noise.std() + 1e-6)


def _clean_mask(fg: np.ndarray, min_frac: float) -> np.ndarray:
    """Fill enclosed holes and remove isolated islands."""
    padded = np.pad(1 - fg, 1, constant_values=1)
    cv2.floodFill(padded, None, (0, 0), 2)
    fg = (padded[1:-1, 1:-1] != 2).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_frac * fg.size
    return keep[labels]


def _refine_mask(mask: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """Fit a local linear matte to the source, keeping hair edges in focus."""
    radius = max(2, round(max(mask.shape) / 320))
    size = (2 * radius + 1,) * 2

    def mean(x):
        return cv2.blur(x, size)

    y = guide.astype(np.float32) / 255.0
    my, mm = mean(y), mean(mask)
    slope = (mean(y * mask) - my * mm) / (mean(y * y) - my * my + 0.0016)
    refined = mean(slope) * y + mean(mm - slope * my)
    return smoothstep(0.25, 0.75, refined)


def _portrait_seeds(shape):
    """Soft head and shoulder prior when colour seeding loses the torso."""
    h, w = shape
    y, x = np.ogrid[:h, :w]
    y, x = (y + 0.5) / h, np.abs((x + 0.5) / w - 0.5)
    head = (x / 0.24) ** 2 + ((y - 0.35) / 0.34) ** 2 < 1
    torso = (y > 0.47) & (x < np.minimum(0.485, 0.07 + (y - 0.47) * 1.7))
    seeds = np.full(shape, cv2.GC_PR_BGD, np.uint8)
    seeds[head | torso] = cv2.GC_PR_FGD
    seeds[(x > 0.47) & (y < 0.45)] = cv2.GC_BGD
    return seeds


def _segment(small, seeds, iterations):
    cv2.setRNGSeed(12345)
    try:
        cv2.grabCut(small, seeds, None, None, None, iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.zeros(seeds.shape, np.uint8)
    fg = seeds & 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return _clean_mask(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel), 0.01)


def estimate_foreground_mask(img_bgr: np.ndarray, iterations: int = 5, *, guided=False) -> np.ndarray:
    """Seed GrabCut from upper side strips, allowing hair to run off the top."""
    h, w = img_bgr.shape[:2]
    if min(h, w) < 8 or max(h, w) > 20 * min(h, w):
        return np.ones((h, w), np.float32)
    small = resize_to_work_dim(img_bgr, 500)
    sh, sw = small.shape[:2]
    x, y = max(1, round(0.04 * sw)), max(1, round(0.03 * sh))
    sides = np.zeros((sh, sw), bool)
    sides[:, :x] = sides[:, -x:] = True
    sample = sides.copy()
    sample[int(sh * 0.48):] = False
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = lab[sample]
    center = np.median(ref, axis=0)
    spread = np.maximum(np.median(np.abs(ref - center), axis=0) * 1.48,
                        np.array([4, 2, 2], np.float32))
    distance = np.linalg.norm((lab - center) / spread, axis=-1)
    edge = sides.copy()
    edge[:y] = edge[-y:] = True
    mask = np.full((sh, sw), cv2.GC_PR_FGD, np.uint8)
    mask[edge & (distance < 6)] = cv2.GC_PR_BGD
    sample[:y] = True
    mask[sample & (distance < 3.5)] = cv2.GC_BGD

    fg = _segment(small, mask, iterations)
    # A pale shirt can disappear even against a nearly uniform wall.
    # Keep the original mask if the extra pass only expands the backdrop.
    torso = np.s_[int(sh * 0.72):, int(sw * 0.35):int(sw * 0.65)]
    coverage = fg[torso].mean()
    busy = np.any(spread > (18, 7, 7))
    missing = coverage < 0.35
    if missing or (busy and (coverage < 0.45 or fg.mean() < 0.22)):
        alternative = _segment(small, _portrait_seeds(fg.shape), iterations)
        if (fg.mean() < alternative.mean() < 0.97
                and (not missing or alternative[torso].mean() > coverage)):
            fg = alternative
    if guided and 0.035 < fg.mean() < 0.97:
        from engraving_form import head_seeds
        prior = head_seeds(small, fg, busy)
        if prior is not None:
            seeds, crown, lost = prior
            alternate = _segment(small, seeds, min(3, iterations))
            area = alternate.mean()
            if (0.035 < area < min(0.97, fg.mean()+0.26)
                    and (not lost or alternate[crown].mean() > fg[crown].mean())
                    and (lost or area > fg.mean()*0.77)):
                fg = alternate
    # A failed selection should never cut a synthetic ellipse out of the photo.
    if fg.mean() < 0.035:
        return np.ones((h, w), np.float32)
    mask = cv2.resize(fg.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return _refine_mask(mask, cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))


@dataclass
class Photo:
    gray: np.ndarray
    smooth: np.ndarray
    fg: np.ndarray
    illumination: np.ndarray
    relief: np.ndarray

    def form(self, guided=True):
        from engraving_form import analyze
        key = "_guided" if guided else "_plain"
        if not hasattr(self, key):
            setattr(self, key, analyze(self, guided))
        return getattr(self, key)


def _unmix_backdrop(gray, fg):
    """Replace the backdrop's share of soft matte pixels with nearby figure tones.

    An opaque photo's edge pixels mix figure and wall. Left alone, the wall's
    tone traces the silhouette as a light or dark line in the print. A cutout
    gets the same treatment from its premultiplied alpha. Pixels away from
    the figure keep their tones for the face detector.
    """
    g = gray.astype(np.float32)
    back = 1 - fg
    near = gblur(fg, 4)
    wall = gblur(g * back, 4) / np.maximum(gblur(back, 4), 1e-4)
    figure = gblur(g * fg, 4) / np.maximum(near, 1e-4)
    g += back * smoothstep(0.02, 0.2, near) * (figure - wall)
    return np.rint(np.clip(g, 0, 255)).astype(np.uint8)


def _reduce_noise(gray, fg, step):
    """Suppress sensor grain before exposure and the fine relief filters.

    Sample near the source pitch on enlarged photos. The second difference
    in both axes rejects smooth shading and straight edges. Its noise gain
    is 6, and the median absolute value of a unit Gaussian is about 0.6745.
    """
    sample = gray[::step, ::step]
    if min(sample.shape) < 5:
        return gray, False
    kernel = np.outer([1, -2, 1], [1, -2, 1]).astype(np.float32)
    response = cv2.filter2D(sample, cv2.CV_16S, kernel)
    interior = fg[step:-step:step, step:-step:step] > 0.5
    values = response[1:-1, 1:-1][interior]
    if values.size < 64:
        return gray, False
    sigma = float(np.median(np.abs(values))) / (6 * 0.6745)
    if sigma <= 2:
        return gray, False
    strength = float(smoothstep(2, 6, sigma))
    radius = min(5, 2 * step + 1)
    clean = cv2.bilateralFilter(gray, 2 * radius + 1, min(55, 2.8 * sigma), radius / 2)
    return cv2.addWeighted(gray, 1 - strength, clean, strength, 0), True


def balance_exposure(gray, fg, *, grainy=False):
    """Open up dim and hazy photos without stretching near-flat sensor noise."""
    sample = gray[::3, ::3][fg[::3, ::3] > 0.5]
    if not sample.size:
        return gray
    lo, hi = np.percentile(sample, [1, 99])
    span = float(hi - lo)
    signal = span
    if grainy and span < 100:
        # Even after filtering, residual grain can make a flat patch look
        # like a faded photograph. Check for contrast over larger areas.
        interior = cv2.erode(fg, np.ones((9, 9), np.uint8))[::3, ::3] > 0.5
        if interior.any():
            means = cv2.blur(gray, (9, 9))[::3, ::3][interior]
            dark, bright = np.percentile(means, [1, 99])
            signal = min(signal, float(bright - dark))
    amount = float(smoothstep(14, 52, signal) * (1 - smoothstep(138, 212, span)))
    if amount <= 0:
        return gray
    gain = min(3.7, 210 / span)
    # Centre the range even when the noise limit caps gain. Anchoring the
    # low end at 14 would turn a narrow range of pale tones into dark ink.
    offset = 119 - gain * (lo + hi) / 2
    table = np.arange(256, dtype=np.float32)
    mapped = np.clip(table * gain + offset, 0, 255)
    table += (mapped - table) * amount
    return cv2.LUT(gray, np.rint(table).astype(np.uint8))


def prepare_photo(img_bgr: np.ndarray, work_dim: int, isolate: bool,
                  auto_exposure: bool = True, guided: bool = True, denoise: bool = True) -> Photo:
    """Prepare only source-dependent fields. The web worker reuses them between proofs."""
    img_bgr = as_u8(img_bgr)
    if (isolate and img_bgr.ndim == 3 and img_bgr.shape[2] == 4
            and img_bgr[:, :, 3].min() < 255):
        # Use a supplied cutout as-is, including its soft edges and interior
        # holes. Premultiply first so hidden RGB cannot bleed into the artwork.
        alpha = img_bgr[:, :, 3].astype(np.float32) / 255
        premul = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2GRAY) * alpha
        # Cubic ringing can push opacity past 1. Clipping only the matte
        # leaves a false bright or dark rim in its premultiplied luminance.
        fg = resize_to_work_dim(alpha, work_dim, upscale=cv2.INTER_LINEAR)
        lum = resize_to_work_dim(premul, work_dim, upscale=cv2.INTER_LINEAR)
        # Extend the nearest tones a few pixels under the matte for the filters.
        edge = gblur(lum, 4) / np.maximum(gblur(fg, 4), 1e-4)
        gray = np.rint(np.clip(lum + (1 - fg) * edge, 0, 255)).astype(np.uint8)
    else:
        img = resize_to_work_dim(to_bgr(img_bgr), work_dim)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if isolate:
            fg = estimate_foreground_mask(img, guided=guided)
            gray = _unmix_backdrop(gray, fg)
        else:
            fg = np.ones(gray.shape, np.float32)
    grainy = False
    if denoise:
        step = max(1, round(work_dim / max(img_bgr.shape[:2])))
        gray, grainy = _reduce_noise(gray, fg, step)
    if auto_exposure:
        gray = balance_exposure(gray, fg, grainy=grainy)
    smooth = cv2.bilateralFilter(gray, d=7, sigmaColor=20, sigmaSpace=5).astype(np.float32) / 255.0

    # Normalized convolution prevents a bright wall from casting a false
    # shadow over the cheek or pulling the screens along the silhouette.
    weighted = smooth * fg

    def local_light(sigma):
        sigma = max(1, sigma * work_dim / 1600)
        weight = gblur(fg, sigma)
        return np.clip(gblur(weighted, sigma) / np.maximum(weight, 0.03), 0, 1)

    illumination = local_light(106)
    relief = 0.60 * local_light(51) + 0.40 * local_light(17)
    return Photo(gray.astype(np.float32) / 255.0, smooth, fg, illumination, relief)


def recover_tones(photo: Photo, lift: float, detail: float, midtones: float = 0) -> np.ndarray:
    """Blend reflected light with exposure-normalized subject tones."""
    y = photo.smooth
    ratio = (y + 0.06) / (photo.illumination + 0.46)
    # Ignore the backdrop and bound the stretch so flat patches and camera
    # noise can't consume the entire tonal range.
    samples = ratio[::3, ::3][photo.fg[::3, ::3] > 0.5]
    lo, hi = np.percentile(samples if samples.size else ratio, [1, 99])
    black, white = min(float(lo), 0.29), max(float(hi), 0.72)
    recovered = np.clip((ratio - black) / (white - black), 0, 1)
    # Preserve the endpoints of the tonal range.
    recovered = np.clip(recovered, y ** 1.45, y ** 0.55)
    base = y + lift * (recovered - y)
    if midtones:
        # Monotone across the control range, fixing both pure black and white.
        base += 0.8 * midtones * base * (1 - base)
    structure = y - photo.relief
    return np.clip(base + detail * 0.32 * structure, 0, 1)


def build_warp(photo: Photo, strength: float, wobble: float, rng) -> np.ndarray:
    """Bend the screen over large planes while keeping small strokes legible."""
    h, w = photo.gray.shape
    x = (np.arange(w, dtype=np.float32) + 0.5 - 0.5 * w) / (0.5 * w)
    # A broad convex sweep under the relief makes the cuts wrap around
    # the figure. Keep the curvature shallow toward the shoulders.
    y = (np.arange(h, dtype=np.float32)[:, None] + 0.5) / h
    arch = min(h, w) * (0.055 + 0.062 * np.cos(3.9 * (y - 0.25))) * x ** 2
    # Reduce displacement on small canvases to keep steep edges readable.
    scale = max(h, w) / 1600
    bend = strength * min(1.0, scale) * 2.05
    noise = lowfreq_noise((h, w), max(24, round(48 * scale)), rng)
    return bend * (photo.relief - 0.45) - arch * min(1, strength / 16) + wobble * noise


def subject_center(mask):
    """Horizontal centre of mass in edge coordinates, bounded for an intact oval."""
    w = mask.shape[1]
    columns = mask.sum(axis=0, dtype=np.float64)
    mass = columns.sum()
    if mass < 1e-6:
        return 0.5 * w
    center = np.dot(columns, np.arange(w) + 0.5) / mass
    # Radius is 44% of the width. Always leave a 1% margin on each side.
    return float(np.clip(center, 0.45 * w, 0.55 * w))


# Relative angles rotate all foreground layers together. First mask wins
# where white areas overlap. Skin can explicitly protect the original screen.
REGIONS = {"skin": (0, 1.0), "hair": (-55, 0.75), "clothing": (30, 1.3)}


@dataclass
class Region:
    mask: np.ndarray
    angle: float
    spacing: float


def prepare_regions(regions, shape):
    """Normalize 8-bit grayscale masks once, before any band is painted."""
    if regions and set(regions).difference(REGIONS):
        raise ValueError("Region must be skin, hair or clothing")
    result = []
    for name in REGIONS:
        if not regions or name not in regions:
            continue
        region = regions[name]
        if not 0.5 <= region.spacing <= 2 or not np.isfinite(region.angle):
            raise ValueError(f"Invalid angle or spacing for {name}")
        mask = region.mask
        if mask.ndim != 2 or not mask.size or mask.dtype not in (np.uint8, np.uint16):
            raise ValueError("Region masks must be 8- or 16-bit grayscale")
        if mask.shape != shape:
            interp = cv2.INTER_AREA if mask.size > np.prod(shape) else cv2.INTER_LINEAR
            mask = cv2.resize(mask, shape[::-1], interpolation=interp)
        result.append(Region(as_u8(mask).astype(np.float32) / 255, region.angle, region.spacing))
    return result


def add_region_args(parser):
    for key, (angle, spacing) in REGIONS.items():
        parser.add_argument(f"--mask-{key}", help=f"white-on-black {key} selection")
        parser.add_argument(f"--{key}-angle", type=float, default=angle, help="rotation in degrees")
        parser.add_argument(f"--{key}-spacing", type=float, default=spacing, help="spacing multiplier (0.5–2)")


def add_laser_args(parser):
    parser.add_argument("--laser", type=float, metavar="INCHES",
                        help="black-and-white PNG for a laser printer, this many inches on the long edge")
    parser.add_argument("--laser-dpi", type=int, default=Laser.dpi,
                        help="printer resolution for --laser (default %(default)s)")
    parser.add_argument("--laser-tone", choices=tuple(LASER_TONES), default="normal",
                        help="lighter or darker lines for printers that print light or heavy")


def laser_from_args(args):
    return Laser.toned(args.laser, args.laser_tone, args.laser_dpi) if args.laser else None


def write_print(path, out, laser=None):
    """Save a raster, vector or laser print to the path the user named."""
    from pathlib import Path
    target = Path(path)
    if isinstance(out, bytes):
        target.write_bytes(out)
    elif laser is not None:
        if target.suffix.lower() != ".png":
            raise ValueError("Laser prints are saved as PNG.")
        target.write_bytes(encode_laser_png(out, laser.dpi))
    elif not cv2.imwrite(str(target), out):
        raise OSError(f"Could not write {path}")


def load_regions(args):
    result = {}
    for key in REGIONS:
        path = getattr(args, "mask_" + key)
        if path:
            mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Cannot read {key} mask: {path}")
            result[key] = Region(mask, getattr(args, key + "_angle"), getattr(args, key + "_spacing"))
    return result


def triangle_wave(u, period):
    """Distance from a stroke centre, in half-periods."""
    cycles = u / period
    return np.abs((cycles - np.floor(cycles)) * 2.0 - 1.0)


def coverage(wave, width, aa):
    """Pixel overlap with a periodic stripe, including subpixel strokes and gaps.

    The edge ramp alone misprints a zero-width stroke as a grey hairline.
    Limit it by both the available ink and the available gap within one pixel.
    """
    edge = (width - wave) / aa + 0.5
    return np.clip(edge, np.maximum(0, 1 - 2 * (1 - width) / aa),
                   np.minimum(1, 2 * width / aa))


# Toner gain per edge, in mm, for each laser darkness setting. Positive gain
# thins the ink to make room for spread; negative gain thickens it.
LASER_TONES = {"lighter": 0.021, "normal": 0.0, "darker": -0.021}


@dataclass(frozen=True)
class Laser:
    """A pure black-and-white toner print at the printer's native resolution.

    Toner cannot hold a hairline, and it spreads into narrow paper gaps.
    Widths are in millimetres, so the limits hold at any printer resolution.
    """
    long_edge: float = 6.0        # printed long edge, inches
    dpi: int = 600                # native resolution of the printer
    min_ink_mm: float = 0.085     # narrowest black line that prints solidly
    min_paper_mm: float = 0.127   # narrowest white line toner leaves open
    spread_mm: float = 0.0        # expected toner gain per edge; negative darkens

    def validate(self):
        if not isfinite(self.long_edge) or not 0.5 <= self.long_edge <= 40:
            raise ValueError("Laser print size must be 0.5-40 inches")
        if not isinstance(self.dpi, Integral) or not 150 <= self.dpi <= 2400:
            raise ValueError("Laser resolution must be 150-2400 dpi")
        if not 1 <= self.long_edge * self.dpi <= 12000:
            raise ValueError("Laser print would exceed 12000 px")
        if not isfinite(self.spread_mm) or abs(self.spread_mm) > 0.1:
            raise ValueError("Laser toner spread must be within ±0.1 mm")

    @classmethod
    def toned(cls, long_edge, tone="normal", dpi=600):
        if tone not in LASER_TONES:
            raise ValueError("Laser darkness must be lighter, normal or darker")
        return cls(long_edge, dpi, spread_mm=LASER_TONES[tone])

    def px(self, mm):
        return mm * self.dpi / 25.4

    def scale(self, shape):
        """Printer pixels per design pixel."""
        return self.long_edge * self.dpi / max(shape)


def _laser_cleanup(ink, laser):
    """Drop isolated toner specks and fill paper pinholes too small to print."""
    for value, size in ((1, laser.px(laser.min_ink_mm)), (0, laser.px(laser.min_paper_mm))):
        mask = (ink == value).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        small = stats[:, cv2.CC_STAT_AREA] < size * size
        small[0] = False
        if small.any():
            ink[small[labels]] = 1 - value
    return ink


def encode_laser_png(ink: np.ndarray, dpi: int) -> bytes:
    """Write a 1-bit PNG that declares its resolution, so it prints at size."""
    image = np.where(ink, 0, 255).astype(np.uint8)
    flags = [cv2.IMWRITE_PNG_COMPRESSION, 9]
    if hasattr(cv2, "IMWRITE_PNG_BILEVEL"):
        flags += [cv2.IMWRITE_PNG_BILEVEL, 1]
    ok, png = cv2.imencode(".png", image, flags)
    if not ok:
        raise ValueError("Could not encode the laser print.")
    import struct
    import zlib
    ppm = round(dpi / 0.0254)
    body = b"pHYs" + struct.pack(">IIB", ppm, ppm, 1)
    chunk = struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body))
    data = png.tobytes()
    # The IHDR chunk always ends 33 bytes in. Ancillary chunks may follow it.
    return data[:33] + chunk + data[33:]


class Band:
    """Sample smooth fields in strips, then cut the actual lines at print resolution."""

    def __init__(self, shape, start, stop, scale, regions=(), vector=False,
                 laser=None, ink_strokes=True):
        self.shape = shape
        self.scale = scale
        self.vector = vector
        self.laser = laser
        self.ink_strokes = ink_strokes
        self.rows = slice(start, stop)
        width = round(shape[1] * scale)
        self.x = (np.arange(width, dtype=np.float32)[None, :] + 0.5) / scale - 0.5
        self.y = (np.arange(start, stop, dtype=np.float32)[:, None] + 0.5) / scale - 0.5
        if scale != 1:
            self.maps = cv2.convertMaps(*np.broadcast_arrays(self.x, self.y), cv2.CV_16SC2)

        self.regions = []
        for region in regions:
            mask = self.sample(region.mask)
            if mask.any():
                self.regions.append(Region(mask, region.angle, region.spacing))

    def sample(self, field):
        if self.scale == 1:
            return field[self.rows]
        return cv2.remap(field, *self.maps, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def proxy(self, field):
        """Sample cached proxy maps without enlarging all of them at once."""
        if not hasattr(self, "_proxy_maps"):
            x = (self.x + 0.5) * field.shape[1] / self.shape[1] - 0.5
            y = (self.y + 0.5) * field.shape[0] / self.shape[0] - 0.5
            self._proxy_maps = cv2.convertMaps(*np.broadcast_arrays(x, y), cv2.CV_16SC2)
        return cv2.remap(field, *self._proxy_maps, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def screen(self, angle, period, warp, width, softness=1.0, *, background=False, tool=None):
        base = self._stripe(angle, period, warp, width, softness, tool)
        result = base
        if not background:
            # Blend screen coverages, never angles multiplied by global
            # coordinates. The latter creates phase folds at mask edges.
            for region in reversed(self.regions):
                local = base if region.angle == 0 and region.spacing == 1 else self._stripe(
                    angle + region.angle, period * region.spacing, warp, width, softness, tool)
                result = result * (1 - region.mask) + local * region.mask
        return result

    def _stripe(self, angle, period, warp, width, softness, tool):
        t = np.deg2rad(angle)
        phase = self.x * np.float32(np.sin(t)) + self.y * np.float32(np.cos(t)) + warp
        if tool is not None:
            along = self.x * np.float32(np.cos(t)) - self.y * np.float32(np.sin(t))
            phase, width = tool(phase, along, period, width)
        return self.stripe(phase, period, width, softness)

    def printable(self, width, period):
        """Limit a screen's widths to lines and gaps that toner can hold.

        A stroke is ink in black-line screens and paper in white-line ones.
        Strokes or gaps thinner than the limit widen to it when they are at
        least half as wide, otherwise they vanish. This keeps the tone on
        average while every line that prints is solid.
        """
        laser = self.laser
        if laser is None:
            return width
        pitch = np.float32(period * self.scale)
        ink, paper = laser.px(laser.min_ink_mm), laser.px(laser.min_paper_mm)
        spread = 2 * laser.px(laser.spread_mm)
        lo, hi = (ink, paper) if self.ink_strokes else (paper, ink)
        stroke = width * pitch
        stroke = stroke - spread if self.ink_strokes else stroke + spread
        stroke = np.where(stroke < lo / 2, 0, np.maximum(stroke, lo))
        stroke = np.where(pitch - stroke < hi / 2, pitch, np.minimum(stroke, pitch - hi))
        if pitch < lo + hi:
            # Too fine for either limit: print each plane as solid or open.
            stroke = np.where(width < 0.5, 0, pitch)
        return np.clip(stroke / pitch, 0, 1).astype(np.float32)

    def stripe(self, phase, period, width, softness=1):
        width = self.printable(width, period)
        if self.vector:
            # Offset both sides of each centreline by period * width / 2.
            # Preserve the signed edge through the 0.5 crossing for SVG.
            offset = (width - triangle_wave(phase, period)) * (period / 2)
            return np.where(width <= 0, 0, np.where(width >= 1, 1, np.clip(0.5 + offset, 0, 1)))
        aa = min(1.0, 2.0 * softness / (period * self.scale))
        return coverage(triangle_wave(phase, period), width, aa)


def print_bands(shape, scale, paint, *, regions=None, vector=False, laser=None,
                ink_strokes=True):
    """Paint the print in strips.

    With ``laser`` the lines are cut at the printer's resolution and the
    result is a boolean ink mask (True is toner) for ``encode_laser_png``.
    ``ink_strokes`` says whether the screens draw ink or paper.
    """
    if scale not in (1, 2):
        raise ValueError("print_scale must be 1 or 2")
    prepared = prepare_regions(regions, shape)
    if vector:
        if laser is not None:
            raise ValueError("Laser prints are raster only. Use PNG.")
        from engraving_svg import export_svg
        return export_svg(shape, lambda start, stop, s: paint(
            Band(shape, start, stop, s, prepared, vector=True)))
    h, w = shape
    if laser is not None:
        laser.validate()
        scale = laser.scale(shape)
        out = np.empty((round(h * scale), round(w * scale)), bool)
    else:
        out = np.empty((h * scale, w * scale), np.uint8)
    # Bound temporary memory even for 4800 px square exports in WebAssembly.
    for start in range(0, len(out), 128):
        band = Band(shape, start, min(start + 128, len(out)), scale, prepared,
                    laser=laser, ink_strokes=ink_strokes)
        value = paint(band)
        if laser is not None:
            out[band.rows] = value < 0.5
        else:
            out[band.rows] = np.clip(value * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if laser is not None:
        return _laser_cleanup(out.view(np.uint8), laser).view(bool)
    return out
