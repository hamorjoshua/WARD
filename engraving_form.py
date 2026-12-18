"""Small, source-dependent relief and direction fields for both printmakers.

All analysis runs on device. Five optional YuNet landmarks anchor a smooth
approximation of facial volume. They never supply luminance or draw features.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Form:
    points: np.ndarray | None
    depth: np.ndarray
    eyes: np.ndarray
    focus: np.ndarray
    hair: np.ndarray
    cloth: np.ndarray
    face: np.ndarray
    sweep: np.ndarray
    grain: np.ndarray
    normal_x: np.ndarray
    normal_y: np.ndarray
    _flows: dict = field(default_factory=dict, repr=False)

    def field(self, name, shape):
        return cv2.resize(getattr(self, name), shape[::-1], interpolation=cv2.INTER_LINEAR)


def landmarks(gray):
    """Return eye, nose and mouth positions in the proxy's pixel coordinates."""
    model = Path(__file__).with_name("models") / "yunet.onnx"
    if not hasattr(cv2, "FaceDetectorYN") or not model.exists() or min(gray.shape) < 28:
        return None
    height, width = gray.shape
    side = 320
    scale = side / max(gray.shape)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (side - w) // 2, (side - h) // 2
    canvas = np.full((side, side), 127, np.uint8)
    canvas[y:y+h, x:x+w] = cv2.resize(gray * 255, (w, h), interpolation=cv2.INTER_AREA)
    try:
        detector = cv2.FaceDetectorYN.create(str(model), "", (side, side), 0.82)
        _, boxes = detector.detect(cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR))
    except cv2.error:  # OpenCV builds without an ONNX backend
        return None
    if boxes is None or not len(boxes):
        return None
    box = max(boxes, key=lambda b: b[2] * b[3] * b[-1])
    p = (box[4:14].reshape(5, 2) - np.float32([x, y])) / scale
    span = np.linalg.norm(p[1] - p[0])
    if span < 12 or span < 0.2 * box[2] / scale or not np.isfinite(p).all():
        return None
    return p


def head_seeds(small, selected, busy):
    """Return corrected GrabCut seeds only for suspect portrait silhouettes."""
    h, w = selected.shape
    if not busy and selected[:int(0.35*h), int(0.3*w):int(0.7*w)].mean() >= 0.60:
        return None
    points = landmarks(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255)
    if points is None:
        return None
    left, right = points[:2]
    length = np.linalg.norm(right - left)
    dx, dy = (right - left) / length
    cx, cy = (left + right) * 0.5
    y, x = np.indices((h, w), np.float32)
    u = ((x - cx) * dx + (y - cy) * dy) / length
    v = ((y - cy) * dx - (x - cx) * dy) / length
    head = (u/1.33)**2 + ((v+0.13)/1.93)**2 < 1
    # Don't turn the geometric prior into a visible selection. Only seed
    # the inner head. Let colour and boundaries determine the final edges.
    crown = (np.abs(u) < 0.88) & (v < -1.04) & (v > -1.58)
    lost = crown.any() and selected[crown].mean() < 0.72
    side = (np.abs(u) > 1.25) & (v > -0.45) & (v < 1.43)
    extra = busy and side.any() and selected[side].mean() > 0.015
    if not (lost or extra):
        return None
    seeds = np.where(selected, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    seeds[head] = cv2.GC_PR_FGD
    seeds[(u/0.98)**2 + ((v+0.19)/1.50)**2 < 1] = cv2.GC_FGD
    # Preserve already selected shoulders and the colour of the backdrop.
    seeds[(v > 1.75) & (selected > 0)] = cv2.GC_FGD
    seeds[(np.abs(u) > 1.68) & (v < 1.40) & (selected == 0)] = cv2.GC_BGD
    if lost:
        seeds[(np.abs(u) > 1.72) & (v < 1.24)] = cv2.GC_BGD
    if extra and not lost:
        seeds[side] = cv2.GC_PR_BGD
        # Below the ears taper the shoulder prior toward the neck.
        seeds[(np.abs(u) > 1.08) & (v > 0.76) & (v < 1.44)] = cv2.GC_BGD
        seeds[(np.abs(u) > 1.29) & (v > -0.35) & (v < 1.42)] = cv2.GC_BGD
    if not lost:
        seeds[selected == 0] = cv2.GC_BGD
    return seeds, crown, lost


def _anatomy(points, shape):
    """Model convex and recessed planes in eye-relative coordinates."""
    y, x = np.indices(shape, np.float32)
    left, right, nose, lip_l, lip_r = points
    length = np.linalg.norm(right - left)
    dx, dy = (right - left) / length
    cx, cy = (right + left) * 0.5
    u = ((x - cx) * dx + (y - cy) * dy) / length
    v = ((y - cy) * dx - (x - cx) * dy) / length

    def local(p):
        a, b = (p - [cx, cy]) / length
        return a * dx + b * dy, b * dx - a * dy

    nx, ny = local(nose)
    mx, my = local((lip_l + lip_r) * 0.5)
    radius = np.hypot(u / 1.13, (v - 0.25) / 1.6)
    face = np.clip((1.14 - radius) * 4, 0, 1)
    eyes = np.zeros_like(u)
    focus = np.zeros_like(u)
    # Depth in proxy pixels, independent of the lightness of either cheek.
    def bump(a, b, rx, ry):
        return np.exp(-((u - a) / rx)**2 - ((v - b) / ry)**2)

    depth = 0.32 * bump(0, -0.23, 1.07, 1.10) + 0.14 * bump(mx, my + 0.42, 0.46, 0.32)
    for sign in (-1, 1):
        t = sign * 0.5
        depth += 0.15 * bump(t + nx * 0.5, ny * 0.76, 0.41, 0.39)
        depth -= 0.095 * bump(t, 0, 0.32, 0.18)
        eyes += bump(t, 0, 0.25, 0.109)
        focus += bump(t, -0.055, 0.38, 0.24)
    depth += 0.17 * bump(nx * 0.72, ny * 0.54, 0.185, 0.43)
    depth += 0.09 * bump(nx, ny, 0.23, 0.18)
    depth += 0.085 * bump(mx, my, 0.47, 0.22)
    focus += bump(nx, ny, 0.28, 0.18) + bump(mx, my, 0.47, 0.185)
    hair = np.clip((-v - 0.90 + 0.38 * u**2) * 4.2, 0, 1) * np.clip(0.21 - v*3, 0, 1)
    cloth = np.clip((v - my - 0.75 + 0.28*u**2) * 3, 0, 1) * np.clip((v - 1.04)*2, 0, 1)
    # The cheek planes turn out from the nose and back under the chin.
    # Tilt the ruling with the head, keeping the displacement continuous.
    across = u - nx * np.clip(v, 0, 1)
    jaw = np.tanh((v - 0.42) * 2.1)
    sweep = 0.38 * (across**2 - 0.36) * jaw - dy*u
    # A bowed family over either cheek and the underside of the lower lip.
    sweep -= 0.072*bump(mx, my+0.31, 0.60, 0.35)
    sweep += 0.054*(bump(-0.64, ny-0.17, 0.36, 0.31) + bump(0.64, ny-0.17, 0.36, 0.31))
    sweep *= np.exp(-((u/1.19)**4 + ((v-0.32)/1.69)**4))
    return (depth * length, np.minimum(1, eyes * 1.8), np.minimum(1, focus * 1.65),
            hair, cloth, face, sweep * length)


def analyze(photo, guided=True):
    # Even dimensions allow a fast cosine transform, including on WebAssembly.
    h, w = photo.gray.shape
    def dim(n):
        return max(2, 2 * round(n * min(1, 384 / max(h, w)) / 2))
    size = dim(w), dim(h)
    gray = cv2.resize(photo.gray, size, interpolation=cv2.INTER_AREA)
    points = landmarks(gray) if guided and min(h, w) >= 80 else None
    if points is None:
        anatomy = (np.zeros_like(gray),) * 7
    else:
        anatomy = _anatomy(points, gray.shape)

    # Structure tensor. A coherent edge influences the direction more than
    # unoriented grain or a soft gradient in the lighting.
    y = cv2.GaussianBlur(gray, (0, 0), 1.25)
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, scale=0.125)
    def pool(a):
        return cv2.GaussianBlur(a, (0, 0), 4.0)
    xx, xy, yy = pool(gx*gx), pool(gx*gy), pool(gy*gy)
    energy = xx + yy
    normal_x = (xx - yy) / (energy + 0.00013)
    normal_y = (2 * xy) / (energy + 0.00013)
    grain = np.clip(pool(np.abs(gray - y)) * 21, 0, 1)
    return Form(points, *anatomy, grain, normal_x, normal_y)


def _integrate(x, y):
    """Least-squares integration of a desired gradient with a weak centre prior."""
    rhs = np.zeros_like(x)
    dx = (x[:, :-1] + x[:, 1:]) * 0.5
    dy = (y[:-1] + y[1:]) * 0.5
    rhs[:, 1:] += dx
    rhs[:, :-1] -= dx
    rhs[1:] += dy
    rhs[:-1] -= dy
    def spectrum(n):
        return 4 * np.sin(np.arange(n, dtype=np.float32) * (np.pi / (2*n)))**2
    h, w = rhs.shape
    eigen = spectrum(h)[:, None] + spectrum(w)[None, :] + 0.0025
    return cv2.idct(cv2.dct(rhs) / eigen)


# Bounds on the local line pitch relative to the nominal spacing. Beyond
# them, lines bunch into dark bands or spread into fingerprint-like whorls.
PITCH_RANGE = (0.75, 1.3)


def _even_pitch(bend, angle, gain):
    """Keep each line's direction but bound how far apart neighbours drift.

    The stripe phase is the position across the lines plus the bend. Its
    gradient magnitude is the inverse of the local pitch. Clamp that
    magnitude, then find the least-squares bend correction with that
    gradient. A few passes absorb the part a single solve cannot integrate.
    """
    t = np.deg2rad(angle)
    a, b = np.float32(np.sin(t)), np.float32(np.cos(t))
    lo, hi = 1 / PITCH_RANGE[1], 1 / PITCH_RANGE[0]
    bend = bend.copy()
    for _ in range(4):
        gx = cv2.Sobel(bend, cv2.CV_32F, 1, 0, scale=0.125) * gain + a
        gy = cv2.Sobel(bend, cv2.CV_32F, 0, 1, scale=0.125) * gain + b
        size = np.hypot(gx, gy) + 1e-6
        scale = np.clip(size, lo, hi) / size - 1
        if np.abs(scale).max() < 1e-3:
            break
        bend += _integrate(gx * scale / gain, gy * scale / gain)
    return bend


def flow(form, shape, angle, strength, wood=False):
    """Bend a family of lines without multiplying its angle by absolute position."""
    # Reuse the small, angle-dependent solution while editing tone and
    # spacing. Keep only a few angles so a slider sweep has bounded memory.
    gain = min(1.22, strength / (26 if wood else 18))
    key = (angle, wood, gain)
    if key not in form._flows:
        if len(form._flows) >= 4:
            form._flows.pop(next(iter(form._flows)))
        bend = _solve(form, angle, wood)
        form._flows[key] = _even_pitch(bend, angle, gain) if gain > 0 else bend
    bend = form._flows[key]
    factor = gain * max(shape) / max(bend.shape)
    return cv2.resize(bend * factor, shape[::-1], interpolation=cv2.INTER_CUBIC)


def _solve(form, angle, wood):
    t = np.deg2rad(angle)
    a, b = np.float32(np.sin(t)), np.float32(np.cos(t))
    # Project the structure tensor onto the stripe tangent. Smooth only
    # the change in direction, so the underlying pitch remains bounded.
    turn = form.normal_x * (2*a*b) + form.normal_y * (b*b-a*a)
    weight = (0.56 if wood else 0.34) * (1 - 0.6 * form.face) + 0.22 * form.hair
    bend = _integrate(b * turn * weight, -a * turn * weight)
    # Use the depth gradient as the normal of the anatomical surface.
    # Carved strokes turn across planes, burin strokes arch around them.
    z = form.depth
    if wood:
        bend += 0.51 * z + 1.13 * form.sweep + 2.6 * cv2.Sobel(z, cv2.CV_32F, 1, 0, scale=0.125)
    else:
        bend += 0.49 * z + 1.06 * form.sweep
    return bend


def eye_detail(photo, form):
    """Find dark iris cores near the eyes. Leave weak or occluded eyes alone."""
    result = np.zeros_like(photo.gray)
    if form.points is None:
        return result
    ratio = np.float32(photo.gray.shape[::-1]) / np.float32(form.depth.shape[::-1])
    left, right = form.points[:2] * ratio
    span = np.linalg.norm(right - left)
    radius = span * 0.070
    if radius < 3:
        return result
    h, w = result.shape
    for cx, cy in (left, right):
        x0, y0 = max(0, int(cx - 3*radius)), max(0, int(cy - 2*radius))
        x1, y1 = min(w, int(cx + 3*radius)), min(h, int(cy + 2*radius))
        if min(y1-y0, x1-x0) < 2*radius:
            continue
        patch = photo.gray[y0:y1, x0:x1]
        y, x = np.indices(patch.shape, np.float32)
        x, y = x + x0 - cx, y + y0 - cy
        core = cv2.GaussianBlur(patch, (0, 0), radius * 0.40)
        ring = cv2.GaussianBlur(patch, (0, 0), radius)
        response = (ring - core) * np.exp(-((x/(radius*1.8))**2 + (y/radius)**2))
        i, j = np.unravel_index(response.argmax(), patch.shape)
        if response[i, j] < 0.055:
            continue
        x, y = x - x[i, j], y - y[i, j]
        r = np.hypot(x, y) / radius
        # Only accent existing dark iris pixels. Never cover the catchlight.
        rays = np.cos(25*np.arctan2(y, x) + r*3)
        accent = np.exp(-((r - 0.77)/0.21)**2) * rays
        result[y0:y1, x0:x1] = accent * np.clip((ring + 0.05 - patch)*6, 0, 1)
    return result


def impression(gray, seed, scale, wood):
    """Optional BGR print proof. Use the untouched geometry for vector masters."""
    h, w = gray.shape
    rng = np.random.default_rng(seed)
    paper = (219, 237, 246) if wood else (212, 232, 244)
    ink = (19, 19, 20) if wood else (44, 37, 31)
    output = np.empty((h, w, 3), np.uint8)
    # Use the same physical paper at either print scale. Limit large temporary
    # arrays to a few rows even on 4800 px square proofs.
    fibres = rng.standard_normal((max(2, h//scale), max(2, w//(5*scale))), dtype=np.float32)
    wash = rng.standard_normal((max(2, h//(42*scale)), max(2, w//(58*scale))), dtype=np.float32)
    for start in range(0, h, 128):
        end = min(h, start+128)
        yy = (np.arange(start, end, dtype=np.float32)[:, None]+0.5)/h
        xx = (np.arange(w, dtype=np.float32)[None, :]+0.5)/w
        def texture(grid):
            return cv2.remap(grid, *np.broadcast_arrays(xx*grid.shape[1]-0.5, yy*grid.shape[0]-0.5),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        tooth = texture(fibres) * 3.4 + texture(wash) * 2.1
        value = gray[start:end].astype(np.float32)/255
        if wood:
            # Slight spread at the edge of the printed ink.
            pad = max(0, start-scale)
            block = gray[pad:end+scale]
            spread = cv2.erode(block, np.ones((1+2*scale,)*2, np.uint8))[start-pad:end-pad]
            value = 0.91*value + 0.09*spread/255
        else:
            margin = np.minimum(np.minimum(xx, 1-xx), np.minimum(yy, 1-yy))
            tooth -= 4.0*np.clip((margin-0.02)*900, 0, 1)
            tooth -= 13*np.exp(-((margin-0.02)*800)**2)
        for i in range(3):
            output[start:end, :, i] = np.clip(ink[i] + (paper[i]-ink[i])*value + tooth, 0, 255)
    return output
