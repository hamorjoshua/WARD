#!/usr/bin/env python3
"""Regenerate web/icons/ by running this repository's own pipeline on a
synthetic, side-lit sphere. Deterministic; run after changing the pipeline's
look:  python web/make_icons.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
sys.path.insert(0, str(ROOT))


def lit_sphere(size: int, radius_frac: float, backdrop: float) -> np.ndarray:
    """A sphere lit from the upper left, with a soft rim light, as BGR."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c, r = size / 2.0, radius_frac * size
    nx, ny = (xx - c) / r, (yy - c) / r
    d2 = nx ** 2 + ny ** 2
    nz = np.sqrt(np.clip(1.0 - d2, 0.0, 1.0))
    light = np.array([-0.55, -0.6, 0.58], np.float32)
    light /= np.linalg.norm(light)
    lambert = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0.0, 1.0)
    rim = np.clip(1.0 - nz, 0.0, 1.0) ** 4 * 0.35
    tone = 0.06 + 0.9 * lambert ** 0.9 + rim
    inside = np.clip((1.0 - np.sqrt(d2)) * r + 0.5, 0.0, 1.0)
    img = tone * inside + backdrop * (1.0 - inside)
    return cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def render(src: np.ndarray, work_dim: int) -> np.ndarray:
    if (ROOT / "copperplate_engraving.py").exists():
        import copperplate_engraving as ce
        p = ce.EngravingParams(work_dim=work_dim, line_period=9.0, warp_strength=40.0,
                               vignette=False, burin_noise=0.6)
        return ce.engrave_portrait(src, p)
    import woodcut_scratchboard as wc
    p = wc.WoodcutParams(work_dim=work_dim, line_period=12.0, warp_strength=40.0,
                         speckle_density=0.0008, border_frac=0.05)
    return wc.render_woodcut_scratchboard(src, p)


def main() -> None:
    out_dir = WEB / "icons"
    out_dir.mkdir(exist_ok=True)
    work = 576
    full = render(lit_sphere(work, 0.36, 0.5), work)
    # Maskable icons must keep their subject inside the central 80 % circle.
    maskable = render(lit_sphere(work, 0.27, 0.5), work)

    def save(img: np.ndarray, size: int, name: str) -> None:
        res = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / name), res, [cv2.IMWRITE_PNG_COMPRESSION, 9])

    save(full, 512, "icon-512.png")
    save(full, 192, "icon-192.png")
    save(full, 180, "apple-touch-icon.png")
    save(maskable, 512, "icon-maskable-512.png")
    print(f"wrote icons to {out_dir}")


if __name__ == "__main__":
    main()
