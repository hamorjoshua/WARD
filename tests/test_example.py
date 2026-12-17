"""Regression test on the reference portrait in examples/obama.jpg.

Run with: python -m unittest discover -s tests
"""
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import woodcut_scratchboard as wc  # noqa: E402

EXAMPLE = os.path.join(ROOT, "examples", "obama.jpg")


class ReferencePortraitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = wc.resize_to_work_dim(wc.load_bgr(EXAMPLE), 800)
        cls.fg = wc.estimate_foreground_mask(cls.img)

    def at(self, fx, fy):
        h, w = self.fg.shape
        return float(self.fg[int(fy * h), int(fx * w)])

    def test_backdrop_is_background(self):
        for fx, fy in [(0.03, 0.03), (0.97, 0.03), (0.06, 0.35), (0.94, 0.35), (0.05, 0.60)]:
            self.assertLess(self.at(fx, fy), 0.2, f"backdrop at ({fx}, {fy})")

    def test_face_shirt_and_suit_are_foreground(self):
        # The dark suit runs off the frame edges; it must stay in the figure
        # so it gets carved instead of merging into the black block.
        for fx, fy in [(0.50, 0.40), (0.50, 0.70), (0.40, 0.88),
                       (0.05, 0.92), (0.95, 0.92), (0.15, 0.98), (0.85, 0.98)]:
            self.assertGreater(self.at(fx, fy), 0.8, f"figure at ({fx}, {fy})")

    def test_render(self):
        out = wc.render_woodcut_scratchboard(self.img, wc.WoodcutParams(work_dim=800))
        h, w = out.shape
        self.assertEqual(max(h, w), 800)
        self.assertEqual(int(out[0, 0]), 255)            # white frame
        # Backdrop beside the head is solid black block (allowing pinholes).
        patch = out[int(0.25 * h):int(0.45 * h), int(0.06 * w):int(0.12 * w)]
        self.assertGreater((patch < 55).mean(), 0.9)
        # The suit is carved: white gouges appear in the lower corners.
        suit = out[int(0.85 * h):int(0.95 * h), int(0.06 * w):int(0.20 * w)]
        self.assertGreater((suit > 200).mean(), 0.05)
        # Lit forehead is mostly carved white.
        brow = out[int(0.22 * h):int(0.30 * h), int(0.40 * w):int(0.60 * w)]
        self.assertGreater((brow > 128).mean(), 0.45)


if __name__ == "__main__":
    unittest.main()
