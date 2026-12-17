"""Smoke tests: python -m unittest discover -s tests"""
import os
import sys
import unittest

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import woodcut_scratchboard as wc  # noqa: E402


def synthetic_portrait(h=480, w=360):
    img = np.full((h, w, 3), 150, np.uint8)
    cv2.ellipse(img, (w // 2, int(h * 0.38)), (int(w * 0.22), int(h * 0.20)), 0, 0, 360, (200, 190, 185), -1)
    cv2.ellipse(img, (w // 2, h), (int(w * 0.42), int(h * 0.35)), 0, 0, 360, (40, 40, 45), -1)
    cv2.circle(img, (int(w * 0.43), int(h * 0.36)), 6, (20, 20, 20), -1)
    cv2.circle(img, (int(w * 0.57), int(h * 0.36)), 6, (20, 20, 20), -1)
    return img


class WoodcutSmokeTest(unittest.TestCase):
    def setUp(self):
        self.params = wc.WoodcutParams(work_dim=400)
        self.img = synthetic_portrait()

    def test_output_shape_and_range(self):
        out = wc.render_woodcut_scratchboard(self.img, self.params)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(max(out.shape), 400)
        self.assertEqual(out.ndim, 2)
        # Corners sit in the white hand-cut frame; the centre-top is black block.
        self.assertEqual(int(out[0, 0]), 255)
        self.assertLess(int(np.median(out[20:40, 150:250])), 64)
        # Both carved white and solid black are present.
        self.assertGreater((out > 200).mean(), 0.1)
        self.assertGreater((out < 55).mean(), 0.2)

    def test_deterministic(self):
        a = wc.render_woodcut_scratchboard(self.img, self.params)
        b = wc.render_woodcut_scratchboard(self.img, self.params)
        self.assertTrue(np.array_equal(a, b))

    def test_grayscale_input(self):
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        out = wc.render_woodcut_scratchboard(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), self.params)
        self.assertEqual(max(out.shape), 400)

    def test_mask_range(self):
        fg = wc.estimate_foreground_mask(self.img)
        self.assertEqual(fg.shape, self.img.shape[:2])
        self.assertGreaterEqual(fg.min(), 0.0)
        self.assertLessEqual(fg.max(), 1.0)


if __name__ == "__main__":
    unittest.main()
