"""Numerical regressions for tonal fidelity, edges and print resolution."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engraving_core as core
from woodcut_scratchboard import WoodcutParams as Params, render_woodcut_scratchboard as render


class EngravingQuality(unittest.TestCase):
    def setUp(self):
        row = np.linspace(0, 255, 512).astype(np.uint8)
        self.ramp = np.tile(row, (239, 1))
        self.params = Params(work_dim=512, isolate=False, border_frac=0, speckle_density=0)

    def test_coverage_conserves_hairlines_and_white_gaps(self):
        wave = np.linspace(0, 1, 10001, dtype=np.float32)
        for aa in (0.1, 0.25, 0.5):
            for width in (0, 0.02, 0.2, 0.5, 0.98, 1):
                stripe = core.coverage(wave, width, aa)
                self.assertAlmostEqual(float(stripe.mean()), width, places=4)
                if width in (0, 1):
                    self.assertTrue(np.all(stripe == width))

    def test_tones_progress_through_the_hatch_transitions(self):
        result = render(self.ramp, self.params)
        levels = result.reshape(len(result), 16, -1).mean(axis=(0, 2))
        self.assertTrue((np.diff(levels) > -2).all(), levels)
        self.assertGreater(levels[-1] - levels[0], 180)

    def test_laser_print_keeps_the_tone_of_the_normal_print(self):
        normal = render(self.ramp, self.params)
        ink = render(self.ramp, self.params, laser=core.Laser(long_edge=2, dpi=600))
        self.assertEqual(ink.dtype, bool)
        self.assertEqual(ink.shape, (560, 1200))
        self.assertAlmostEqual(ink.mean(), 1 - normal.mean() / 255, delta=0.03)
        lighter, darker = (render(self.ramp, self.params, laser=core.Laser.toned(2, tone)).mean()
                           for tone in ("lighter", "darker"))
        self.assertLess(lighter + 0.01, ink.mean())
        self.assertLess(ink.mean() + 0.01, darker)
        with self.assertRaisesRegex(ValueError, "raster"):
            render(self.ramp, self.params, vector=True, laser=core.Laser())

    def test_print_recomputes_strokes_at_the_same_design_size(self):
        normal = render(self.ramp, self.params)
        large = render(self.ramp, replace(self.params, print_scale=2))
        self.assertEqual(large.shape, (478, 1024))
        self.assertEqual(large.dtype, np.uint8)
        reduced = cv2.resize(large, normal.shape[::-1], interpolation=cv2.INTER_AREA)
        self.assertLess(cv2.absdiff(normal, reduced).mean(), 5)
        enlarged = cv2.resize(normal, large.shape[::-1], interpolation=cv2.INTER_LINEAR)
        self.assertGreater(cv2.absdiff(enlarged, large).mean(), 4)
        self.assertTrue(np.array_equal(large, render(self.ramp, replace(self.params, print_scale=2))))

    def test_bands_have_no_seams(self):
        shape = (139, 113)
        rng = np.random.default_rng(7)
        field = rng.random(shape, dtype=np.float32)

        def paint(band):
            return band.screen(17, 6.5, band.sample(field), 0.37)

        for scale in (1, 2):
            complete = paint(core.Band(shape, 0, shape[0] * scale, scale))
            expected = (255 * complete + 0.5).astype(np.uint8)
            np.testing.assert_array_equal(core.print_bands(shape, scale, paint), expected)

    def test_low_contrast_recovery_and_opt_out(self):
        gray = 110 + self.ramp // 4
        balanced = render(gray, self.params)
        original = render(gray, replace(self.params, auto_exposure=False))
        def contrast(print_):
            return print_[:, -60:].mean() - print_[:, :60].mean()
        self.assertGreater(contrast(balanced), contrast(original) + 60)
        flat = np.full_like(gray, 110)
        np.testing.assert_array_equal(core.balance_exposure(flat, np.ones_like(flat)), flat)

    def test_alpha_cutout_keeps_holes_and_ignores_hidden_rgb(self):
        cutout = np.full((80, 120, 4), 210, np.uint8)
        cutout[:, :, 3] = 0
        cutout[5:70, 5:80, 3] = 255
        cutout[20:55, 30:60, 3] = 0
        cutout[12, 12, 3] = 128
        photo = core.prepare_photo(cutout, 120, True)
        self.assertEqual(photo.fg[25, 40], 0)
        self.assertAlmostEqual(float(photo.fg[12, 12]), 128 / 255, places=5)
        params = replace(self.params, isolate=True)
        expected = render(cutout, params)
        cutout[cutout[:, :, 3] == 0, :3] = 0
        np.testing.assert_array_equal(render(cutout, params), expected)

    def test_top_crop_keeps_hair(self):
        img = np.full((360, 280, 3), 210, np.uint8)
        cv2.ellipse(img, (140, 80), (87, 135), 0, 0, 360, (42, 42, 42), -1)
        fg = core.estimate_foreground_mask(img)
        self.assertGreater(fg[1, 140], 0.9)
        self.assertLess(fg[1, 12], 0.1)

    def test_failed_segmentation_preserves_full_photo(self):
        tiny = np.full((6, 12, 3), 113, np.uint8)
        self.assertTrue(np.all(core.estimate_foreground_mask(tiny) == 1))

    def test_invalid_settings_are_rejected(self):
        for key, value in (("line_period", 0), ("line_period", float("inf")),
                           ("work_dim", 0), ("print_scale", 3), ("print_scale", 1.5),
                           ("primary_angle", float("nan")), ("detail", -0.1),
                           ("texture", 2.1), ("speckle_density", -0.1), ("border_frac", -0.1)):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                render(self.ramp, replace(self.params, **{key: value}))

    def test_zero_border_and_speckle_leave_no_edge_or_faint_cuts(self):
        self.assertFalse(render(np.zeros_like(self.ramp), self.params).any())

    def test_solid_paper_preserves_highlights_at_high_white_point(self):
        result = render(np.full_like(self.ramp, 255), replace(self.params, white_clip=0.95))
        self.assertTrue(np.all(result == 255))

    def test_paper_tooth_preserves_inked_features(self):
        cutout = np.zeros((160, 256, 4), np.uint8)
        cutout[:, 64:192, 3] = 255
        params = replace(self.params, work_dim=256, isolate=True, speckle_density=0.1)
        print_ = render(cutout, params)
        self.assertGreater(print_[:, :60].mean(), 5)
        self.assertEqual(print_[:, 72:184].max(), 0)

    def test_gouges_have_tips_and_variable_pressure(self):
        from woodcut_scratchboard import _gouge
        run = np.linspace(0, 240, 1000, dtype=np.float32)
        phase = np.full_like(run, 5)
        _, thin = _gouge(phase, run, 10, np.full_like(run, 0.25))
        self.assertGreater((thin == 0).mean(), 0.1)
        self.assertGreater(thin.max(), 0.28)
        self.assertGreater(np.unique(thin).size, 80)

    def test_classic_and_carved_and_clean_vector(self):
        old = render(self.ramp, replace(self.params, carved=False, primary_angle=-10))
        new = render(self.ramp, self.params)
        self.assertGreater(cv2.absdiff(old, new).mean(), 25)
        self.assertEqual(render(self.ramp, self.params, vector=True),
                         render(self.ramp, replace(self.params, paper=True), vector=True))
