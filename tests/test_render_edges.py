"""Regression checks for the photo pipeline used by both renderers."""
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engraving_core as core


class PhotoInputTests(unittest.TestCase):
    def test_normalized_float_mattes_and_tones(self):
        photo = np.full((12, 17, 4), 0.75, np.float32)
        photo[:, :, 3] = 0.5
        prepared = core.prepare_photo(photo, 17, isolate=True, auto_exposure=False)
        np.testing.assert_allclose(prepared.gray, 0.75, atol=1 / 255)
        np.testing.assert_allclose(prepared.fg, 0.5, atol=1 / 255)
        white = np.ones((12, 17, 1), np.float32)
        self.assertEqual(core.to_bgr(white).shape, (12, 17, 3))
        self.assertTrue(np.all(core.to_bgr(white) == 255))

    def test_enlarging_a_flat_cutout_keeps_edges_at_the_subject_tone(self):
        image = np.zeros((20, 20, 4), np.uint8)
        image[:, :, :3] = 255  # Hidden color can differ from the subject.
        image[3:15, 3:15] = (180, 180, 180, 255)
        image[8:10, 8:10, 3] = 0
        prepared = core.prepare_photo(image, 100, isolate=True, auto_exposure=False)
        self.assertTrue(np.any((prepared.fg > 0) & (prepared.fg < 1)))
        np.testing.assert_allclose(prepared.gray[prepared.fg > 0] * 255, 180, atol=1)

    def test_sixteen_bit_png_matches_array_input(self):
        # Truncating the low byte before conversion would turn 200 black.
        source = np.full((12, 17, 3), 200, np.uint16)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "scan.png")
            self.assertTrue(cv2.imwrite(path, source))
            np.testing.assert_array_equal(core.load_photo(path), core.to_bgr(source))

    def test_jpeg_orientation_applies_in_one_decode(self):
        source = np.zeros((8, 16, 3), np.uint8)
        source[:, 8:] = 255
        ok, jpeg = cv2.imencode(".jpg", source)
        self.assertTrue(ok)
        # EXIF APP1 with a single orientation tag (6 = rotate clockwise).
        exif = b"Exif\0\0II" + struct.pack("<HIHHHIHI", 42, 8, 1, 0x112, 3, 1, 6, 0) + b"\0\0"
        data = jpeg[:2].tobytes() + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpeg[2:].tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "portrait"
            path.write_bytes(data)
            with patch.object(cv2, "imread", wraps=cv2.imread) as read:
                image = core.load_photo(str(path))
                read.assert_called_once()
        self.assertEqual(image.shape, (16, 8, 3))
        self.assertLess(image[2].mean(), 5)
        self.assertGreater(image[-3].mean(), 250)
        from_bytes = core.decode_photo(
            lambda mode: cv2.imdecode(np.frombuffer(data, np.uint8), mode), data[:2])
        np.testing.assert_array_equal(from_bytes, image)


class ToneTests(unittest.TestCase):
    def test_auto_exposure_centres_narrow_ranges_without_crushing_them(self):
        for start in (10, 195):
            gray = np.tile(np.arange(start, start + 52, dtype=np.uint8), (64, 1))
            result = core.balance_exposure(gray, np.ones_like(gray))
            self.assertAlmostEqual(result.mean(), 119, delta=1)
            self.assertGreater(result.min(), 0)
            self.assertLess(result.max(), 255)
            self.assertTrue(np.all(np.diff(result.astype(int), axis=1) > 0))

    def test_noise_reduction_preserves_hard_edges_and_clean_photos(self):
        clean = np.full((153, 241), 50, np.uint8)
        clean[:, 120:] = 190
        noise = np.random.default_rng(11).normal(0, 12, clean.shape)
        noisy = np.clip(clean + noise, 0, 255).astype(np.uint8)
        for size in (241, 482):
            def prepare(image, denoise=True):
                return core.prepare_photo(image, size, False, False, denoise=denoise).gray
            np.testing.assert_array_equal(prepare(clean), prepare(clean, False))
            filtered = prepare(noisy)
            raw = prepare(noisy, False)
            self.assertLess(filtered[:, :100].std(), raw[:, :100].std() * 0.6)
            edge = 120 * (size // 241)
            self.assertGreater(filtered[:, edge].mean() - filtered[:, edge-1].mean(), 0.25)

    def test_grain_alone_does_not_drive_exposure(self):
        gray = np.random.default_rng(3).normal(156, 24, (240, 240)).astype(np.uint8)
        result = core.prepare_photo(gray, 240, False).gray * 255
        self.assertAlmostEqual(result.mean(), 156, delta=3)
        self.assertLess(result.std(), 10)

    def test_midtones_change_in_order_and_keep_ink_and_paper(self):
        ramp = np.tile(np.arange(256, dtype=np.uint8), (48, 1))
        photo = core.prepare_photo(ramp, 256, False, False)
        photo.smooth = photo.gray.copy()
        for amount in (-1, 0, 1):
            tones = core.recover_tones(photo, 0, 0, amount)
            self.assertEqual(tones.min(), 0)
            self.assertEqual(tones.max(), 1)
            self.assertTrue(np.all(np.diff(tones, axis=1) > 0))
            self.assertAlmostEqual(tones[0, 128], 0.5 + 0.2 * amount, delta=0.003)
