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
