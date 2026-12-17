"""Common regressions for portrait masks, local screens and vector geometry."""
from pathlib import Path
import sys
import unittest
from xml.etree import ElementTree

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engraving_core as core
from engraving_svg import _outlines, _trace, export_svg


class PortraitTest(unittest.TestCase):
    def test_pale_shirt_on_a_uniform_wall(self):
        photo = np.full((500, 360, 3), 238, np.uint8)
        cv2.ellipse(photo, (180, 466), (172, 167), 0, 0, 360, (236, 236, 236), -1)
        cv2.ellipse(photo, (180, 183), (82, 121), 0, 0, 360, (148, 181, 214), -1)
        fg = core.estimate_foreground_mask(photo)
        self.assertGreater(fg[445, 99], 0.9)
        self.assertGreater(fg[445, 261], 0.9)
        self.assertLess(fg[132, 13], 0.1)

    def test_centroid_uses_pixel_centres_and_keeps_margin(self):
        matte = np.zeros((32, 100), np.float32)
        self.assertEqual(core.subject_center(matte), 50)
        matte[:, 53] = 1
        self.assertEqual(core.subject_center(matte), 53.5)
        matte[:, :10] = 1
        self.assertAlmostEqual(core.subject_center(matte), 45)
        self.assertAlmostEqual(core.subject_center(matte[:, ::-1]), 55)


class RegionalScreenTest(unittest.TestCase):
    def test_rotation_spacing_opacity_and_protection(self):
        shape = (149, 90)
        black = np.zeros(shape, np.uint8)
        hair = black.copy()
        hair[:, 20:60] = 255
        hair[:, 60:] = 128
        skin = black.copy()
        skin[125:] = 255
        masks = {"hair": core.Region(hair, 45, 1.5), "skin": core.Region(skin, 0, 1)}

        def screen(band, background=False):
            return band.screen(15, 8, 0, 0.4, background=background)

        plain = core.Band(shape, 0, shape[0], 1)
        original = screen(plain)
        rotated = plain.screen(60, 12, 0, 0.4)
        selected = core.Band(shape, 0, shape[0], 1, core.prepare_regions(masks, shape))
        expected = original.copy()
        expected[:125, 20:60] = rotated[:125, 20:60]
        expected[:125, 60:] = (rotated[:125, 60:] * 128 + original[:125, 60:] * 127) / 255
        np.testing.assert_allclose(screen(selected), expected, atol=1e-6)
        np.testing.assert_array_equal(screen(selected, background=True), original)
        np.testing.assert_array_equal(core.print_bands(shape, 1, screen, regions=masks),
                                      (screen(selected) * 255 + 0.5).astype(np.uint8))

    def test_invalid_masks(self):
        for mask in (core.Region(np.ones((3, 4), np.uint8), 0, 0),
                     core.Region(np.ones((3, 4), np.uint8), float("nan"), 1),
                     core.Region(np.ones((3, 4, 3), np.uint8), 20, 1)):
            with self.assertRaises(ValueError):
                core.prepare_regions({"hair": mask}, (3, 4))


class VectorTest(unittest.TestCase):
    def test_paper_block_and_hole_crossing_multiple_strips(self):
        pixels = np.ones((400, 120), np.float32)

        def path():
            svg = export_svg((200, 60), lambda start, stop, scale: pixels[start:stop])
            return ElementTree.fromstring(svg).find("{*}path").get("d")

        self.assertEqual(path(), "")
        pixels[:] = 0
        self.assertEqual(path().count("Z"), 1)
        pixels[50:350, 38:72] = 1
        self.assertEqual(path().count("Z"), 2)

    def test_saddles_and_subpixel_interpolation(self):
        for ink, paper, expected in [(0.25, 1, 2), (0, 0.75, 1)]:
            field = np.array([[ink, paper], [paper, ink]], np.float32)
            for grid in [field, field[:, ::-1]]:
                points, links = _trace((2, 2), lambda *_: grid, 1)
                self.assertEqual(len(list(_outlines(points, links))), expected)
                self.assertTrue(np.any(np.isclose(points, 0.5 + 1/3)))

    def test_width_changes_outline_and_print_scale_has_no_effect(self):
        shape = (160, 60)

        def svg(scale, width):
            def paint(band):
                return 1 - band.screen(0, 8, 0, width)
            return core.print_bands(shape, scale, paint, vector=True)

        thin = svg(1, 0.25)
        self.assertEqual(thin, svg(2, 0.25))
        self.assertNotEqual(thin, svg(1, 0.65))
        self.assertEqual(thin.count(b"Z"), 20)
        self.assertNotIn(b"image", thin)


class WorkerTest(unittest.TestCase):
    def test_previews_never_compress_or_replace_a_download(self):
        import re
        import runpy
        from unittest.mock import Mock, patch

        web = Path(__file__).resolve().parents[1] / "web"
        config = (web / "config.js").read_text()

        def key(name):
            return re.search(rf'{name}: "([^"]+)"', config).group(1)

        bridge = runpy.run_path(str(web / "engine.py"), init_globals={
            "MODULE": key("pyModule"), "PARAMS": key("pyParams"), "RENDER": key("pyRender")})
        params, regions = Mock(), Mock()
        params.to_py.return_value = dict(work_dim=256, print_scale=2, isolate=False)
        regions.to_py.return_value = {}
        bridge["set_source"](np.full((128, 256, 3), 128, np.uint8))
        with patch.object(cv2, "imencode", wraps=cv2.imencode) as encode:
            result = bridge["render"](params, regions, False)
            self.assertEqual(result.shape, (256, 512))
            draft = bridge["render"](params, regions, True)
            self.assertEqual(draft.shape, (64, 128))
            with self.assertRaises(ValueError):
                bridge["encode"]("png")
            result = bridge["render"](params, regions, False)
            self.assertTrue(bridge["encode"]("svg").tobytes().startswith(b"<svg"))
            encode.assert_not_called()
            png = bridge["encode"]("png")
            encode.assert_called_once()
            np.testing.assert_array_equal(cv2.imdecode(png, cv2.IMREAD_UNCHANGED), result)


class GuidanceTest(unittest.TestCase):
    def test_five_points_and_structure_fallback(self):
        from engraving_form import flow
        from unittest.mock import patch

        photo = core.prepare_photo(core.load_photo(str(Path(__file__).resolve().parents[1]
                                                       / "examples" / "obama.jpg")), 512, False)
        with patch("engraving_form.landmarks", side_effect=AssertionError("detector called")):
            fallback = photo.form(False)
            self.assertIsNone(fallback.points)
            self.assertFalse(fallback.eyes.any())
        guided = photo.form()
        self.assertEqual(guided.points.shape, (5, 2))
        self.assertIs(guided, photo.form())
        self.assertGreater(guided.eyes.max(), 0.9)
        curved = flow(guided, photo.gray.shape, 18, 22, True)
        self.assertTrue(np.isfinite(curved).all())
        self.assertGreater(np.std(curved - flow(fallback, photo.gray.shape, 18, 22, True)), 2)
        self.assertFalse(flow(guided, photo.gray.shape, 18, 0).any())

    def test_paper_is_deterministic_and_tinted(self):
        from engraving_form import impression
        ramp = np.tile(np.arange(256, dtype=np.uint8), (333, 1))
        for wood in (False, True):
            proof = impression(ramp, 87, 1, wood)
            self.assertEqual(proof.shape, (333, 256, 3))
            self.assertLess(proof[:, 0].mean(), 50)
            self.assertGreater(proof[:, -1, 2].mean(), proof[:, -1, 0].mean())
            np.testing.assert_array_equal(proof, impression(ramp, 87, 1, wood))


class WebBuildTest(unittest.TestCase):
    def test_interrupted_download_can_be_retried(self):
        import io
        import tempfile
        from unittest.mock import patch
        from web import build

        def response(data):
            stream = io.BytesIO(data)
            stream.headers = {"Content-Length": "5"}
            return stream

        with tempfile.TemporaryDirectory() as tmp, patch.object(build, "CACHE", Path(tmp)):
            with patch.object(build.urllib.request, "urlopen",
                              side_effect=[response(b"sho"), response(b"whole")]):
                with self.assertRaisesRegex(OSError, "Incomplete download"):
                    build.fetch("runtime")
                self.assertEqual(list(Path(tmp).iterdir()), [])
                self.assertEqual(build.fetch("runtime").read_bytes(), b"whole")

    def test_failed_rebuild_preserves_previous_site(self):
        import tempfile
        from unittest.mock import patch
        from web import build

        with tempfile.TemporaryDirectory() as tmp, patch.object(build, "SITE", Path(tmp) / "site"):
            build.SITE.mkdir()
            index = build.SITE / "index.html"
            index.write_text("working release")
            with patch.object(build, "fetch", side_effect=OSError("CDN unavailable")):
                with self.assertRaisesRegex(OSError, "CDN unavailable"):
                    build.main()
            self.assertEqual(index.read_text(), "working release")
