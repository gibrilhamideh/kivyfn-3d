"""Check environment orientation, precision and convolution without GL."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from kivyfn.three import EnvironmentMap
from kivyfn.three.assets.environment import _filter
from PIL import Image


class EnvironmentTests(TestCase):
    def setUp(self):
        self.rgb = np.zeros((16, 32, 3), dtype=np.float32)

    def test_reject_invalid_shape_values_and_resolution(self):
        for image in (self.rgb[1:], self.rgb[:, :, 0], self.rgb[:, :, :2]):
            with self.assertRaises(ValueError):
                EnvironmentMap(image)
        for value in (-0.01, np.nan, np.inf, 65505):
            self.rgb[0, 0, 2] = value
            with self.assertRaises(ValueError):
                EnvironmentMap(self.rgb)
        with self.assertRaises(TypeError):
            EnvironmentMap(self.rgb.astype(np.int32))
        for width in (True, -1, 16, 40, 128.0, 1024):
            with self.assertRaises(ValueError):
                EnvironmentMap(self.rgb, resolution=width)

    def test_file_and_srgb_bytes_match_linear_input(self):
        rgba = np.zeros((16, 32, 4), dtype=np.uint8)
        rgba[:8, :, 0] = 128
        rgba[8:, :, 2] = 255
        rgba[:4, :, 3] = 255
        self.rgb[:8, :, 0] = ((128 / 255 + 0.055) / 1.055) ** 2.4
        self.rgb[8:, :, 2] = 1
        expected = EnvironmentMap(self.rgb, resolution=32)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "lighting.png"
            Image.fromarray(rgba).save(path)
            actual = EnvironmentMap.from_source(path, resolution=32)
        self.assertEqual(actual.size, (32, 16))
        self.assertEqual(actual.resolution, 32)
        self.assertEqual(actual._pixels, expected._pixels)
        copy = EnvironmentMap(rgba, resolution=32)
        rgba.fill(0)
        self.assertEqual(copy._pixels, expected._pixels)

    def test_interpolation_extends_edges_without_bleeding(self):
        self.rgb[:, 0] = 2.0
        self.rgb[:, -1, 2] = 0.5
        env = EnvironmentMap(self.rgb, resolution=32)
        width, height = env._atlas_size
        rgba = np.frombuffer(env._pixels, np.uint8).reshape(height, width, 4)
        for i in range(6):
            w, h = (32, 16) if i == 0 else (16, 8)
            x = 0 if i == 0 else (i - 1) % 2 * 18
            y = 0 if i == 0 else 18 + (i - 1) // 2 * 10
            tile = rgba[y : y + h + 2, x : x + w + 2]
            np.testing.assert_array_equal(tile[:, 0], tile[:, -2])
            np.testing.assert_array_equal(tile[:, -1], tile[:, 1])
            np.testing.assert_array_equal(tile[0], tile[1])
            np.testing.assert_array_equal(tile[-1], tile[-2])

    def test_diffuse_convolution_respects_solid_angle(self):
        self.rgb[:8, :, 0] = 1
        self.rgb[8:, :, 1] = 1
        self.rgb[:, :, 2] = 2.5
        filtered = _filter(self.rgb, 1.0)
        # The cosine-weighted visible fraction of the upper hemisphere.
        latitude = np.pi * (np.arange(16) + 0.5) / 16
        expected = (1 + np.cos(latitude)) / 2
        np.testing.assert_allclose(filtered[:, 0, 0], expected, atol=0.005)
        np.testing.assert_allclose(filtered[:, :, :2].sum(2), 1, atol=1e-5)
        np.testing.assert_allclose(filtered[:, :, 2], 2.5, atol=1e-5)

    def test_filtering_across_longitude_and_roughness(self):
        self.rgb[6, 0] = (1, 2, 3)
        sharp = _filter(self.rgb, 0.2)
        blurred = _filter(self.rgb, 0.8)
        shifted = _filter(np.roll(self.rgb, 3, axis=1), 0.8)
        np.testing.assert_allclose(shifted, np.roll(blurred, 3, 1), atol=1e-6)
        self.assertGreater(sharp.max(), blurred.max())
        self.assertGreater(blurred[6, -5, 0], sharp[6, -5, 0])
