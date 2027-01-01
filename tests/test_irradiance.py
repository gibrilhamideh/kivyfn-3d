"""CPU coverage for the probe grid and its diffuse patch integration."""

from dataclasses import FrozenInstanceError
from unittest import TestCase

import numpy as np
from kivyfn.three.assets.irradiance import IrradianceVolume


def unpack(volume):
    x, y, z = volume.resolution
    pixels = np.frombuffer(volume._pixels, np.uint8)
    atlas = pixels.reshape(y, z, 6, x, 4)
    return atlas.swapaxes(2, 3)[..., :3] * (volume._peak / 255)


class IrradianceTests(TestCase):
    def setUp(self):
        self.bounds = dict(minimum=[0, 0, 0], maximum=[1, 2, 3])
        self.source = dict(
            positions=[[0, -1, 0]],
            normals=[[0, 3, 0]],
            radiance=[[2, 1, 0]],
            areas=[np.pi],
            resolution=(2, 3, 4),
            **self.bounds,
        )

    def test_atlas_layout_and_immutable_snapshot(self):
        rgb = np.zeros((3, 4, 2, 6, 3))
        rgb[1, 3, 1, 4] = (0.125, 0.25, 0.5)
        volume = IrradianceVolume(rgb, **self.bounds)
        rgb.fill(0)
        self.bounds["maximum"][0] = 9
        self.assertEqual(volume.maximum, (1, 2, 3))
        self.assertEqual(volume.resolution, (2, 3, 4))
        self.assertEqual(volume._atlas_size, (12, 12))
        self.assertEqual(volume._peak, 0.5)
        pixels = np.frombuffer(volume._pixels, np.uint8).reshape(12, 12, 4)
        np.testing.assert_array_equal(pixels[7, 9], [64, 128, 255, 255])
        self.assertEqual(np.count_nonzero(pixels[..., :3]), 3)
        self.assertTrue(np.all(pixels[..., 3] == 255))
        with self.assertRaises(FrozenInstanceError):
            volume.maximum = (9, 9, 9)

    def test_cosines_and_distance_falloff(self):
        volume = IrradianceVolume.bake(**self.source)
        light = unpack(volume)
        self.assertEqual(light.shape, (3, 4, 2, 6, 3))
        self.assertEqual(np.count_nonzero(light[0, 0, 0]), 2)
        expected = [[1, 0.5, 0], [0.4, 0.2, 0], [0.2, 0.1, 0]]
        np.testing.assert_allclose(light[:, 0, 0, 3], expected, atol=0.002)
        # The probe at (1, 0, 0) receives equal -X and -Y contributions.
        for face in (1, 3):
            value = light[0, 0, 1, face]
            np.testing.assert_allclose(value, [1 / 3, 1 / 6, 0], atol=0.002)
        self.assertTrue(np.all(light[..., ::2, :] == 0))

    def test_back_faces_and_coincident_points(self):
        for center in ([0, -1, 0], [0, 0, 0]):
            self.source.update(positions=[center], normals=[[0, -1, 0]])
            with np.errstate(all="raise"):
                volume = IrradianceVolume.bake(**self.source)
            self.assertEqual(volume._peak, 1)
            self.assertFalse(unpack(volume).any())

    def test_near_field_and_patch_chunks(self):
        self.source.update(positions=[[0, -1e-6, 0]])
        single = IrradianceVolume.bake(**self.source)
        self.assertLessEqual(single._peak, 2)
        self.assertAlmostEqual(single._peak, 2)
        # Put the only two lit patches on opposite sides of a block edge.
        for key in ("positions", "normals", "areas", "radiance"):
            self.source[key] = np.repeat(self.source[key], 1025, axis=0)
        self.source["radiance"][1:-1] = 0
        both = IrradianceVolume.bake(**self.source)
        self.assertAlmostEqual(both._peak, 2 * single._peak)
        self.assertEqual(both._pixels, single._pixels)

    def test_grid_validation(self):
        for shape in ((2, 2, 2, 6), (2, 2, 2, 5, 3), (2, 1, 2, 6, 3)):
            with self.assertRaises(ValueError):
                IrradianceVolume(np.zeros(shape), **self.bounds)
        rgb = np.zeros((2, 2, 2, 6, 3))
        for value in (np.nan, np.inf, -1, 65505):
            rgb[0, 0, 0, 0, 0] = value
            with self.assertRaises(ValueError):
                IrradianceVolume(rgb, **self.bounds)

    def test_patch_and_bounds_validation(self):
        invalid = (
            ("minimum", [0, 2, 0]),
            ("maximum", [1, 2]),
            ("resolution", (2, 2, 2.0)),
            ("resolution", (1, 2, 2)),
            ("resolution", (1024, 1024, 2)),
            ("positions", []),
            ("positions", [[0, 0, np.inf]]),
            ("normals", [[0, 0, 0]]),
            ("normals", [[1, 1]]),
            ("radiance", [[-0.1, 1, 0]]),
            ("areas", [1, 1]),
            ("areas", [0]),
        )
        for key, value in invalid:
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError):
                    IrradianceVolume.bake(**{**self.source, key: value})
