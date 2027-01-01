"""Water fields agree with terrain triangles, currents and mesh boundaries."""

from unittest import TestCase

import numpy as np

from kivyfn.three import Terrain3D, WaterBody, WaterState, WaterSurface
from kivyfn.three.math.vector import Vector3


class WaterBodyTests(TestCase):
    def test_bake_in_world_space_and_sample_both_triangles(self):
        grid = Terrain3D(
            [[1, 2, 3], [0, 3, 0]], origin=Vector3(4, 2, 3), cell_size=0.5
        )
        body = WaterBody.from_terrain(
            grid, level=6, bounds=(4, 3, 5, 3.5), flow=lambda x, z: (z, -x)
        )
        for x, z in ((4, 3), (4.1, 3.25), (4.4, 3.4), (5, 3.5)):
            sample = body.sample(x, z)
            self.assertEqual(sample.level, 6)
            expected = 6 - grid.sample_height(x, z)
            self.assertAlmostEqual(sample.depth, expected, places=6)
            np.testing.assert_allclose(tuple(sample.flow), (z, 0, -x))
        self.assertIsNone(body.sample(5.001, 3))
        self.assertIsNone(body.sample(4, 2.99))

    def test_mask_and_dry_shore(self):
        ground = Terrain3D([[0, 0, 0], [0, 1, 2]])
        body = WaterBody.from_terrain(
            ground, level=1, bounds=(0, 0, 2, 1), mask=lambda x, z: x > 0
        )
        self.assertIsNone(body.sample(0, 0))
        self.assertIsNone(body.sample(1, 1))
        self.assertIsNone(body.sample(2, 1))
        self.assertEqual(body.sample(1, 0).depth, 1)
        with self.assertRaises(ValueError):
            WaterBody.from_terrain(ground, level=1, bounds=(0, 0, 1.5, 1))

    def test_texture_channel_ranges_and_snapshot(self):
        d = np.array([[-5, 0], [1, 20]], dtype=float)
        body = WaterBody(d, flow=np.full((2, 2, 2), [1, -1]))
        d.fill(0)
        pixels = body.texture_pixels()
        self.assertEqual(pixels.dtype, np.uint8)
        self.assertEqual(tuple(pixels[0, 0]), (0, 255, 1, 0))
        self.assertEqual(tuple(pixels[0, 1]), (128, 255, 1, 0))
        self.assertEqual(tuple(pixels[1, 0]), (176, 255, 1, 16))
        self.assertEqual(tuple(pixels[1, 1]), (255, 255, 1, 255))
        with self.assertRaises(ValueError):
            body.depths[1, 1] = 0

    def test_compact_mesh_includes_last_partial_cell(self):
        d = np.zeros((4, 6))
        d[-1, -1] = 1
        xyz, faces = WaterBody(d, level=4).surface_grid()
        self.assertEqual(xyz.shape, (4, 3))
        self.assertEqual(len(faces), 6)
        self.assertEqual(tuple(xyz[-1]), (5, 4, 3))
        self.assertEqual(set(faces), set(range(4)))
        self.assertFalse(WaterBody(-d).surface_grid()[1].size)

    def test_invalid_input_and_timing(self):
        data = np.ones((3, 2))
        with self.assertRaises(ValueError):
            WaterBody(data, spacing=0)
        with self.assertRaises(ValueError):
            WaterBody(data, flow=data)
        with self.assertRaises(ValueError):
            WaterBody([[0, 1], [0, np.nan]])
        body = WaterBody(data)
        with self.assertRaises(ValueError):
            WaterSurface(body, waves=-1)
        with self.assertRaises(ValueError):
            body.surface_grid(stride=0)
        state = WaterState()
        state.ripples.impulse(Vector3.zero())
        self.assertEqual(state.ripples.active_count, 1)
        state.tick(1.5)
        self.assertEqual(state.ripples.active_count, 0)
        with self.assertRaises(ValueError):
            state.tick(-1)

    def test_rain_cells_stay_fixed_in_world_space(self):
        state = WaterState()
        rain = state.rain
        center = Vector3.zero()
        rain.add([[0.25, 0, -0.25], [-15.9, 0, 0]], center)
        self.assertEqual(rain.active_count, 2)
        state.tick(rain.lifetime / 2)
        rain.add([[0.5, 0, -0.1], [16.5, 0, 0]], Vector3(1.5, 0, -0.5))
        # One old contact scrolled out. The first one is still halfway
        # through its cycle despite a newer drop landing in that cell.
        self.assertEqual(rain.active_count, 2)
        self.assertEqual(rain.impacts, 4)
        tex = rain.texture_pixels()
        self.assertEqual(tuple(tex[16, 15, :3]), (64, 191, 128))
        self.assertEqual(tuple(tex[17, 31, :3]), (128, 0, 0))
        state.tick(rain.lifetime / 2)
        self.assertEqual(rain.active_count, 1)
        rain.add([[0, 0, 0]], Vector3(-200, 0, 110))
        self.assertFalse(rain.active_count)
        rain.clear()
        self.assertEqual(rain.impacts, 0)

    def test_downpour_cannot_evict_wakes_or_exceed_spatial_budget(self):
        state = WaterState()
        state.ripples.impulse(Vector3.zero())
        rain = state.rain
        points = np.indices((rain.size, rain.size)).reshape(2, -1).T
        points = np.insert(points - rain.size // 2, 1, 0, axis=1)
        rain.add(points.repeat(2, axis=0), Vector3.zero())
        self.assertEqual(rain.active_count, rain.size**2)
        self.assertEqual(rain.impacts, 2 * rain.size**2)
        state.tick(0.65)
        self.assertEqual(rain.active_count, 0)
        self.assertEqual(state.ripples.active_count, 1)
        with self.assertRaises(ValueError):
            rain.add([[1, 2]], Vector3.zero())
        with self.assertRaises(ValueError):
            rain.add([[1, np.nan, 2]], Vector3.zero())
