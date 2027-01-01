"""Surface water, bounded contact sampling and ground impact delivery."""

from unittest import TestCase

import numpy as np

from kivyfn.three.assets.rain import Rain3D
from kivyfn.three.math.vector import Vector3
from kivyfn.three.render.weather import Weather
from kivyfn.three.render.wetness import RippleField, WetSurface


class WetSurfaceTests(TestCase):
    def test_direct_impulse_during_rain(self):
        rings = RippleField(capacity=2)
        rings.add([[1, 0, 1]], Vector3.zero())
        rings.impulse(Vector3(3, 0, 2), strength=2)
        self.assertEqual(rings.uniforms()[1], [3, 2, 0, 2])
        with self.assertRaises(ValueError):
            rings.impulse(Vector3.zero(), strength=-1)
        rings.tick(1)
        self.assertEqual(rings.active_count, 0)

    def test_saturation_precedes_pooling_and_clearing_is_gradual(self):
        surface = WetSurface()
        surface.tick(2, 1)
        self.assertEqual((surface.wetness, surface.puddles), (0.5, 0))
        surface.tick(6.5, 1)
        self.assertEqual((surface.wetness, surface.puddles), (1, 0.5))
        surface.tick(100, 1)
        self.assertEqual((surface.wetness, surface.puddles), (1, 1))
        surface.tick(6, 0)
        self.assertAlmostEqual(surface.wetness, 2 / 3)
        self.assertAlmostEqual(surface.puddles, 0.5)
        surface.tick(6, 0)
        self.assertGreater(surface.wetness, 0)
        self.assertEqual(surface.puddles, 0)
        surface.tick(60, 0)
        self.assertEqual((surface.wetness, surface.puddles), (0, 0))

    def test_partial_rain_and_crossing_saturation_are_step_independent(self):
        direct = WetSurface(wet_time=2, fill_time=6)
        split = WetSurface(wet_time=2, fill_time=6)
        for seconds, rain in ((6, 0.85), (3, 0.1), (1, 0), (4, 1)):
            direct.tick(seconds, rain)
            for _ in range(60 * seconds):
                split.tick(1 / 60, rain)
            self.assertAlmostEqual(split.wetness, direct.wetness)
            self.assertAlmostEqual(split.puddles, direct.puddles)

    def test_no_residual_water_at_fixed_step_boundaries(self):
        surface = WetSurface()
        for seconds, rain, expected in ((4, 1, (1, 0)), (9, 1, (1, 1))):
            for _ in range(60 * seconds):
                surface.tick(1 / 60, rain)
            self.assertEqual((surface.wetness, surface.puddles), expected)
        for _ in range(60 * 18):
            surface.tick(1 / 60, 0)
        self.assertEqual((surface.wetness, surface.puddles), (0, 0))

    def test_invalid_inputs_leave_existing_state_intact(self):
        for key in ("wet_time", "dry_time", "fill_time", "drain_time"):
            with self.assertRaises(ValueError):
                WetSurface(**{key: 0})
        surface = WetSurface()
        surface.set_levels(0.3, 0.8)
        for invalid in (np.nan, -1, np.inf, 2):
            with self.assertRaises(ValueError):
                surface.set_levels(1, invalid)
            with self.assertRaises(ValueError):
                surface.tick(1, invalid)
        with self.assertRaises(ValueError):
            surface.tick(-1, 1)
        with self.assertRaises(TypeError):
            surface.tick(1, True)
        self.assertEqual((surface.wetness, surface.puddles), (0.3, 0.8))


class RippleTests(TestCase):
    def test_closest_hit_keeps_its_actual_position_and_age(self):
        field = RippleField(capacity=2, lifetime=1)
        eye = Vector3(2, 5, 4)
        field.add([[8, 0, 2], [3, 0, 4]], eye)
        self.assertEqual(field.active_count, 1)
        self.assertEqual(field.uniforms(), [[3, 4, 0, 1], [0] * 4])
        field.tick(0.125)
        field.add([[5, 0, 3]], eye)
        field.tick(0.125)
        points = np.array([[2, 0, 3]])
        field.add(points, eye)
        points[:] = 0
        field.tick(0.25)
        self.assertEqual(field.impacts, 4)
        self.assertEqual(field.uniforms(), [[3, 4, 0.5, 1], [2, 3, 0.25, 1]])
        field.tick(0.5)
        self.assertEqual(field.active_count, 1)
        self.assertEqual(field.uniforms(), [[2, 3, 0.75, 1], [0] * 4])
        field.clear()
        self.assertEqual(field.impacts, 0)
        self.assertEqual(field.active_count, 0)

    def test_budget_retains_staggered_ages_at_different_rates(self):
        for hz in (30, 60, 120):
            field = RippleField()
            for step in range(hz * 2):
                field.tick(1 / hz)
                field.add([[step, 0, 0]], Vector3.zero())
                self.assertLessEqual(field.active_count, field.capacity)
            self.assertEqual(field.impacts, hz * 2)
            rows = field.uniforms()
            self.assertEqual(len(rows), 8)
            self.assertGreaterEqual(field.active_count, 7)
            self.assertGreater(rows[0][2], 0.5)
            self.assertLess(rows[0][2], field.lifetime)
            self.assertTrue(all(type(v) is float for row in rows for v in row))
            field.tick(60)
            self.assertEqual(field.uniforms(), [[0] * 4] * field.capacity)
            field.add([[1, 2, 3]], Vector3.zero())
            self.assertEqual(field.active_count, 1)

    def test_empty_and_invalid_inputs(self):
        with self.assertRaises(ValueError):
            RippleField(lifetime=np.nan)
        with self.assertRaises(TypeError):
            RippleField(capacity=True)
        with self.assertRaises(ValueError):
            RippleField(capacity=0)
        field = RippleField()
        field.add([], Vector3.zero())
        field.add(np.empty((0, 3)), Vector3.zero())
        for points in ([[1, 2]], [[np.inf, 2, 3]], [[0, np.nan, 0]]):
            with self.assertRaises(ValueError):
                field.add(points, Vector3.zero())
        with self.assertRaises(ValueError):
            field.tick(-1)
        self.assertEqual(field.impacts, 0)
        self.assertEqual(field.active_count, 0)


class ImpactTests(TestCase):
    def test_callback_reports_only_ground_hits_even_when_spray_is_full(self):
        batches = []
        rain = Rain3D(
            1.5,
            cover=lambda x, z: np.where(x < 0, 11, -np.inf),
            on_impact=batches.append,
            max_splashes=1,
            seed=3,
        )
        storm = Weather(rain=1)
        rain.tick(1, storm, Vector3(0, 3, 0))
        self.assertGreater(len(batches), 1)
        self.assertLessEqual(len(batches), 30)
        hits = np.concatenate(batches)
        self.assertEqual(hits.shape, (rain.impacts, 3))
        self.assertGreater(rain.impacts, rain.splashes.max_particles)
        self.assertTrue((hits[:, 0] >= 0).all())
        self.assertTrue((hits[:, 1] == 1.5).all())
        count = len(batches)
        rain.on_impact = None
        rain.tick(0.5, storm, Vector3(0, 3, 0))
        self.assertGreater(rain.impacts, len(hits))
        self.assertEqual(len(batches), count)
        with self.assertRaises(TypeError):
            rain.on_impact = 1
        self.assertIsNone(rain.on_impact)
