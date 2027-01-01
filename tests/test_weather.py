"""Weather blending, wall-clock independence and rain on world surfaces."""

from unittest import TestCase

import numpy as np

from kivyfn.three import (
    Rain3D,
    Terrain3D,
    Weather,
    WeatherController,
    WindZone,
)
from kivyfn.three.math.vector import Vector3

RAIN = Weather(rain=1, mist=0.5, overcast=0.75)
EYE = Vector3(0, 1.5, 0)


class WeatherTests(TestCase):
    def test_interrupt_from_current_conditions_and_reach_exact_target(self):
        controller = WeatherController()
        controller.transition_to(RAIN, 4)
        self.assertEqual(controller.tick(0), Weather())
        start = controller.tick(1)
        self.assertEqual(start.rain, 0.15625)
        self.assertEqual(start.mist, 0.078125)
        self.assertEqual(start.overcast, 0.1171875)
        fog = Weather(mist=1)
        controller.transition_to(fog, duration=2)
        self.assertIs(controller.current, start)
        self.assertEqual(controller.tick(1).rain, start.rain / 2)
        self.assertIs(controller.tick(2), fog)
        self.assertIs(controller.tick(1), fog)
        controller.transition_to(RAIN)
        self.assertIs(controller.current, RAIN)

    def test_reject_bad_values_before_changing_state(self):
        for key in ("mist", "rain", "overcast"):
            for invalid in (1.1, -0.1, np.nan, np.inf):
                with self.assertRaises(ValueError):
                    Weather(**{key: invalid})
        controller = WeatherController(RAIN)
        with self.assertRaises(TypeError):
            controller.transition_to("storm")
        with self.assertRaises(ValueError):
            controller.transition_to(Weather(), -1)
        with self.assertRaises(ValueError):
            controller.tick(-1)
        self.assertIs(controller.target, RAIN)
        self.assertIs(controller.current, RAIN)


class RainTests(TestCase):
    def test_streaks_follow_velocity_and_live_drops_ignore_camera_motion(self):
        rain = Rain3D(rate=60, seed=37)
        wind = WindZone(direction=(0, -1), speed=2)
        rain.tick(1 / 60, RAIN, EYE, wind)
        before = rain.drops.render_data()[0, :3].copy()
        delta = np.array([0.0, -13.5, -4.2])
        np.testing.assert_allclose(rain.drops.effect.streak, delta * 0.017)
        rain.tick(1 / 60, RAIN, Vector3(24, 1, 3), wind)
        moved = rain.drops.render_data().copy()
        np.testing.assert_allclose(
            moved[0, :3], before + delta / 60, atol=1e-6
        )
        self.assertEqual(moved[0, 8], 0)
        self.assertGreater(moved[1, 0], 11)
        rain.tick(1 / 60, RAIN, EYE)
        self.assertEqual(rain.drops.effect.streak[2], 0)
        self.assertEqual(rain.drops.render_data()[0, 2], moved[0, 2])

    def test_roof_stops_drops_and_does_not_generate_ground_spray(self):
        def cover(x, z):
            return np.where(x <= 0, 3, -np.inf)

        rain = Rain3D(cover=cover, seed=77)
        rain.tick(1, RAIN, EYE)
        x, y, z = rain.drops.render_data()[:, :3].T
        self.assertTrue(np.any(x < 0))
        self.assertTrue((y > cover(x, z)).all())
        self.assertGreater(rain.impacts, 0)
        self.assertGreater(rain.splashes.particle_count, 0)
        self.assertTrue((rain.splashes.render_data()[:, 0] > -0.2).all())
        sheltered = Rain3D(cover=lambda x, z: 15.0)
        sheltered.tick(1.1, RAIN, EYE)
        self.assertEqual(sheltered.impacts, 0)
        self.assertEqual(sheltered.drops.particle_count, 0)
        self.assertEqual(sheltered.splashes.particle_count, 0)

    def test_ground_contact_and_bounded_pools_at_the_grid_edge(self):
        heights = np.array([[0.0, 0.4, 0.3], [-0.5, 0, 0.6], [0, 0.1, 0.4]])
        ground = Terrain3D(heights, origin=Vector3(-1, 0, -1))
        rain = Rain3D(
            ground, radius=1.2, seed=21, max_drops=90, max_splashes=7
        )
        rain.tick(0.65, RAIN, EYE)
        rain.splashes.clear()
        rain.tick(1 / 30, RAIN, EYE)
        rows = rain.drops.render_data()
        self.assertLessEqual(len(rows), 90)
        x, y, z = rows[:, :3].T
        self.assertTrue((y > ground.sample_heights(x, z)).all())
        hits = rain.splashes.render_data()
        self.assertGreater(len(hits), 0)
        self.assertLessEqual(len(hits), 7)
        a, b, c = hits[:, :3].T
        np.testing.assert_allclose(b, ground.sample_heights(a, c), atol=1e-6)
        self.assertGreater(rain.impacts, 0)

    def test_restart_and_dry_transition_clear_particles_and_restore_seed(self):
        rain = Rain3D(seed=3, instancing=False)
        rain.tick(1, RAIN, EYE)
        initial = [pool.render_data().copy() for pool in rain.children]
        rain.tick(0, Weather(), EYE)
        self.assertEqual(rain.impacts, 0)
        self.assertFalse(any(pool.particle_count for pool in rain.children))
        rain.clear(reset_seed=True)
        rain.tick(1, RAIN, EYE)
        for pool, rows in zip(rain.children, initial):
            self.assertFalse(pool.instancing)
            self.assertTrue(len(rows))
            np.testing.assert_array_equal(pool.render_data(), rows)
        rain.tick(0, Weather(rain=0.01), EYE)
        self.assertLess(rain.drops.render_data()[:, 8].max(), 0.05)
        self.assertLess(rain.splashes.render_data()[:, 8].max(), 0.05)

    def test_invalid_inputs_and_zero_emission(self):
        with self.assertRaises(ValueError):
            Rain3D(radius=0)
        with self.assertRaises(ValueError):
            Rain3D(rate=-1)
        with self.assertRaises(TypeError):
            Rain3D(cover=1)
        rain = Rain3D(rate=0)
        with self.assertRaises(ValueError):
            rain.tick(-1, RAIN, EYE)
        with self.assertRaises(TypeError):
            rain.tick(1, RAIN, EYE, (1, 2))
        rain.tick(1, RAIN, EYE)
        self.assertEqual(rain.drops.particle_count, 0)
