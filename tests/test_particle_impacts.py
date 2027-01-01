"""Terrain queries and world-space particle bursts at impact points."""

from unittest import TestCase

import numpy as np

from kivyfn.three import ParticleEffect, ParticleEmitter3D, Terrain3D, WindZone
from kivyfn.three.math.vector import Vector3


class TerrainSamples(TestCase):
    def setUp(self):
        self.ground = Terrain3D(
            [[0, 4, 1], [2, -1, 5]], cell_size=0.5, origin=Vector3(-2, 3, 1)
        )

    def test_broadcast_matches_both_triangle_planes_and_outer_edges(self):
        x = np.linspace(-2, -1, 9)
        z = np.linspace(1, 1.5, 5)
        expected = [[self.ground.sample_height(a, b) for a in x] for b in z]
        values = self.ground.sample_heights(x, z[:, None])
        np.testing.assert_array_equal(values, expected)
        self.assertEqual(values.dtype, np.float64)
        self.assertEqual(self.ground.sample_heights(-1, 1.5), 8)
        self.assertEqual(self.ground.sample_heights([], 1).shape, (0,))

    def test_outside_samples_reject_or_replace_per_point(self):
        sample = self.ground.sample_heights
        x = [-2, -1, -2.1, -1, np.nan, -1.5]
        z = [1, 1.5, 1.2, 2, 1, np.inf]
        with self.assertRaises(ValueError):
            sample(x, z)
        with self.assertRaises(TypeError):
            sample(["-2"], 1)
        with np.errstate(all="raise"):
            values = sample(x, z, outside=np.nan)
        np.testing.assert_array_equal(values[:2], [3, 8])
        self.assertTrue(np.isnan(values[2:]).all())
        np.testing.assert_array_equal(sample(x, z, outside=-1)[2:], -1)


class ImpactBursts(TestCase):
    def test_world_positions_override_emitter_shape_and_translation(self):
        effect = ParticleEffect(speed=2, size=(1, 2))
        pool = ParticleEmitter3D(effect, shape="box", seed=9, max_particles=3)
        pool.set_translation(Vector3(5, 10, 15))
        pool.set_scale(Vector3(1, 2, 1))
        points = np.arange(12).reshape(4, 3)
        self.assertEqual(pool.emit_at(points), 3)
        np.testing.assert_array_equal(pool.render_data()[:, :3], points[:3])
        pool.tick(0.25)
        rows = pool.render_data().copy()
        np.testing.assert_array_equal(rows[:, :3], points[:3] + [0, 1, 0])
        pool.clear(reset_seed=True)
        pool.emit_at(points[:1])
        pool.emit_at(points[1:3])
        pool.tick(0.25)
        np.testing.assert_array_equal(pool.render_data(), rows)

    def test_compaction_keeps_motion_age_and_random_stream(self):
        effect = ParticleEffect(
            speed=(1, 2), size=(0.1, 0.5), spread=20, wind_influence=1
        )
        pool = ParticleEmitter3D(effect, max_particles=5, seed=19)
        reference = ParticleEmitter3D(effect, max_particles=8, seed=19)
        wind = WindZone(direction=(1, 0), speed=2)
        points = np.arange(24).reshape(8, 3)
        for emitter in (pool, reference):
            emitter.emit_at(points[:3])
            emitter.tick(0.5, wind)
            emitter.emit_at(points[3:5])
            emitter.render_data()
        self.assertEqual(pool.discard([True, False, True, True, False]), 3)
        self.assertEqual(len(pool.render_data()), 2)
        for emitter in (pool, reference):
            self.assertEqual(emitter.emit_at(points[5:]), 3)
            emitter.tick(0.25, wind)
        rows = pool.render_data()
        expected = reference.render_data()[[1, 4, 5, 6, 7]]
        np.testing.assert_allclose(rows[rows[:, 0].argsort()], expected)
        pool.tick(0.25)
        self.assertEqual(pool.particle_count, 4)
        self.assertEqual(pool.discard([True] * 4), 4)
        self.assertEqual(pool.particle_count, 0)

    def test_invalid_inputs_leave_live_state_intact(self):
        effect = ParticleEffect()
        local = ParticleEmitter3D(effect, simulation_space="local")
        with self.assertRaises(ValueError):
            local.emit_at([[0, 0, 0]])
        pool = ParticleEmitter3D(effect, max_particles=2)
        pool.emit_at([[1, 2, 3]])
        revision = pool.revision
        for points in ([1, 2, 3], [[1, np.nan, 0]], [[0, 0, 1e50]]):
            with self.assertRaises(ValueError):
                pool.emit_at(points)
        for mask in ([1], [False, False], [[True]]):
            with self.assertRaises(ValueError):
                pool.discard(mask)
        self.assertEqual(pool.discard([False]), 0)
        self.assertEqual(pool.revision, revision)
        np.testing.assert_array_equal(pool.render_data()[:, :3], [[1, 2, 3]])
