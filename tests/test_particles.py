"""CPU particle pool, birth transforms and lifetime curves."""

import unittest
from math import pi
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from kivyfn.three import Node3D, ParticleEffect, ParticleEmitter3D, WindZone
from kivyfn.three.math.vector import Vector3


class ParticleTests(unittest.TestCase):
    def test_bursts_reuse_slots_and_controls_have_distinct_semantics(self):
        effect = ParticleEffect(rate=4, lifetime=1)
        emitter = ParticleEmitter3D(effect, max_particles=3)
        storage = emitter.buffer_bytes
        self.assertEqual(emitter.emit(2), 2)
        emitter.tick(0.25)
        self.assertEqual(emitter.particle_count, 2)
        emitter.play()
        emitter.tick(0.25)
        self.assertEqual(emitter.emit(1), 0)
        old = emitter.render_data()
        self.assertEqual(old.shape, (3, 9))
        self.assertEqual(old.dtype, np.float32)
        self.assertTrue(old.flags.c_contiguous)
        np.testing.assert_allclose(old[:, 1], [0.5, 0.5, 0])
        emitter.pause()
        emitter.tick(10)
        self.assertTrue(emitter.paused)
        np.testing.assert_allclose(emitter.render_data()[:, 1], [0.5, 0.5, 0])
        emitter.stop()
        emitter.tick(0.5)
        self.assertIs(type(emitter.particle_count), int)
        self.assertEqual(emitter.particle_count, 1)
        self.assertAlmostEqual(emitter.render_data()[0, 1], 0.5)
        self.assertEqual(emitter.emit(10), 2)
        emitter.tick(1)
        self.assertEqual(emitter.particle_count, 0)
        emitter.play()
        emitter.tick(0.6)
        emitter.clear()
        self.assertTrue(emitter.playing)
        emitter.tick(0.2)
        self.assertEqual(emitter.particle_count, 0)
        emitter.tick(0.05)
        self.assertTrue(np.shares_memory(old, emitter.render_data()))
        self.assertEqual(emitter.buffer_bytes, storage)

    def test_seeded_bursts_and_continuous_emission(self):
        effect = ParticleEffect(
            lifetime=(2, 4),
            speed=(1, 2),
            spread=15,
            rate=6,
            rotation=(-35, 35),
            size=(0.1, 0.4),
            gravity=(0, -1, 0),
            wind_influence=0.5,
        )
        wind = WindZone(direction=(0, 1), speed=2)
        a = ParticleEmitter3D(effect, shape="box", seed=7)
        b = ParticleEmitter3D(effect, shape="box", seed=7)
        a.play()
        b.play()
        a.tick(1, wind)
        for _ in range(60):
            b.tick(1 / 60, wind)
        self.assertEqual(a.particle_count, 6)
        np.testing.assert_allclose(a.render_data(), b.render_data(), atol=1e-6)
        a.clear(reset_seed=True)
        a.emit(6)
        first = a.render_data().copy()
        self.assertTrue(np.all(abs(first[:, :3]) <= 0.5))
        a.clear()
        a.emit(6)
        self.assertFalse(np.array_equal(first, a.render_data()))
        a.clear(reset_seed=True)
        a.emit(4)
        a.emit(2)
        np.testing.assert_array_equal(first, a.render_data())

    def test_curve_integral_gravity_and_wind(self):
        effect = ParticleEffect(
            lifetime=4,
            rate=0,
            speed=2,
            size=3,
            rotation=90,
            color=(0.5, 1, 1, 0.8),
            gravity=(0, -2, 0),
            wind_influence=2,
            speed_over_lifetime=[(0, 1), (0.25, 2), (0.5, 1)],
            size_over_lifetime=[(0, 1), (1, 0)],
            rotation_over_lifetime=[(0, 0), (1, 180)],
            color_over_lifetime=[(0, (1, 1, 1)), (1, (1, 0, 0))],
        )
        emitter = ParticleEmitter3D(effect)
        emitter.emit(1)
        wind = WindZone(direction=(3, 4), strength=0.5, speed=5)
        emitter.tick(2, wind)
        # Launch gives 6 m rise. Gravity removes 4 m. Drift covers 10 m.
        row = [6, 2, 8, 1.5, pi, 0.5, 0.5, 0.5, 0.8]
        np.testing.assert_allclose(emitter.render_data()[0], row)
        effect.opacity_over_lifetime = [(0, 0), (1, 1)]
        self.assertAlmostEqual(emitter.render_data()[0, 8], 0.4)
        emitter.tick(1)
        np.testing.assert_allclose(emitter.render_data()[0, :3], [6, -1, 8])

    def test_world_birth_and_local_follow_before_transform_flush(self):
        parent = Node3D()
        parent.set_translation(Vector3(2, 3, 4))
        effect = ParticleEffect(lifetime=5, direction=(1, 0, 0))
        world = ParticleEmitter3D(effect)
        local = ParticleEmitter3D(effect, simulation_space="local")
        for emitter in (world, local):
            parent.add_child(emitter)
            emitter.set_translation(Vector3(2, 0, 0))
            emitter.emit(1)
            emitter.tick(1)
            np.testing.assert_allclose(emitter.render_data()[0, :3], [5, 3, 4])
        parent.set_translation(Vector3(12, 13, 14))
        np.testing.assert_allclose(world.render_data()[0, :3], [5, 3, 4])
        np.testing.assert_allclose(local.render_data()[0, :3], [15, 13, 14])

    def test_ellipsoid_and_cone_sampling(self):
        effect = ParticleEffect(lifetime=3, direction=(0, 0, -2), spread=30)
        emitter = ParticleEmitter3D(
            effect, shape="sphere", dimensions=(2, 4, 6), seed=37
        )
        emitter.emit(256)
        start = emitter.render_data()[:, :3].copy()
        radius = np.linalg.norm(start / [1, 2, 3], axis=1)
        self.assertLessEqual(radius.max(), 1.0)
        self.assertLess(radius.min(), 0.5)
        emitter.tick(1)
        delta = emitter.render_data()[:, :3] - start
        np.testing.assert_allclose(np.linalg.norm(delta, axis=1), 1, atol=1e-6)
        self.assertTrue((-delta[:, 2] >= np.cos(pi / 6)).all())

    def test_no_backlog_after_full_pool_or_large_steps(self):
        effect = ParticleEffect(rate=1000, lifetime=0.25)
        emitter = ParticleEmitter3D(effect, max_particles=5)
        emitter.play()
        emitter.tick(1000)
        self.assertEqual(emitter.particle_count, 5)
        emitter.tick(0.1)
        effect.rate = 0
        emitter.tick(0.15)
        self.assertEqual(emitter.particle_count, 0)

    def test_effect_edits_reach_all_emitters(self):
        effect = ParticleEffect()
        a = ParticleEmitter3D(effect)
        b = ParticleEmitter3D(effect)
        scene = SimpleNamespace(renderer=Mock())
        for emitter in (a, b):
            emitter.scene = scene
            emitter.emit(1)
            emitter.tick(0.5)
            self.assertEqual(emitter.render_data()[0, 8], 1)
        keys = [(0, 0), (1, 1)]
        effect.opacity_over_lifetime = keys
        keys.clear()
        for emitter in (a, b):
            self.assertEqual(emitter.render_data()[0, 8], 0.5)
            emitter.clear()
        self.assertEqual(scene.renderer.queue_particles.call_count, 8)

    def test_limits_and_validation(self):
        effect = ParticleEffect()
        for options in (
            dict(rate=-1),
            dict(size=(3, 2)),
            dict(speed=-1),
            dict(lifetime=(0, 1)),
            dict(direction=(0, 0, 0)),
            dict(blend_mode="opaque"),
            dict(color=(1, 1, 2)),
            dict(opacity_over_lifetime=[(0, 0), (0, 1)]),
            dict(size_over_lifetime=[(1.1, 0)]),
            dict(spread=181),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ParticleEffect(**options)
        with self.assertRaises(TypeError):
            ParticleEmitter3D(effect, max_particles=True)
        with self.assertRaises(ValueError):
            ParticleEmitter3D(effect, simulation_space="view")
        emitter = ParticleEmitter3D(effect)
        with self.assertRaises(ValueError):
            emitter.tick(float("nan"))
        with self.assertRaises(ValueError):
            emitter.emit(-1)
        with self.assertRaises(TypeError):
            emitter.tick(1, wind=object())
