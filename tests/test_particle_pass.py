"""Exercise emitter ownership, per-camera culling and submission order."""

import unittest

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo
from kivy.graphics import opengl as gl
from kivy.lang import Builder

from kivyfn.three import (
    FXAA,
    Camera,
    Node3D,
    ParticleEffect,
    ParticleEmitter3D,
    Shader,
)
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.render.particles import ParticleStats
from kivyfn.three.render.renderer import RenderStats


class ParticlePassTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.scene.size = (48, 48)
        self.renderer = self.scene.renderer
        self.shader = Shader("depth", THREE_SHADER_PATH / "passes/depth")
        self.addCleanup(self.shader.destroy)
        self.fbo = Fbo(size=(48, 48), with_depthbuffer=True)
        with self.fbo:
            ClearColor(0, 0, 0, 0)
            ClearBuffers(clear_depth=True)
        self.fbo.add(self.scene.canvas)
        self.addCleanup(self.fbo.remove, self.scene.canvas)
        self.parent = Node3D()
        self.scene.root.add_child(self.parent)

    def stage(self, name="main", x=0, **options):
        camera = Camera(
            Vector3(x, 0, 5),
            Vector3(x, 0, 0),
            projection="orthographic",
            ortho_size=4,
        )
        stage = self.scene.create_screen_stage(
            name, self.shader, camera=camera, tags={"world"}, **options
        )
        self.addCleanup(camera.detach, stage.view)
        self.addCleanup(self.remove, name)
        return stage

    def remove(self, name):
        if self.scene.stages.registry.get(name) is not None:
            self.scene.remove_stage(name)

    def emitter(self, color=(1, 0, 0, 1), z=0, **options):
        effect = ParticleEffect(size=1, speed=0, color=color)
        emitter = ParticleEmitter3D(effect, max_particles=4, **options)
        self.parent.add_child(emitter)
        emitter.set_translation(Vector3(0, 0, z))
        emitter.emit(1)
        return emitter

    def draw(self):
        self.renderer.flush()
        self.fbo.ask_update()
        self.fbo.draw()
        self.assertEqual(gl.glGetError(), 0)
        return np.frombuffer(self.fbo.pixels, np.uint8).reshape(48, 48, 4)

    def test_parent_changes_and_per_view_bounds(self):
        emitter = self.emitter(simulation_space="local")
        self.renderer.flush()
        main = self.stage()
        side = self.stage("side", x=20)
        self.stage("ids", use_render_id=True)
        self.draw()
        self.assertEqual(
            self.renderer.memberships.stages_of(emitter), {"main", "side"}
        )
        self.assertEqual(
            self.renderer.get_stats("main"), RenderStats(1, 1, 1, 2)
        )
        self.assertEqual(side.particle_stats.culled, 1)
        self.parent.set_translation(Vector3(20, 0, 0))
        self.draw()
        self.assertEqual(main.particle_stats.culled, 1)
        self.assertEqual(side.particle_stats.visible, 1)
        self.parent.hide()
        self.draw()
        self.assertEqual(side.particle_stats.visible, 0)
        self.assertEqual(main.particle_stats.culled, 0)
        self.parent.show()
        emitter.frustum_culling = False
        self.draw()
        self.assertEqual(main.particle_stats.visible, 1)
        self.scene.hide_stage("side")
        self.assertEqual(self.renderer.get_stats().visible_instances, 1)

    def test_alpha_emitters_draw_back_to_front_before_fxaa(self):
        stage = self.stage()
        self.emitter((1, 0, 0, 0.5), z=1)
        self.emitter((0, 0, 1, 0.5), z=-1)
        self.emitter((0, 1, 0, 1), tags={"other"})
        pixel = self.draw()[24, 24, :3]
        np.testing.assert_allclose(pixel, (128, 0, 64), atol=3)
        self.assertEqual(stage.particle_stats.draw_calls, 2)
        stage.set_post_processing(FXAA())
        pixel = self.draw()[24, 24, :3]
        np.testing.assert_allclose(pixel, (128, 0, 64), atol=4)
        self.assertEqual(self.renderer.get_stats(), RenderStats(2, 2, 3, 6))

    def test_streak_reaches_into_the_frustum(self):
        stage = self.stage()
        emitter = self.emitter(simulation_space="local")
        emitter.set_translation(Vector3(3.5, 0, 0))
        self.draw()
        self.assertEqual(stage.particle_stats.culled, 1)
        emitter.effect.streak = (-6, 0, 0)
        self.assertTrue(self.draw()[:, :, 0].any())
        self.assertEqual(stage.particle_stats.visible, 1)
        for invalid in ((1, 0), (1, np.nan, 0)):
            with self.assertRaises(ValueError):
                emitter.effect.streak = invalid
            self.assertEqual(emitter.effect.streak, (-6, 0, 0))

    def test_detach_subtree_then_recreate_stage(self):
        stage = self.stage()
        emitter = self.emitter(instancing=False)
        self.draw()
        self.assertGreater(stage.particle_stats.buffer_bytes, 0)
        self.scene.root.remove_child(self.parent)
        self.renderer.flush()
        self.assertEqual(stage.particle_stats, ParticleStats())
        self.assertIsNone(stage.target.before_present)
        self.assertFalse(self.renderer.memberships.stages_of(emitter))
        self.scene.root.add_child(self.parent)
        self.draw()
        self.scene.remove_stage("main")
        self.assertFalse(self.renderer.memberships.stages_of(emitter))
        new = self.stage()
        self.draw()
        self.assertEqual(new.particle_stats.visible, 1)
        emitter.clear()
        self.draw()
        self.assertEqual(new.particle_stats.draw_calls, 0)
