"""Read back real particle draws and verify state isolation."""

from math import pi
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from kivy.graphics import Callback, ClearBuffers, ClearColor, Fbo
from kivy.graphics import opengl as gl
from kivy.graphics.transformation import Matrix

from kivyfn.three import ParticleEffect, get_graphics_capabilities
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.render import particle_draw as particles


def _state():
    active = GL.get_int(gl.GL_ACTIVE_TEXTURE)
    bindings = []
    for unit in (gl.GL_TEXTURE0, gl.GL_TEXTURE1):
        gl.glActiveTexture(unit)
        bindings.append(GL.get_int(gl.GL_TEXTURE_BINDING_2D))
    gl.glActiveTexture(active)
    return (
        active,
        *bindings,
        GL.get_int(gl.GL_CURRENT_PROGRAM),
        GL.get_int(gl.GL_ARRAY_BUFFER_BINDING),
        GL.get_int(gl.GL_ELEMENT_ARRAY_BUFFER_BINDING),
        tuple(map(gl.glIsEnabled, particles._FLAGS)),
        gl.glGetBooleanv(gl.GL_DEPTH_WRITEMASK)[0],
        tuple(map(GL.get_int, particles._FACTORS)),
        GL.get_int(gl.GL_BLEND_EQUATION_RGB),
        GL.get_int(gl.GL_BLEND_EQUATION_ALPHA),
    )


class ParticleDrawTests(TestCase):
    def setUp(self):
        bootstrap()
        stage = SimpleNamespace(
            uniforms={"view_mat": Matrix(), "projection_mat": Matrix()}
        )
        self.draw = particles.ParticleDraw(stage)
        self.addCleanup(self.draw.close)
        self.texture = Texture2D.from_rgba((255, 255, 255, 255))
        self.addCleanup(self.texture.delete)
        self.effect = ParticleEffect(texture=self.texture)
        self.rows = np.array(
            [
                [0, 0, -0.2, 1, 0, 1, 0, 0, 0.5],
                [0, 0, -0.4, 1, 0, 0, 0, 1, 0.5],
            ],
            np.float32,
        )
        self.emitter = SimpleNamespace(
            effect=self.effect,
            instancing=False,
            render_data=lambda: self.rows,
        )
        self.fbo = Fbo(size=(32, 32), with_depthbuffer=True)
        with self.fbo:
            ClearColor(0, 0, 0, 0)
            ClearBuffers(clear_depth=True)
            Callback(self.render)

    def render(self, *_):
        self.before = _state()
        self.calls = self.draw.draw(self.emitter)
        self.after = _state()

    def pixels(self):
        self.fbo.ask_update()
        self.fbo.draw()
        self.assertIsNone(self.draw.error)
        self.assertEqual(self.before, self.after)
        self.assertEqual(gl.glGetError(), 0)
        return np.frombuffer(self.fbo.pixels, np.uint8).reshape(32, 32, 4)

    def test_blend_order_texture_and_fallback(self):
        for instanced in (False, True):
            self.emitter.instancing = instanced
            self.effect.blend_mode = "alpha"
            pixel = self.pixels()[16, 16]
            np.testing.assert_allclose(pixel, [128, 0, 64, 192], atol=2)
            caps = get_graphics_capabilities()
            hardware = instanced and caps.supports_instancing
            self.assertEqual(self.draw.instanced, hardware)
            self.assertEqual(self.calls, 1)
            self.effect.blend_mode = "additive"
            pixel = self.pixels()[16, 16]
            np.testing.assert_allclose(pixel[:3], [128, 0, 128], atol=2)

    def test_untextured_soft_edge_and_buffer_cleanup(self):
        self.effect.texture = None
        pixels = self.pixels()
        self.assertGreater(pixels[16, 16, 0], 120)
        self.assertLess(pixels[8, 8, 0], 5)
        self.assertGreater(self.draw.buffer_bytes, 0)
        self.draw.close()
        self.assertEqual(self.draw.buffer_bytes, 0)
        self.assertEqual(self.draw.gpu_bytes, 0)

    def test_streak_changes_with_camera_and_resets_across_draws(self):
        self.rows = self.rows[:1]
        self.rows[0, 3] = 0.25
        uniforms = self.draw.stage.uniforms
        for instanced in (True, False):
            self.emitter.instancing = instanced
            uniforms["view_mat"] = Matrix()
            self.effect.streak = (0, -1, 0)
            vertical = self.pixels()[:, :, 0]
            self.assertEqual(np.count_nonzero(vertical[:, 16]), 20)
            self.assertEqual(np.count_nonzero(vertical[16]), 4)
            self.assertEqual(
                self.draw.instanced,
                instanced and get_graphics_capabilities().supports_instancing,
            )
            uniforms["view_mat"] = Matrix().rotate(pi / 2, 0, 0, 1)
            horizontal = self.pixels()[:, :, 0]
            np.testing.assert_array_equal(horizontal, vertical.T)
            self.effect.streak = (0, 0, 0)
            square = self.pixels()
            self.assertEqual(np.count_nonzero(square[:, :, 0]), 16)
            self.effect.streak = (0, 0, 2)
            np.testing.assert_array_equal(self.pixels(), square)

    def test_streak_ends_project_at_their_own_depth(self):
        self.rows = self.rows[:1]
        self.rows[0, 2:4] = (-2, 0.25)
        self.effect.streak = (0, 1.5, 2)
        uniforms = self.draw.stage.uniforms
        uniforms["projection_mat"].perspective(90, 1, 0.1, 10)
        column = self.pixels()[:, 16, 0]
        # The near end at z=-1 projects farther from center than z=-3.
        self.assertGreater(column[27], 0)
        self.assertEqual(column[4], 0)
        self.assertGreater(column[13], 0)

    def test_second_batch_draws_and_missing_instancing_is_optional(self):
        self.rows = np.repeat(self.rows[:1], particles._BATCH + 1, axis=0)
        self.rows[:-1, 0] = 2
        self.emitter.instancing = True
        with patch.object(particles, "get_instancing", side_effect=OSError):
            pixels = self.pixels()
        self.assertFalse(self.draw.instanced)
        self.assertEqual(self.calls, 2)
        self.assertGreater(pixels[16, 16, 0], 120)
        self.rows = self.rows[:0]
        self.assertFalse(self.pixels().any())
        self.assertEqual(self.calls, 0)

    def test_texture_tint_and_scene_depth(self):
        old = GL.get_int(gl.GL_DEPTH_FUNC)
        self.addCleanup(gl.glDepthFunc, old)
        self.effect.texture = Texture2D.from_rgba((65, 140, 250, 128))
        self.addCleanup(self.effect.texture.delete)
        self.rows = self.rows[:1].copy()
        self.rows[0, 5:] = 1
        for instanced in (True, False):
            self.emitter.instancing = instanced
            # All particles are behind this synthetic occluder.
            gl.glDepthFunc(gl.GL_NEVER)
            self.assertFalse(self.pixels().any())
            gl.glDepthFunc(gl.GL_LESS)
            pixel = self.pixels()[16, 16]
            np.testing.assert_allclose(pixel, [33, 70, 125, 128], atol=2)
