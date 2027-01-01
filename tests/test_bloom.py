"""Bloom settings, resource lifetime and recovery on screen stages."""

from unittest import TestCase
from unittest.mock import patch

from kivy.graphics import Callback, Fbo
from kivy.graphics import opengl as gl
from kivy.graphics.opengl_utils import gl_get_version
from kivy.lang import Builder
from test_post_processing import EdgeShader

from kivyfn.three import FXAA, SSAO, Bloom, GraphicsCapabilityError
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl import bloom, post_processing
from kivyfn.three.graphics.gl.core import GL


class BloomSettingsTests(TestCase):
    def test_defaults_and_tiers(self):
        self.assertEqual(Bloom(), Bloom(0.8, 0.8, 1.0, "high"))
        for n, name in enumerate(("low", "medium", "high", "ultra"), 2):
            item = Bloom(quality=name)
            self.assertEqual((item.levels, item.passes), (n, n * 2))
        with self.assertRaises(AttributeError):
            Bloom().radius = 2
        with self.assertRaises(ValueError):
            Bloom(quality="extreme")
        with self.assertRaises(TypeError):
            Bloom(quality=1)

    def test_ranges(self):
        bounds = ("intensity", 0, 4), ("threshold", 0, 1), ("radius", 0.25, 3)
        for key, low, high in bounds:
            for value in (low, high):
                self.assertEqual(getattr(Bloom(**{key: value}), key), value)
            for bad in (low - 0.01, high + 0.01, float("inf"), float("nan")):
                with self.assertRaises(ValueError):
                    Bloom(**{key: bad})
            with self.assertRaises(TypeError):
                Bloom(**{key: True})


class BloomBindingTests(TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.scene.size = 65, 47
        shader = EdgeShader("edge")
        self.addCleanup(shader.destroy)
        self.stage = self.scene.create_screen_stage("main", shader)
        self.addCleanup(self.scene.remove_stage, "main")
        self.outer = Fbo(size=(80, 64), with_depthbuffer=True)
        self.outer.add(self.scene.canvas)
        self.addCleanup(self.outer.remove, self.scene.canvas)

    def draw(self):
        self.outer.ask_update()
        self.outer.draw()
        self.assertEqual(gl.glGetError(), 0)

    def test_sizes_reuse_and_resize(self):
        self.stage.set_post_processing(Bloom(), FXAA())
        chain = self.stage.target._chain
        pyramid = chain.bloom
        initial = pyramid.steps
        programs = [ctx.shader for ctx, _, _ in initial]
        sizes = [tuple(fbo.size) for _, fbo, _ in initial]
        down = [(33, 24), (17, 12), (9, 6), (5, 3)]
        self.assertEqual(sizes, down + down[-2::-1])
        self.draw()
        self.stage.set_post_processing(Bloom(), FXAA())
        self.assertIs(self.stage.target._chain, chain)
        self.assertIs(pyramid.steps, initial)
        self.scene.size = 1, 1
        self.draw()
        for program, (ctx, target, _) in zip(programs, pyramid.steps):
            self.assertIs(ctx.shader, program)
            self.assertEqual(tuple(target.size), (1, 1))
        self.stage.set_post_processing()
        self.assertIsNone(chain.bloom)
        self.assertEqual(self.stage.post_processing, ())

    def test_failed_setup_preserves_previous_chain(self):
        self.stage.set_post_processing(FXAA())
        old = self.stage.target._chain
        with self.assertRaises(ValueError):
            self.stage.set_post_processing(Bloom(), FXAA(), Bloom())
        with self.assertRaises(ValueError):
            self.stage.set_post_processing(Bloom(), SSAO())
        with patch.object(bloom, "_target", side_effect=RuntimeError("full")):
            with self.assertRaisesRegex(GraphicsCapabilityError, "Bloom"):
                self.stage.set_post_processing(Bloom(), FXAA())
        self.assertIs(self.stage.target._chain, old)
        self.draw()

    def test_sampler_limit_and_gl2_path(self):
        original = GL.get_int

        def limit(name):
            if name == gl.GL_MAX_TEXTURE_IMAGE_UNITS:
                return 1
            return original(name)

        with patch.object(GL, "get_int", side_effect=limit):
            with self.assertRaisesRegex(GraphicsCapabilityError, "two"):
                self.stage.set_post_processing(Bloom())
        self.assertEqual(self.stage.post_processing, ())
        version = patch.object(post_processing, "gl_get_version")
        with version as get_version:
            get_version.return_value = (2, 0)
            self.stage.set_post_processing(Bloom(quality="low"))
            self.draw()

    def test_failed_resize_removes_bloom_and_keeps_other_effects(self):
        ao = (SSAO(),) if gl_get_version() >= (3, 0) else ()
        self.stage.set_post_processing(*ao, Bloom(), FXAA())
        self.scene.size = 68, 54
        with patch.object(bloom, "_target", side_effect=RuntimeError("full")):
            self.draw()
        self.assertEqual(self.stage.post_processing, (*ao, FXAA()))
        self.draw()

    def test_mid_draw_change_and_sampler_restoration(self):
        self.stage.set_post_processing(Bloom())
        chain = self.stage.target._chain

        def disable(_):
            self.stage.set_post_processing()
            self.assertIsNotNone(chain.bloom)

        self.stage.add(Callback(disable))
        active = GL.get_int(gl.GL_ACTIVE_TEXTURE)
        GL.active_texture(1)
        previous = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
        marker = GL.gen_texture()
        try:
            GL.bind_texture(GL.TEXTURE_2D, marker)
            GL.active_texture(0)
            self.draw()
            self.assertIsNone(chain.bloom)
            GL.active_texture(1)
            self.assertEqual(GL.get_int(gl.GL_TEXTURE_BINDING_2D), marker)
        finally:
            GL.active_texture(1)
            GL.bind_texture(GL.TEXTURE_2D, previous)
            GL.delete_texture(marker)
            gl.glActiveTexture(active)
