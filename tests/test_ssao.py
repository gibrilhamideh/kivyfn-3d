"""Check sampled depth ownership and fallback without a window swap."""

from unittest import TestCase
from unittest.mock import patch

from kivy.graphics import Callback, Fbo
from kivy.graphics import opengl as gl
from kivy.graphics.opengl_utils import gl_get_version
from kivy.lang import Builder
from test_post_processing import EdgeShader

from kivyfn.three import FXAA, SSAO, GraphicsCapabilityError
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl import post_processing as post
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.math.vector import Vector3


class EffectTests(TestCase):
    def test_inputs_and_value_equality(self):
        self.assertEqual(SSAO(), SSAO())
        self.assertNotEqual(SSAO(), SSAO(radius=0.4))
        with self.assertRaises(AttributeError):
            SSAO().bias = 0.2
        for option in ("radius", "intensity", "bias"):
            for value in (float("inf"), float("nan"), -1):
                with self.assertRaises(ValueError):
                    SSAO(**{option: value})
            with self.assertRaises(TypeError):
                SSAO(**{option: True})
        with self.assertRaises(ValueError):
            SSAO(radius=0)
        with self.assertRaises(ValueError):
            SSAO(bias=1)

    def test_quality_tiers_and_compatibility(self):
        self.assertEqual(SSAO(0.65, 1.25, 0.035), SSAO(quality="high"))
        tiers = ("low", 8), ("medium", 12), ("high", 16), ("ultra", 24)
        for level, taps in tiers:
            effect = SSAO(quality=level)
            self.assertEqual(effect.samples, taps)
            self.assertEqual(effect.passes, 1 if taps < 16 else 2)
        self.assertEqual(FXAA().passes, 1)
        with self.assertRaises(ValueError):
            SSAO(quality="extreme")
        with self.assertRaises(TypeError):
            SSAO(quality=1)


class DepthTests(TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.scene.size = 48, 32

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

    def enable(self):
        if gl_get_version() < (3, 0):
            self.skipTest("SSAO requires sampled depth.")
        self.stage.set_post_processing(SSAO(), FXAA())
        return self.stage.target._chain

    def test_gl2_and_bad_order_preserve_fxaa(self):
        fxaa = FXAA()
        self.stage.set_post_processing(fxaa)
        old = self.stage.target._chain
        for effects in ((fxaa, SSAO()), (SSAO(), SSAO())):
            with self.assertRaises(ValueError):
                self.stage.set_post_processing(*effects)
        self.stage.target.depth_test = False
        with self.assertRaises(ValueError):
            self.stage.set_post_processing(SSAO())
        self.stage.target.depth_test = True
        with patch.object(post, "gl_get_version", return_value=(2, 0)):
            with self.assertRaisesRegex(GraphicsCapabilityError, "SSAO"):
                self.stage.set_post_processing(SSAO(), fxaa)
        self.assertIs(self.stage.target._chain, old)
        self.assertIsNone(old.depth)
        self.draw()

    def test_failure_releases_new_texture_and_preserves_old_chain(self):
        chain = self.enable()
        previous = chain.depth.id
        check = "require_framebuffer_complete"
        fail = patch.object(GL, check, side_effect=OSError)
        delete = patch.object(GL, "delete_texture", wraps=GL.delete_texture)
        with fail, delete as free:
            with self.assertRaises(GraphicsCapabilityError):
                self.stage.set_post_processing(SSAO(radius=1))
            free.assert_called_once()
            self.assertNotEqual(free.call_args.args[0], previous)
        self.assertIs(chain, self.stage.target._chain)
        self.draw()

    def test_resize_failure_retains_color_filter(self):
        depth = self.enable().depth
        self.scene.size = 62, 42
        with patch.object(post.ssao, "SceneDepth", side_effect=OSError):
            self.draw()
        self.assertEqual(depth.id, 0)
        self.assertEqual(self.stage.post_processing, (FXAA(),))
        self.draw()

    def test_reuse_resize_and_disabling_mid_draw(self):
        chain = self.enable()
        first = chain.depth
        self.draw()
        self.stage.view.position = Vector3(1, 1, 2)
        self.stage.set_post_processing(SSAO(), FXAA())
        self.draw()
        self.assertIs(chain.depth, first)
        self.scene.size = 64, 40
        self.draw()
        self.assertEqual(first.id, 0)
        second = chain.depth
        captured = []

        def disable(_):
            self.stage.set_post_processing()
            captured.append(second.id)

        self.stage.add(Callback(disable))
        self.draw()
        self.assertTrue(captured[0])
        self.assertEqual(second.id, 0)
        self.assertEqual(self.stage.post_processing, ())

    def test_context_loss_discards_stale_name(self):
        chain = self.enable()
        original = chain.depth
        # Mimic driver teardown separately from the context notification.
        stale = original.id
        original._lost()
        try:
            self.draw()
            self.assertNotEqual(stale, chain.depth.id)
            self.assertIsNot(original, chain.depth)
        finally:
            GL.delete_texture(stale)

    def test_only_filtered_tiers_allocate_and_reuse_a_mask(self):
        chain = self.enable()
        mask = chain.mask
        self.assertEqual(tuple(mask.size), (48, 32))
        self.draw()
        self.assertIs(chain.mask, mask)
        self.scene.size = 57, 43
        self.draw()
        self.assertIsNot(chain.mask, mask)
        self.assertEqual(tuple(chain.mask.size), (57, 43))
        for quality in ("low", "medium"):
            self.stage.set_post_processing(SSAO(quality=quality))
            self.assertIsNone(chain.mask)
            chain = self.stage.target._chain
            self.assertIsNone(chain.mask)
            self.assertIsNone(chain.estimate)
            self.draw()

    def test_mask_failure_leaves_single_pass_configuration_intact(self):
        if gl_get_version() < (3, 0):
            self.skipTest("SSAO requires sampled depth.")
        self.stage.set_post_processing(SSAO(quality="low"))
        chain = self.stage.target._chain
        scene = Fbo(size=(48, 32), noadd=True)
        with patch.object(post, "Fbo", side_effect=[scene, OSError("mask")]):
            with self.assertRaisesRegex(GraphicsCapabilityError, "mask"):
                self.stage.set_post_processing(SSAO())
        self.assertIs(chain, self.stage.target._chain)
        self.draw()

    def test_sampler_binding_and_write_mask_restored(self):
        self.enable()
        active = GL.get_int(gl.GL_ACTIVE_TEXTURE)
        mask = gl.glGetBooleanv(gl.GL_DEPTH_WRITEMASK)[0]
        GL.active_texture(1)
        previous = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
        marker = GL.create_texture(GL.TEXTURE_2D)
        try:
            GL.active_texture(0)
            gl.glDepthMask(False)
            self.draw()
            self.assertFalse(gl.glGetBooleanv(gl.GL_DEPTH_WRITEMASK)[0])
            GL.active_texture(1)
            self.assertEqual(GL.get_int(gl.GL_TEXTURE_BINDING_2D), marker)
        finally:
            gl.glDepthMask(mask)
            GL.active_texture(1)
            GL.bind_texture(GL.TEXTURE_2D, previous)
            GL.delete_texture(marker)
            gl.glActiveTexture(active)
