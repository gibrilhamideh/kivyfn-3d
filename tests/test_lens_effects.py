"""Lens controls, shared resources, capability checks and frame boundaries."""

from unittest import TestCase
from unittest.mock import patch

from kivy.graphics import Callback, Fbo
from kivy.graphics import opengl as gl
from kivy.graphics.opengl_utils import gl_get_version
from kivy.lang import Builder
from test_post_processing import EdgeShader

from kivyfn.three import (
    FXAA,
    SSAO,
    TAA,
    Bloom,
    DepthOfField,
    GraphicsCapabilityError,
    MotionBlur,
    post_process_passes,
)
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl import post_processing, temporal
from kivyfn.three.graphics.gl.core import GL


class LensSettingsTests(TestCase):
    def test_tiers_and_value_semantics(self):
        self.assertEqual(DepthOfField(), DepthOfField(5, 2, 6))
        self.assertEqual(MotionBlur(), MotionBlur(0.5, 24))
        self.assertEqual(TAA(), TAA(0.9))
        for i, key in enumerate(("low", "medium", "high", "ultra")):
            dof = DepthOfField(quality=key)
            blur = MotionBlur(quality=key)
            taa = TAA(quality=key)
            self.assertEqual(dof.samples, (8, 12, 16, 24)[i])
            self.assertEqual(blur.samples, (5, 7, 11, 15)[i])
            self.assertEqual(taa.phases, (4, 8, 12, 16)[i])
            for effect in (dof, blur, taa):
                with self.assertRaises(AttributeError):
                    effect.quality = None
                with self.assertRaises(TypeError):
                    type(effect)(quality=1)
                with self.assertRaises(ValueError):
                    type(effect)(quality="fast")

    def test_invalid_inputs(self):
        for kind, name, bad in (
            (DepthOfField, "focus_distance", 0),
            (DepthOfField, "focus_range", -1),
            (DepthOfField, "radius", 32.01),
            (MotionBlur, "strength", 2.01),
            (MotionBlur, "max_radius", 65),
            (TAA, "blend", 0.99),
        ):
            for value in (-1, bad, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    kind(**{name: value})
            with self.assertRaises(TypeError):
                kind(**{name: True})

    def test_pass_count_shares_motion_and_skips_redundant_copy(self):
        dof, blur, taa = DepthOfField(), MotionBlur(), TAA()
        self.assertEqual(post_process_passes(()), 0)
        self.assertEqual(post_process_passes((dof,)), 1)
        self.assertEqual(post_process_passes((blur,)), 2)
        self.assertEqual(post_process_passes((taa,)), 3)
        self.assertEqual(post_process_passes((taa, blur)), 3)
        self.assertEqual(post_process_passes((taa, blur, dof)), 4)
        chain = SSAO(), taa, blur, dof, Bloom()
        self.assertEqual(post_process_passes(chain), 14)


class LensResourceTests(TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.scene.size = 64, 48
        shader = EdgeShader("sample")
        self.addCleanup(shader.destroy)
        self.stage = self.scene.create_screen_stage("main", shader)
        self.addCleanup(self.scene.remove_stage, "main")
        self.outer = Fbo(size=(80, 60), with_depthbuffer=True)
        self.outer.add(self.scene.canvas)
        self.addCleanup(self.outer.remove, self.scene.canvas)

    def draw(self):
        self.outer.ask_update()
        self.outer.draw()
        self.assertEqual(gl.glGetError(), 0)

    def test_validation_and_legacy_context(self):
        stage = self.stage
        stage.set_post_processing(FXAA())
        old = stage.target._chain
        for item in (DepthOfField(), MotionBlur(), TAA()):
            with self.assertRaises(ValueError):
                stage.set_post_processing(item, item)
            with patch.object(post_processing, "gl_get_version") as version:
                version.return_value = (2, 0)
                with self.assertRaises(GraphicsCapabilityError):
                    stage.set_post_processing(item)
            stage.target.depth_test = False
            with self.assertRaises(ValueError):
                stage.set_post_processing(item)
            stage.target.depth_test = True
        with self.assertRaises(ValueError):
            stage.set_post_processing(DepthOfField(), TAA())
        with self.assertRaises(ValueError):
            stage.set_focus_distance(0)
        self.assertIs(old, stage.target._chain)
        stage.reset_history()
        stage.set_focus_distance(None)
        self.draw()

    def require_depth(self):
        if gl_get_version() < (3, 0):
            self.skipTest("Needs GL 3 for sampled depth.")

    def test_sampler_shortage_and_allocation_failure_keep_live_chain(self):
        self.require_depth()
        self.stage.set_post_processing(DepthOfField())
        old = self.stage.target._chain
        get = GL.get_int

        def low_units(key):
            return 2 if key == gl.GL_MAX_TEXTURE_IMAGE_UNITS else get(key)

        with patch.object(GL, "get_int", side_effect=low_units):
            with self.assertRaisesRegex(GraphicsCapabilityError, "three"):
                self.stage.set_post_processing(TAA())
        with patch.object(temporal, "_pair", side_effect=OSError("full")):
            with self.assertRaisesRegex(GraphicsCapabilityError, "full"):
                self.stage.set_post_processing(MotionBlur())
        self.assertIs(old, self.stage.target._chain)
        self.draw()

    def test_depth_loss_recovery_and_resize_fallback(self):
        self.require_depth()
        effects = SSAO(), TAA(), MotionBlur(), DepthOfField(), Bloom()
        self.stage.set_post_processing(*effects)
        chain = self.stage.target._chain
        self.draw()
        self.draw()
        depth = chain.depth
        stale = depth.id
        depth._lost()
        try:
            self.draw()
            self.assertIsNot(chain.depth, depth)
            self.assertEqual(chain.temporal.frame, 1)
        finally:
            GL.delete_texture(stale)
        self.scene.size = 67, 53
        with patch.object(temporal, "_pair", side_effect=OSError("full")):
            self.draw()
        self.assertIsNone(chain.temporal)
        self.assertEqual(self.stage.post_processing, (SSAO(), *effects[3:]))
        self.draw()

    def test_aux_texture_and_projection_restored_after_mid_draw_toggle(self):
        self.require_depth()
        self.stage.set_post_processing(TAA(), MotionBlur())
        chain = self.stage.target._chain
        base = self.stage.uniforms["projection_mat"]
        self.draw()
        self.stage.set_post_processing(TAA(), MotionBlur())
        self.assertIs(chain, self.stage.target._chain)

        def disable(_):
            self.stage.set_post_processing()
            self.assertIsNotNone(chain.temporal)

        self.stage.add(Callback(disable))
        active = GL.get_int(gl.GL_ACTIVE_TEXTURE)
        GL.active_texture(2)
        before = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
        marker = GL.gen_texture()
        try:
            GL.bind_texture(GL.TEXTURE_2D, marker)
            GL.active_texture(0)
            self.draw()
            self.assertIsNone(chain.temporal)
            self.assertIs(self.stage.uniforms["projection_mat"], base)
            GL.active_texture(2)
            self.assertEqual(GL.get_int(gl.GL_TEXTURE_BINDING_2D), marker)
        finally:
            GL.active_texture(2)
            GL.bind_texture(GL.TEXTURE_2D, before)
            GL.delete_texture(marker)
            gl.glActiveTexture(active)
