"""Check real jitter, history rejection and motion on a moving test chart."""

from unittest import TestCase

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo, Rectangle
from kivy.graphics import opengl as gl
from kivy.graphics.opengl_utils import gl_get_version
from kivy.lang import Builder

from kivyfn.three import (
    FXAA,
    SSAO,
    TAA,
    Bloom,
    DepthOfField,
    MotionBlur,
    Shader,
    post_process_passes,
)
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.math.vector import Vector3


class ChartShader(Shader):
    @property
    def vertex_source(self):
        return """
        attribute vec2 vPosition;
        attribute vec2 vTexCoords0;
        varying float behind;
        uniform mat4 projection_mat;
        uniform mat4 view_mat;
        uniform float position_x;
        varying vec2 point;
        void main() {
            point = vPosition;
            vec2 p = point + vec2(position_x, 0.0);
            behind = vTexCoords0.x;
            vec4 world = vec4(p, -10.0 * behind, 1.0);
            gl_Position = projection_mat * view_mat * world;
        }
        """

    @property
    def fragment_source(self):
        return """
        #ifdef GL_ES
        precision highp float;
        #endif
        uniform float intensity;
        uniform float cutout;
        varying float behind;
        varying vec2 point;
        void main() {
            float edge = step(0.37 * point.x + 1.3, point.y);
            float stripe = step(4.0, mod(point.x, 8.0));
            if (behind > 0.5) {
                gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
            } else {
                if (cutout > 0.5 && edge < 0.5) discard;
                gl_FragColor = vec4(stripe, edge, 0.0, 1.0) * intensity;
            }
        }
        """


class TemporalPixelTests(TestCase):
    def setUp(self):
        bootstrap()
        if gl_get_version() < (3, 0):
            self.skipTest("Depth sampling requires GL 3 or GLES 3.")
        self.scene = Builder.load_string("Scene:")
        self.scene.pos = 5, 7
        self.scene.size = 128, 96
        shader = ChartShader("chart")
        self.addCleanup(shader.destroy)
        self.stage = self.scene.create_screen_stage("main", shader)
        self.addCleanup(self.scene.remove_stage, "main")
        view = self.stage.view
        view.near, view.far = 0.1, 100
        view.projection = "orthographic"
        view.ortho_size = 128.0
        self.stage.apply_uniform("position_x", 0.0)
        self.stage.apply_uniform("intensity", 1.0)
        self.stage.apply_uniform("cutout", 0.0)
        self.layer(0.0)
        self.outer = Fbo(size=(150, 116), with_depthbuffer=True)
        with self.outer:
            ClearColor(0, 0, 1, 1)
            ClearBuffers(clear_depth=True)
        self.outer.add(self.scene.canvas)
        self.addCleanup(self.outer.remove, self.scene.canvas)

    def layer(self, z):
        uv = (z, 0.0) * 4
        target = Rectangle(pos=(-180, -180), size=(360, 360), tex_coords=uv)
        self.stage.add(target)

    def draw(self):
        self.outer.ask_update()
        self.outer.draw()
        self.assertEqual(gl.glGetError(), 0)
        frame = np.frombuffer(self.outer.pixels, np.uint8).reshape(116, 150, 4)
        self.assertTrue(np.all(frame[:7, :, 2] == 255))
        w, h = map(int, self.scene.size)
        return frame[7:7 + h, 5:5 + w]

    def pan(self, x):
        self.stage.view.set_look_at(Vector3(x, 0, 10), Vector3(x, 0, 0))

    def test_accumulation_and_projection_restore(self):
        direct = self.draw()
        base = self.stage.uniforms["projection_mat"]
        edge = direct[..., 1]
        self.assertEqual(np.unique(edge).size, 2)
        self.stage.set_post_processing(TAA())
        np.testing.assert_array_equal(self.draw(), direct)
        for _ in range(12):
            image = self.draw()
            self.assertIs(self.stage.uniforms["projection_mat"], base)
        green = image[..., 1]
        mixed = (green > 4) & (green < 251)
        self.assertGreater(mixed.sum(), 60)
        self.assertLess(mixed.sum(), 300)
        np.testing.assert_array_equal(image[..., 0], direct[..., 0])
        self.stage.reset_history()
        np.testing.assert_array_equal(self.draw(), direct)
        self.stage.set_post_processing()
        np.testing.assert_array_equal(self.draw(), direct)

    def test_cutout_silhouette_and_newly_uncovered_background(self):
        self.stage.apply_uniform("cutout", 1.0)
        self.layer(1.0)
        self.stage.set_post_processing(TAA(), MotionBlur())
        for _ in range(13):
            frame = self.draw()
        edge = frame[..., 1]
        self.assertGreater(np.sum((edge > 4) & (edge < 251)), 60)
        # Move the cutout right-to-left, exposing a flat black interior.
        self.stage.apply_uniform("position_x", -60.0)
        uncovered = self.draw()
        self.assertTrue(np.all(uncovered[52:59, 53:64, :3] == 0))

    def test_motion_requires_displacement_and_reset_prevents_smears(self):
        direct = self.draw()
        self.stage.set_post_processing(MotionBlur(strength=2.0))
        np.testing.assert_array_equal(self.draw(), direct)
        np.testing.assert_array_equal(self.draw(), direct)
        self.pan(4)
        blurred = self.draw()
        self.assertLess(blurred[:, 10:-10, 0].std(), 85)
        self.assertEqual(self.draw()[..., 0].std(), 127.5)
        self.pan(8)
        self.stage.reset_history()
        self.assertEqual(self.draw()[..., 0].std(), 127.5)
        self.pan(36)
        self.assertEqual(self.draw()[..., 0].std(), 127.5)

    def test_stationary_camera_detects_surface_motion(self):
        self.stage.set_post_processing(MotionBlur(strength=2.0))
        self.draw()
        self.stage.apply_uniform("position_x", 1.0)
        image = self.draw()
        red = image[:, 8:-8, 0]
        self.assertGreater(np.sum((red > 0) & (red < 255)), 200)

    def test_taa_rejects_disappearing_content_and_resets_on_resize(self):
        self.stage.set_post_processing(TAA())
        for _ in range(4):
            self.draw()
        temporal = self.stage.target._chain.temporal
        self.stage.apply_uniform("intensity", 0.0)
        clear = self.draw()
        self.assertTrue(np.all(clear[..., 2] == 255))
        self.scene.size = 111, 71
        self.draw()
        self.assertEqual(temporal.frame, 1)
        self.assertEqual(tuple(temporal.colors[0].size), (111, 71))
        self.draw()
        self.stage.view.projection = "perspective"
        self.draw()
        self.assertEqual(temporal.frame, 1)

    def test_multiple_effects_share_velocity_and_preserve_orientation(self):
        direct = self.draw()
        for tier in ("low", "medium", "high", "ultra"):
            taa = TAA(blend=0, quality=tier)
            blur = MotionBlur(strength=0, quality=tier)
            dof = DepthOfField(radius=0)
            ao = SSAO(intensity=0)
            bloom = Bloom(intensity=0)
            for effects in (
                (taa,), (taa, bloom), (ao, taa, blur, dof, bloom),
                (blur, dof), (dof, blur, bloom),
            ):
                with self.subTest(tier=tier, effects=effects):
                    self.stage.set_post_processing(*effects)
                    self.draw()
                    np.testing.assert_array_equal(self.draw(), direct)
                    stats = self.scene.renderer.get_stats("main")
                    draws = post_process_passes(effects)
                    self.assertEqual(stats.estimated_draw_calls, draws)
                    self.assertEqual(stats.passes, 1 + draws)
                    self.assertEqual(stats.triangles, 2 * draws)
        self.stage.set_post_processing(TAA(), MotionBlur(), dof, FXAA())
        for _ in range(4):
            image = self.draw()
        self.assertGreater(image[-5:, :, 1].mean(), 250)
        self.assertLess(image[:5, :, 1].mean(), 5)
