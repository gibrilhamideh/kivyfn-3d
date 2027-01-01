"""Render striped targets at three known distances through a real FBO."""

from unittest import TestCase

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo, Rectangle
from kivy.graphics import opengl as gl
from kivy.graphics.opengl_utils import gl_get_version
from kivy.lang import Builder

from kivyfn.three import SSAO, DepthOfField, Shader
from kivyfn.three.bootstrap import bootstrap


class StripeShader(Shader):
    @property
    def vertex_source(self):
        return """
        attribute vec2 vPosition;
        attribute vec2 vTexCoords0;
        uniform mat4 projection_mat;
        varying float green;
        void main() {
            green = vTexCoords0.y;
            vec4 p = projection_mat * vec4(0.0, 0.0, -vTexCoords0.x, 1.0);
            gl_Position = vec4(vPosition * p.w, p.zw);
        }
        """

    @property
    def fragment_source(self):
        return """
        #ifdef GL_ES
        precision mediump float;
        #endif
        varying float green;
        uniform float coverage;
        void main() {
            float red = step(2.0, mod(gl_FragCoord.x, 4.0));
            float alpha = gl_FragCoord.x < 32.0 ? coverage : 1.0;
            gl_FragColor = vec4(red, green, 0.0, alpha);
        }
        """


class DepthOfFieldPixelTests(TestCase):
    def setUp(self):
        bootstrap()
        if gl_get_version() < (3, 0):
            self.skipTest("Sampling depth requires GL 3.0.")
        self.scene = Builder.load_string("Scene:")
        self.scene.pos = 8, 6
        self.scene.size = 128, 96
        shader = StripeShader("stripes")
        self.addCleanup(shader.destroy)
        self.stage = self.scene.create_screen_stage("main", shader)
        self.addCleanup(self.scene.remove_stage, "main")
        self.stage.view.near = 0.1
        self.stage.view.far = 100
        self.stage.apply_uniform("coverage", 1.0)
        for i, distance in enumerate((1.25, 5.0, 20.0)):
            coords = (distance, float(i % 2)) * 4
            pos = -1, -1 + i * 2 / 3
            quad = Rectangle(pos=pos, size=(2, 2 / 3), tex_coords=coords)
            self.stage.add(quad)
        self.outer = Fbo(size=(168, 128), with_depthbuffer=True)
        with self.outer:
            ClearColor(0, 0, 1, 0.5)
            ClearBuffers(clear_depth=True)
        self.outer.add(self.scene.canvas)
        self.addCleanup(self.outer.remove, self.scene.canvas)

    def draw(self):
        self.outer.ask_update()
        self.outer.draw()
        self.assertEqual(gl.glGetError(), 0)
        image = np.frombuffer(self.outer.pixels, np.uint8).reshape(128, 168, 4)
        x, y = map(int, self.scene.pos)
        w, h = map(int, self.scene.size)
        self.assertTrue(np.all(image[:y, :, 2] == 255))
        return image[y:y + h, x:x + w]

    def check_focus(self, image, sharp):
        for i, band in enumerate(np.array_split(image, 3)):
            red = band[6:-6, 40:104, 0]
            contrast = red.std()
            if i in sharp:
                self.assertGreater(contrast, 125)
            else:
                self.assertLess(contrast, 85)
                self.assertAlmostEqual(red.mean(), 127.5, delta=2)

    def test_near_and_far_blur_preserve_focus_and_silhouettes(self):
        direct = self.draw()
        self.check_focus(direct, {0, 1, 2})
        for tier in ("low", "medium", "high", "ultra"):
            with self.subTest(tier=tier):
                self.stage.set_post_processing(DepthOfField(quality=tier))
                image = self.draw()
                self.check_focus(image, {1})
                np.testing.assert_array_equal(image[32:64], direct[32:64])
                np.testing.assert_array_equal(image[..., 1], direct[..., 1])
                stats = self.scene.renderer.get_stats("main")
                self.assertEqual(stats.passes, 2)
                self.assertEqual(stats.estimated_draw_calls, 1)

    def test_focus_override_tracks_depth_and_can_be_cleared(self):
        effect = DepthOfField(focus_range=0.25)
        self.stage.set_post_processing(effect)
        original = self.draw()
        self.check_focus(original, {1})
        for distance, sharp in ((1.25, 0), (20.0, 2)):
            self.stage.set_focus_distance(distance)
            self.check_focus(self.draw(), {sharp})
        self.stage.set_focus_distance(None)
        np.testing.assert_array_equal(self.draw(), original)
        self.assertEqual(effect.focus_distance, 5.0)

    def test_focus_band_resize_and_shared_orthographic_depth(self):
        effect = DepthOfField(focus_range=4.0)
        self.stage.set_post_processing(SSAO(intensity=0), effect)
        self.check_focus(self.draw(), {0, 1})
        self.scene.size = 143, 109
        self.stage.view.projection = "orthographic"
        self.stage.view.near = 0.5
        self.stage.view.far = 75
        self.check_focus(self.draw(), {0, 1})

    def test_zero_radius_and_premultiplied_coverage(self):
        direct = self.draw()
        self.stage.set_post_processing(DepthOfField(radius=0))
        np.testing.assert_array_equal(self.draw(), direct)
        for alpha in (0.0, 0.5):
            with self.subTest(alpha=alpha):
                self.stage.apply_uniform("coverage", alpha)
                self.stage.set_post_processing(DepthOfField(radius=0))
                original = self.draw()
                self.stage.set_post_processing(DepthOfField())
                image = self.draw()
                self.check_focus(image, {1})
                np.testing.assert_array_equal(image[..., 3], original[..., 3])
                if alpha == 0:
                    clear = original[:, :32]
                    np.testing.assert_array_equal(image[:, :32], clear)
                else:
                    self.assertLess(image[8:24, 8:24, 0].std(), 45)
