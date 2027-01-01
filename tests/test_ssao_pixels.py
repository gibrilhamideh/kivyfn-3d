"""Measure occlusion on white planes whose only contrast is in depth."""

from unittest import TestCase

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo, Rectangle
from kivy.graphics import opengl as gl
from kivy.graphics.opengl_utils import gl_get_version
from kivy.lang import Builder

from kivyfn.three import FXAA, SSAO, Shader
from kivyfn.three.bootstrap import bootstrap


class PlaneShader(Shader):
    @property
    def vertex_source(self):
        return """
        attribute vec2 vPosition;
        attribute vec2 vTexCoords0;
        uniform mat4 projection_mat;
        void main() {
            vec4 point = vec4(0.0, 0.0, -vTexCoords0.x, 1.0);
            vec4 clip = projection_mat * point;
            gl_Position = vec4(vPosition * clip.w, clip.zw);
        }
        """

    @property
    def fragment_source(self):
        return """
        #ifdef GL_ES
        precision mediump float;
        #endif
        void main() {
            gl_FragColor = vec4(1.0);
        }
        """


def plane(width, distance):
    coords = (distance, 0) * 4
    return Rectangle(pos=(-1, -0.75), size=(width, 1.5), tex_coords=coords)


class OcclusionPixelTests(TestCase):
    def setUp(self):
        bootstrap()
        if gl_get_version() < (3, 0):
            self.skipTest("Sampling depth requires GL 3.0.")
        self.scene = Builder.load_string("Scene:")
        self.scene.pos = 6, 8
        self.scene.size = 128, 96
        shader = PlaneShader("planes")
        self.addCleanup(shader.destroy)
        self.stage = self.scene.create_screen_stage("main", shader)
        self.addCleanup(self.scene.remove_stage, "main")
        self.stage.view.near = 0.1
        self.stage.view.far = 10
        self.stage.view.fov = 45
        # Draw the nearer half first so the depth test must reject the
        # far surface on the left. Both surfaces are uniformly white.
        self.front = plane(1, 1.8)
        self.stage.add(self.front)
        self.stage.add(plane(2, 2.0))
        self.outer = Fbo(size=(176, 128), with_depthbuffer=True)
        with self.outer:
            ClearColor(0, 0, 1, 0.5)
            ClearBuffers(clear_depth=True)
        self.outer.add(self.scene.canvas)
        self.addCleanup(self.outer.remove, self.scene.canvas)

    def draw(self):
        self.outer.ask_update()
        self.outer.draw()
        self.assertEqual(gl.glGetError(), 0)
        return np.frombuffer(self.outer.pixels, np.uint8).reshape(128, 176, 4)

    def check_step(self, image):
        width, height = map(int, self.scene.size)
        x, y = map(int, self.scene.pos)
        band = image[y + height // 4:y + 3 * height // 4, x:x + width, 0]
        edge = width // 2
        self.assertTrue(np.all(band[:, :edge - 3] >= 254))
        self.assertTrue(np.all(band[:, -10:] >= 254))
        self.assertLess(band[:, edge + 1:edge + 6].mean(), 252)

    def test_occlusion_follows_depth_and_preserves_the_background(self):
        direct = self.draw()
        self.assertTrue(np.all(direct[32:80, 6:134] == 255))
        self.stage.set_post_processing(SSAO())
        shaded = self.draw()
        self.check_step(shaded)
        np.testing.assert_array_equal(shaded[:, :, 3], direct[:, :, 3])
        empty = direct[:, :, 0] == 0
        np.testing.assert_array_equal(shaded[empty], direct[empty])
        self.stage.set_post_processing()
        np.testing.assert_array_equal(self.draw(), direct)

    def test_distant_occluder_and_cleared_depth_leave_no_halo(self):
        direct = self.draw()
        self.stage.set_post_processing(SSAO())
        self.check_step(self.draw())
        self.front.tex_coords = (0.5, 0) * 4
        np.testing.assert_allclose(self.draw(), direct, atol=1)
        self.stage.remove(self.front)
        np.testing.assert_allclose(self.draw(), direct, atol=1)

    def test_tiers_preserve_silhouettes_and_count_full_screen_quads(self):
        for quality in ("low", "medium", "high", "ultra"):
            with self.subTest(quality=quality):
                effect = SSAO(quality=quality)
                self.stage.set_post_processing(effect)
                image = self.draw()
                self.check_step(image)
                # No darkening on the foreground side, up to its last pixel.
                self.assertTrue(np.all(image[44:68, 6:70, 0] >= 254))
                np.testing.assert_array_equal(self.draw(), image)
                stats = self.scene.renderer.get_stats("main")
                self.assertEqual(stats.passes, 1 + effect.passes)
                self.assertEqual(stats.estimated_draw_calls, effect.passes)
                self.assertEqual(stats.triangles, 2 * effect.passes)

    def test_filtered_occlusion_tracks_vertical_position_after_resize(self):
        # A full-height step hides an upside-down mask. Place the caster
        # below the center, then move it above while resizing the viewport.
        self.front.size = (1, 0.36)
        x, y = map(int, self.scene.pos)
        for quality in ("high", "ultra"):
            for extra in ((), (FXAA(),)):
                with self.subTest(quality=quality, fxaa=bool(extra)):
                    self.scene.size = 128, 96
                    effect = SSAO(quality=quality)
                    self.stage.set_post_processing(effect, *extra)
                    for upper in (False, True):
                        if upper:
                            self.scene.size = 149, 107
                        self.front.pos = (-1, 0.28 if upper else -0.64)
                        width, height = map(int, self.scene.size)
                        edge = x + width // 2 + 2
                        band = self.draw()[y:y + height, edge:edge + 5, 0]
                        if upper:
                            band = band[::-1]
                        lo, hi = height // 5, height // 3
                        self.assertLess(band[lo:hi].mean(), 245)
                        self.assertGreater(band[-hi:-lo].mean(), 252)

    def test_thin_occluder_has_a_bounded_halo(self):
        # Two pixels wide, 0.35 units ahead of the white receiving surface.
        self.front.size = (2 / 64, 1.5)
        self.front.pos = (61 / 64 - 1, -0.75)
        self.front.tex_coords = (1.65, 0) * 4
        for quality in ("high", "ultra"):
            self.stage.set_post_processing(SSAO(quality=quality))
            band = self.draw()[44:68, 6:134, 0]
            halo = np.hstack((band[:, 41:61], band[:, 63:83]))
            self.assertGreaterEqual(halo.min(), 235)
            self.assertLess(halo.mean(), 254)

    def test_motion_keeps_contacts_and_limits_single_frame_jumps(self):
        self.stage.set_post_processing(SSAO())
        band = self.draw()[44:68, 70:76, 0]
        self.assertLess(band.mean(), 215)
        self.front.size = (3 / 64, 1.5)
        samples = []
        # Move the shadow caster one pixel per frame. The same background
        # pixels stay visible throughout. Subtract in a signed type.
        for edge in range(56, 65):
            self.front.pos = ((edge - 3) / 64 - 1, -0.75)
            samples.append(self.draw()[44:68, 71:91, 0])
        jumps = np.diff(np.asarray(samples, dtype=np.int16), axis=0)
        self.assertGreater(np.abs(jumps).max(), 0)
        self.assertLess(np.abs(jumps).max(), 18)

    def test_resize_and_projection_change_with_fxaa(self):
        self.stage.set_post_processing(SSAO(), FXAA())
        self.check_step(self.draw())
        self.scene.size = 158, 84
        self.stage.view.near = 1.0
        self.stage.view.far = 100
        self.check_step(self.draw())
        stats = self.scene.renderer.get_stats("main")
        self.assertEqual((stats.passes, stats.estimated_draw_calls), (4, 3))

    def test_orthographic_radius_and_intensity_use_live_settings(self):
        self.stage.view.projection = "orthographic"
        self.stage.view.ortho_size = 2.5
        direct = self.draw()
        self.stage.set_post_processing(SSAO())
        self.check_step(self.draw())
        # The planes are separated by 0.2 scene units along the view axis.
        for effect in (SSAO(radius=0.1), SSAO(intensity=0)):
            self.stage.set_post_processing(effect)
            np.testing.assert_allclose(self.draw(), direct, atol=1)
