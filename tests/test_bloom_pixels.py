"""Exercise bloom with one off-center warm source in a real Kivy FBO."""

from unittest import TestCase

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo, Rectangle
from kivy.graphics import opengl as gl
from kivy.graphics.opengl_utils import gl_get_version
from kivy.lang import Builder

from kivyfn.three import FXAA, SSAO, Bloom, Shader
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.paths import THREE_SHADER_PATH


class LampShader(Shader):
    @property
    def vertex_source(self):
        path = THREE_SHADER_PATH / "post/screen.vert"
        return path.read_text(encoding="utf-8")

    @property
    def fragment_source(self):
        return """
        #ifdef GL_ES
        precision mediump float;
        #endif
        varying vec2 tex_coord0;
        uniform vec3 lamp;
        uniform float fringe;
        void main() {
            vec2 d = abs(tex_coord0 - lamp.xy);
            float mask = 1.0 - step(0.0625, max(d.x, d.y));
            vec3 rgb = vec3(1.0, 0.65, 0.16) * lamp.z * mask;
            float alpha = tex_coord0.x < 0.1875 ? fringe : 1.0;
            gl_FragColor = vec4(rgb, alpha);
        }
        """


class BloomPixelTests(TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.scene.pos = 7, 5
        self.scene.size = 128, 96
        shader = LampShader("lamp")
        self.addCleanup(shader.destroy)
        self.stage = self.scene.create_screen_stage("main", shader)
        self.addCleanup(self.scene.remove_stage, "main")
        coords = (0, 0, 1, 0, 1, 1, 0, 1)
        quad = Rectangle(pos=(-1, -1), size=(2, 2), tex_coords=coords)
        self.stage.add(quad)
        self.stage.apply_uniform("lamp", [0.25, 0.25, 1.0])
        self.stage.apply_uniform("fringe", 1.0)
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
        image = np.frombuffer(self.outer.pixels, np.uint8).reshape(128, 176, 4)
        x, y = map(int, self.scene.pos)
        w, h = map(int, self.scene.size)
        self.assertTrue(np.all(image[:, :x, 2] == 255))
        self.assertTrue(np.all(image[y + h:, :, 2] == 255))
        return image[y:y + h, x:x + w]

    def check_halo(self, image):
        # The lamp fills the middle half of the lower-left quadrant.
        h, w = image.shape[:2]
        x, y = round(w * 5 / 16) + 1, h // 4
        halo = image[y - 2:y + 2, x:x + 3, :3].mean(axis=(0, 1))
        self.assertGreater(halo[0], halo[1])
        self.assertGreater(halo[1], halo[2])
        self.assertGreater(halo[0], 3)
        mirror = image[::-1, :, 0][y - 2:y + 2, x:x + 3]
        self.assertLess(mirror.mean(), 0.1 * halo[0])
        self.assertGreater(image[y, w // 4, 0], 250)

    def test_direction_color_and_pass_counts_for_each_quality(self):
        direct = self.draw()
        self.assertFalse(direct[24, 41:44, 0].any())
        for quality in ("low", "medium", "high", "ultra"):
            with self.subTest(quality=quality):
                effect = Bloom(quality=quality, threshold=0.3)
                self.stage.set_post_processing(effect)
                self.check_halo(self.draw())
                stats = self.scene.renderer.get_stats("main")
                self.assertEqual(stats.passes, 1 + effect.passes)
                self.assertEqual(stats.estimated_draw_calls, effect.passes)
                self.assertEqual(stats.triangles, 2 * effect.passes)
        self.stage.set_post_processing()
        np.testing.assert_array_equal(self.draw(), direct)

    def test_threshold_and_intensity(self):
        self.stage.apply_uniform("lamp", [0.25, 0.25, 0.5])
        direct = self.draw()
        zero = Bloom(intensity=0, threshold=0.1)
        for effect in (zero, Bloom(threshold=0.95)):
            self.stage.set_post_processing(effect)
            np.testing.assert_allclose(self.draw(), direct, atol=1)
        halos = []
        for intensity in (0.5, 1.5):
            effect = Bloom(threshold=0.1, intensity=intensity)
            self.stage.set_post_processing(effect)
            halos.append(self.draw()[20:28, 40:46, 0].mean())
        self.assertGreater(halos[0], 1)
        self.assertGreater(halos[1], halos[0])

    def test_radius_changes_halo_reach_and_edges_do_not_wrap(self):
        reach = []
        for radius in (0.5, 2.0):
            effect = Bloom(threshold=0.2, radius=radius)
            self.stage.set_post_processing(effect)
            band = self.draw()[20:28, 40:, 0].mean(axis=0)
            reach.append(np.average(np.arange(len(band)), weights=band))
        self.assertGreater(reach[1], reach[0])
        self.stage.apply_uniform("lamp", [0.0, 0.0, 1.0])
        self.stage.set_post_processing(Bloom(threshold=0.2, quality="low"))
        corner = self.draw()[..., 0]
        self.assertGreater(corner[2, 8], 3)
        self.assertFalse(corner[-3:].any())
        self.assertFalse(corner[:, -3:].any())

    def test_translucent_and_empty_pixels_preserve_coverage(self):
        for alpha in (0.0, 0.5):
            self.stage.apply_uniform("fringe", alpha)
            self.stage.set_post_processing(Bloom(intensity=0))
            direct = self.draw()
            self.stage.set_post_processing(Bloom(threshold=0.3))
            lit = self.draw()
            np.testing.assert_array_equal(lit[..., 3], direct[..., 3])
            if alpha == 0:
                np.testing.assert_array_equal(lit[:, :24], direct[:, :24])
            else:
                self.assertGreater(lit[24, 23, 0], 0)
                self.assertLess(lit[24, 23, 0], lit[24, 40, 0])

    def test_odd_resize_with_antialiasing_and_occlusion(self):
        chains = [(Bloom(threshold=0.3), FXAA())]
        if gl_get_version() >= (3, 0):
            chains.append((SSAO(), *chains[0]))
        for chain in chains:
            with self.subTest(occlusion=len(chain) == 3):
                self.scene.size = 128, 96
                self.stage.set_post_processing(*chain)
                self.check_halo(self.draw())
                self.scene.size = 153, 111
                resized = self.draw()
                self.check_halo(resized)
                np.testing.assert_array_equal(self.draw(), resized)
                stats = self.scene.renderer.get_stats("main")
                passes = sum(effect.passes for effect in chain)
                self.assertEqual(stats.passes, 1 + passes)
                self.assertEqual(stats.estimated_draw_calls, passes)
