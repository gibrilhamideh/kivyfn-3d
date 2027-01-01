"""Verify the depth-tested water pass on a synthetic striped background."""

from unittest import TestCase

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo, Rectangle
from kivy.graphics import opengl as gl
from kivy.graphics.opengl_utils import gl_get_version
from kivy.lang import Builder

from kivyfn.three import Shader, WaterBody, WaterSurface
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.math.vector import Vector3


class WaterChart(Shader):
    @property
    def vertex_source(self):
        return """
        attribute vec2 vPosition;
        attribute vec2 vTexCoords0;
        uniform mat4 projection_mat;
        varying float near_object;
        void main() {
            near_object = vTexCoords0.y;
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
        varying float near_object;
        void main() {
            float stripe = step(2.0, mod(gl_FragCoord.x, 4.0));
            gl_FragColor = vec4(stripe, near_object, 0.0, 1.0);
        }
        """


class WaterPixelTests(TestCase):
    def setUp(self):
        bootstrap()
        if gl_get_version() < (3, 0):
            self.skipTest("Water depth sampling requires GL 3 or GLES 3.")
        self.scene = Builder.load_string("Scene:")
        self.scene.size = 128, 96
        shader = WaterChart("water_chart")
        self.addCleanup(shader.destroy)
        self.stage = self.scene.create_screen_stage("main", shader)
        self.addCleanup(self.scene.remove_stage, "main")
        view = self.stage.view
        view.near, view.far, view.fov = 0.1, 100, 70
        self.eye(0, 1.5)
        # The narrow right edge lies wholly in front of the water.
        for x, w, distance, near in ((-1, 1.75, 8, 0), (0.75, 0.25, 0.4, 1)):
            uv = (distance, near) * 4
            self.stage.add(Rectangle(pos=(x, -1), size=(w, 2), tex_coords=uv))
        # Negative depth on the left, positive on the right.
        field = np.full((17, 25), 3.0)
        field[:, :12] = -3.0
        self.body = WaterBody(field, origin=(-12, -12))
        self.outer = Fbo(size=(128, 96), with_depthbuffer=True)
        with self.outer:
            ClearColor(0, 0, 0, 1)
            ClearBuffers(clear_depth=True)
        self.outer.add(self.scene.canvas)
        self.addCleanup(self.outer.remove, self.scene.canvas)

    def eye(self, x, y):
        self.stage.view.set_look_at(Vector3(x, y, 0), Vector3(x, y, -1))

    def draw(self):
        self.stage.ask_update()
        self.outer.ask_update()
        self.outer.draw()
        rgba = np.frombuffer(self.outer.pixels, np.uint8).reshape(96, 128, 4)
        self.assertEqual(gl.glGetError(), 0)
        return rgba.astype(np.int16)

    def test_surface_skips_land_sky_and_foreground(self):
        dry = self.draw()
        self.assertGreater(dry[:, :108, 0].std(), 125)
        self.assertTrue(np.all(dry[:, 114:, 1] == 255))
        for tier in ("low", "medium", "high", "ultra"):
            with self.subTest(tier=tier):
                effect = WaterSurface(self.body, quality=tier)
                self.stage.set_post_processing(effect)
                wet = self.draw()
                np.testing.assert_array_equal(wet[52:], dry[52:])
                np.testing.assert_array_equal(wet[:, :18], dry[:, :18])
                np.testing.assert_array_equal(wet[:, 114:], dry[:, 114:])
                self.assertGreater(wet[4:27, 70:106, 2].mean(), 20)
                stats = self.scene.renderer.get_stats("main")
                self.assertEqual(stats.passes, 2)

    def test_time_and_refraction_change_submerged_stripes(self):
        effect = WaterSurface(self.body, waves=0.16, refraction=False)
        self.stage.set_post_processing(effect)
        still = self.draw()
        effect = WaterSurface(self.body, waves=0.16)
        self.stage.set_post_processing(effect)
        bent = self.draw()
        effect.state.tick(0.45)
        later = self.draw()
        for other in (still, later):
            delta = np.abs(bent[5:26, 70:104, 0] - other[5:26, 70:104, 0])
            self.assertGreater(delta.mean(), 3)
            np.testing.assert_array_equal(other[52:], bent[52:])

    def test_underwater_absorption_stops_outside_basin(self):
        dry = self.draw()
        self.stage.set_post_processing(WaterSurface(self.body))
        self.eye(2, -1)
        submerged = self.draw()
        self.assertLess(submerged[40:52, 24:104, 0].mean(), 55)
        self.assertGreater(submerged[40:52, 24:104, 2].mean(), 20)
        self.eye(40, -1)
        np.testing.assert_array_equal(self.draw(), dry)

    def test_rain_crosses_cell_boundaries_and_expires_without_a_wake(self):
        self.eye(2, 1.5)
        effect = WaterSurface(self.body, waves=0, foam=0)
        effect.state.overcast = 1
        self.stage.set_post_processing(effect)
        dry = self.draw()
        eye = Vector3(2, 1.5, 0)
        effect.state.rain.add([[2, 0, -3], [4.5, 0, -3], [-1, 0, -3]], eye)
        effect.state.tick(0.1)
        early = self.draw()
        effect.state.tick(0.18)
        later = self.draw()
        delta = later - dry
        # The contact is on a grid corner. Its ring must span all four
        # adjacent cells instead of being clipped at the grid boundary.
        for region in (delta[:, 54:64, 2], delta[:, 64:74, 2]):
            self.assertGreater(region.max(), 24)
        self.assertGreater(np.abs(early - later).max(), 20)
        np.testing.assert_array_equal(later[:, :18], dry[:, :18])
        np.testing.assert_array_equal(later[:, 114:], dry[:, 114:])
        self.assertFalse(effect.state.ripples.active_count)
        effect.state.tick(1.0)
        np.testing.assert_array_equal(self.draw(), dry)
