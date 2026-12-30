"""Draw into a real Kivy FBO and compare pixels, state and stage lifetime."""

import unittest
from unittest.mock import patch

import numpy as np
from kivy.graphics import Callback, ClearBuffers, ClearColor, Fbo, Rectangle
from kivy.graphics import opengl as gl
from kivy.lang import Builder
from kivy.logger import Logger

from kivyfn.three import (
    FXAA,
    GraphicsCapabilityError,
    PostProcessEffect,
    Shader,
)
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl import post_processing as post
from kivyfn.three.paths import THREE_SHADER_PATH


class EdgeShader(Shader):
    @property
    def vertex_source(self):
        path = THREE_SHADER_PATH / "post/screen.vert"
        return path.read_text(encoding="utf-8")

    @property
    def fragment_source(self):
        return """
        #ifdef GL_ES
        precision highp float;
        #endif
        varying vec2 tex_coord0;
        void main() {
            float x = tex_coord0.x;
            float y = tex_coord0.y;
            float edge = step(0.25 + 0.4 * x, y);
            gl_FragColor = vec4(vec3(edge), 1.0);
        }
        """


def filter_color(expression):
    return PostProcessEffect(
        """
        #ifdef GL_ES
        precision highp float;
        #endif
        varying vec2 tex_coord0;
        uniform sampler2D texture0;
        void main() {
            vec4 pixel = texture2D(texture0, tex_coord0);
            gl_FragColor = %s;
        }
        """ % expression
    )


def state():
    names = (gl.GL_VIEWPORT, gl.GL_FRAMEBUFFER_BINDING, *post._BLEND)
    return (
        [gl.glGetIntegerv(name) for name in names],
        gl.glGetFloatv(gl.GL_COLOR_CLEAR_VALUE),
        gl.glIsEnabled(gl.GL_DEPTH_TEST),
        gl.glIsEnabled(gl.GL_BLEND),
    )


class PostProcessingTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.scene.pos = 7, 5
        self.scene.size = 53, 37
        self.shader = EdgeShader("edge")
        self.stage = self.scene.create_screen_stage("main", self.shader)
        self.addCleanup(self.shader.destroy)
        self.addCleanup(self.scene.remove_stage, "main")
        coords = (0, 0, 1, 0, 1, 1, 0, 1)
        self.quad = Rectangle(pos=(-1, -1), size=(2, 2), tex_coords=coords)
        self.stage.add(self.quad)
        self.outer = Fbo(size=(80, 64), with_depthbuffer=True)
        self.states = []
        with self.outer:
            ClearColor(0, 0, 1, 1)
            ClearBuffers(clear_depth=True)
            Callback(self.record)
        self.outer.add(self.scene.canvas)
        self.outer.add(Callback(self.record))
        self.addCleanup(self.outer.remove, self.scene.canvas)

    def record(self, _):
        self.states.append(state())

    def draw(self):
        self.states.clear()
        self.outer.ask_update()
        self.outer.draw()
        before, after = self.states
        self.assertEqual(before, after)
        self.assertEqual(gl.glGetError(), 0)
        return np.frombuffer(self.outer.pixels, np.uint8).reshape(64, 80, 4)

    def test_edges_are_smoothed_without_filtering_surrounding_pixels(self):
        direct = self.draw()
        self.stage.set_post_processing(FXAA())
        filtered = self.draw()
        y, x = np.where(np.any(filtered != direct, axis=2))
        self.assertGreater(len(x), 10)
        self.assertTrue(np.all((7 <= x) & (x < 60)))
        edge_y = 5 + 37 * (0.25 + (x - 7) * 0.4 / 53)
        self.assertTrue(np.all(abs(y - edge_y) < 3))
        gray = filtered[y, x, 0]
        self.assertTrue(np.all((0 < gray) & (gray < 255)))
        self.assertEqual(tuple(filtered[7, 12]), (0, 0, 0, 255))
        self.assertEqual(tuple(filtered[40, 12]), (255, 255, 255, 255))
        self.stage.set_post_processing()
        np.testing.assert_array_equal(self.draw(), direct)

    def test_order_ping_pong_and_stats(self):
        red = filter_color("vec4(pixel.r, 0.0, 0.0, 1.0)")
        rotate = filter_color("pixel.brga")
        self.stage.set_post_processing(red, rotate, rotate)
        self.assertEqual(tuple(self.draw()[40, 12]), (0, 0, 255, 255))
        self.assertEqual(tuple(self.draw()[8, 12]), (0, 0, 0, 255))
        chain = self.stage.target._chain
        self.assertEqual(len(chain.targets), 2)
        self.stage.set_post_processing(red, rotate, rotate)
        self.assertIs(chain, self.stage.target._chain)
        stats = self.scene.renderer.get_stats("main")
        self.assertEqual((stats.passes, stats.estimated_draw_calls), (4, 3))
        self.assertEqual(stats.triangles, 6)
        self.stage.set_post_processing(red, rotate)
        self.assertEqual(tuple(self.draw()[40, 12]), (0, 255, 0, 255))
        self.stage.set_post_processing()
        self.assertIsNone(self.stage.target._chain)

    def test_resize_only_allocates_once_and_reuses_shader(self):
        self.stage.set_post_processing(FXAA())
        chain = self.stage.target._chain
        program = chain.passes[0][0].shader
        with patch.object(post, "Fbo", wraps=Fbo) as allocate:
            self.draw()
            self.scene.pos = 3, 2
            self.draw()
            allocate.assert_not_called()
            self.scene.size = 65, 44
            image = self.draw()
            self.draw()
            self.assertEqual(allocate.call_count, 1)
            self.assertEqual(tuple(image[45, 67]), (255, 255, 255, 255))
            self.assertEqual(tuple(image[45, 68]), (0, 0, 255, 255))
            self.assertIs(program, chain.passes[0][0].shader)
            texel = chain.passes[0][0]["texel_size"]
            np.testing.assert_allclose(texel, (1 / 65, 1 / 44))

    def test_failure_preserves_active_effects_and_resize_recovers(self):
        direct = self.draw()
        effect = FXAA()
        self.stage.set_post_processing(effect)
        filtered = self.draw()
        with patch.object(post, "Fbo", side_effect=RuntimeError("no FBO")):
            with self.assertRaisesRegex(GraphicsCapabilityError, "no FBO"):
                self.stage.set_post_processing(effect, effect)
            self.assertEqual(self.stage.post_processing, (effect,))
            np.testing.assert_array_equal(self.draw(), filtered)
            self.scene.size = 54, 38
            with patch.object(Logger, "warning") as warning:
                self.draw()
            warning.assert_called_once()
            self.assertIn("no FBO", warning.call_args.args[0])
            self.assertEqual(self.stage.post_processing, ())
        self.scene.size = 53, 37
        np.testing.assert_array_equal(self.draw(), direct)

    def test_toggle_mid_draw_preserves_framebuffer_and_next_draw(self):
        direct = self.draw()
        effect = FXAA()
        toggles = iter(((effect,), ()))

        def toggle(_):
            self.stage.set_post_processing(*next(toggles))

        self.stage.add(Callback(toggle))
        np.testing.assert_array_equal(self.draw(), direct)
        self.assertEqual(self.stage.post_processing, (effect,))
        self.assertFalse(np.array_equal(self.draw(), direct))
        self.assertEqual(self.stage.post_processing, ())

    def test_outer_canvas_does_not_acquire_effect_instructions(self):
        children = list(self.outer.children)
        with self.outer:
            self.stage.set_post_processing(FXAA(), FXAA())
        self.assertEqual(self.outer.children, children)
        self.assertEqual(tuple(self.draw()[40, 12]), (255, 255, 255, 255))

    def test_empty_area_preserves_background_with_blending_disabled(self):
        self.quad.size = (1, 2)
        self.stage.set_post_processing(FXAA())
        enabled = gl.glIsEnabled(gl.GL_BLEND)
        try:
            gl.glDisable(gl.GL_BLEND)
            image = self.draw()
            self.assertEqual(tuple(image[40, 48]), (0, 0, 255, 255))
            self.assertEqual(tuple(image[40, 12]), (255, 255, 255, 255))
        finally:
            if enabled:
                gl.glEnable(gl.GL_BLEND)

    def test_invalid_arguments_and_offscreen_stage(self):
        with self.assertRaises(TypeError):
            self.stage.set_post_processing("fxaa")
        with self.assertRaises(ValueError):
            PostProcessEffect("  ")
        stage = self.scene.create_texture_2d_stage(
            "offscreen", self.shader, "color_map", size=16
        )
        self.addCleanup(stage.target.texture.delete)
        self.addCleanup(self.scene.remove_stage, stage.name)
        with self.assertRaises(TypeError):
            stage.set_post_processing(FXAA())
        self.assertEqual(stage.post_processing, ())
