"""Render targets must leave a surrounding Kivy framebuffer intact."""

import unittest
from itertools import product
from unittest.mock import patch

from kivy.graphics import Callback, Fbo
from kivy.graphics.opengl import (
    GL_DEPTH_TEST,
    GL_VIEWPORT,
    glDisable,
    glEnable,
    glGetIntegerv,
    glIsEnabled,
    glViewport,
)
from kivy.lang import Builder

from kivyfn.three import Shader
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.views import viewport


def set_depth(enabled):
    if enabled:
        glEnable(GL_DEPTH_TEST)
    else:
        glDisable(GL_DEPTH_TEST)


def state():
    return tuple(glGetIntegerv(GL_VIEWPORT)), bool(glIsEnabled(GL_DEPTH_TEST))


class RenderStateTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.scene.pos = (3, 4)
        self.scene.size = (40, 32)
        self.shader = Shader("depth", THREE_SHADER_PATH / "passes/depth")
        self.addCleanup(self.shader.destroy)
        rect, depth = state()
        self.addCleanup(glViewport, *rect)
        self.addCleanup(set_depth, depth)

    def check_nested(self, stage, rect, frames):
        if not stage.is_screen:
            self.addCleanup(stage.target.texture.delete)
        self.addCleanup(self.scene.remove_stage, stage.name)
        self.assertEqual(stage.target.frame_count, frames)
        outer = Fbo(size=(64, 48), with_depthbuffer=True)
        inside, after = [], []

        def draw(_):
            inside.append(state())
            # Simulate custom GL work, including when setup was a no-op.
            glViewport(0, 0, 8, 8)
            set_depth(not incoming)

        stage.add(Callback(draw))
        outer.add(Callback(lambda _: set_depth(incoming)))
        outer.add(self.scene.canvas)
        outer.add(Callback(lambda _: after.append(state())))
        self.addCleanup(outer.remove, self.scene.canvas)

        for incoming, requested in product((False, True), repeat=2):
            with self.subTest(incoming=incoming, requested=requested):
                inside.clear()
                after.clear()
                stage.depth_test = requested
                outer.ask_update()
                outer.draw()
                self.assertEqual(inside, [(rect, requested)] * frames)
                self.assertEqual(after, [((0, 0, 64, 48), incoming)])

    def test_screen_in_kivy_fbo(self):
        stage = self.scene.create_screen_stage("screen", self.shader)
        self.check_nested(stage, (3, 4, 40, 32), 1)

    def test_texture_in_kivy_fbo(self):
        stage = self.scene.create_texture_2d_stage(
            "flat", self.shader, "color_map", size=16
        )
        self.check_nested(stage, (0, 0, 16, 16), 1)

    def test_cube_in_kivy_fbo(self):
        stage = self.scene.create_texture_cube_stage(
            "cube", self.shader, "cube_map", size=16
        )
        self.check_nested(stage, (0, 0, 16, 16), 6)

    def test_matching_viewport_skips_setup_but_restores_after_draw(self):
        stage = self.scene.create_screen_stage("screen", self.shader)
        self.addCleanup(self.scene.remove_stage, stage.name)
        rect = (3, 4, 40, 32)
        glViewport(*rect)
        with patch.object(viewport, "glViewport", wraps=glViewport) as call:
            for mode in ("apply", "override"):
                with self.subTest(mode=mode):
                    call.reset_mock()
                    if mode == "apply":
                        stage.viewport.apply()
                    else:
                        stage.viewport.override(x=3, y=4, width=40, height=32)
                    call.assert_not_called()
                    glViewport(1, 2, 3, 4)
                    stage.viewport.restore()
                    call.assert_called_once_with(*rect)
                    self.assertEqual(state()[0], rect)
