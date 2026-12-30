"""Verify slot ownership, failure recovery and independent stage settings."""

from unittest.mock import patch

import numpy as np
from kivy.graphics import opengl as gl
from kivyfn.three import DirectionalShadowMap, GraphicsCapabilityError
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.math.vector import Vector3
from test_environment_render import constant
from test_pbr import PBRFixture


class EnvironmentBindingTests(PBRFixture):
    def setUp(self):
        super().setUp()
        self.get_int = GL.get_int
        self.units = 8
        mock = patch.object(GL, "get_int", side_effect=self.get_limit)
        mock.start()
        self.addCleanup(mock.stop)
        self.env = constant([0.3, 0.4, 0.9])

    def get_limit(self, name):
        if name == gl.GL_MAX_TEXTURE_IMAGE_UNITS:
            return self.units
        return self.get_int(name)

    def test_exhaustion_preserves_existing_shadows(self):
        stage = self.stage
        self.units = 7
        shadows = DirectionalShadowMap(
            self.scene, stage, direction=Vector3(0, 0, -1), resolution=32
        )
        before = self.draw()
        with self.assertRaises(GraphicsCapabilityError):
            stage.set_environment(self.env)
        self.assertIs(stage.shadow_map, shadows)
        self.assertIsNone(stage.environment)
        self.assertEqual(stage.used_texture_slots(), set(range(1, 7)))
        np.testing.assert_array_equal(before, self.draw())

    def test_eight_units_and_shader_reload(self):
        stage = self.stage
        stage.set_environment(self.env)
        shadows = DirectionalShadowMap(
            self.scene, stage, direction=Vector3(0, 0, -1), resolution=32
        )
        self.assertEqual(stage.used_texture_slots(), set(range(1, 8)))
        self.assertEqual(stage.target.environment_slot, 6)
        self.assertEqual(stage.target.shadow_slot, 7)
        with self.assertRaises(ValueError):
            stage.bind_texture(
                uniform="bad", texture=self.texture(1, 2, 3), slot=6
            )
        before = self.draw()
        stage.shader.reload()
        np.testing.assert_array_equal(before, self.draw())
        stage.set_environment(None)
        self.assertNotIn(6, stage.used_texture_slots())
        shadows.close()
        self.assertEqual(stage.used_texture_slots(), set(range(1, 6)))

    def test_failed_link_or_upload_rolls_back(self):
        stage = self.stage
        before = self.draw()
        shader = stage.shader
        fail = RuntimeError("simulated shader failure")
        with patch.object(shader, "environment_source", side_effect=fail):
            with self.assertRaises(GraphicsCapabilityError):
                stage.set_environment(self.env)
        self.assertIsNone(stage.environment)
        self.assertIsNone(stage.target.environment_slot)
        np.testing.assert_array_equal(self.draw(), before)
        stage.set_environment(self.env)
        lit = self.draw()
        with patch.object(Texture2D, "from_pixels", side_effect=fail):
            with self.assertRaises(GraphicsCapabilityError):
                stage.set_environment(constant([1, 0, 0]))
        self.assertIs(stage.environment, self.env)
        np.testing.assert_array_equal(self.draw(), lit)

    def test_reuse_updates_without_recompiling_and_stage_cleanup(self):
        stage = self.stage
        stage.set_environment(self.env)
        other = self.scene.create_screen_stage("other", stage.shader)
        try:
            other.set_environment(self.env)
            texture = other._environment.binding.texture
            first = stage._environment.binding.texture
            self.assertNotEqual(first.id, texture.id)
            revision = stage.shader_revision
            stage.environment_intensity = 2
            stage.environment_rotation = -90
            stage.set_environment(self.env)
            self.assertIs(stage._environment.binding.texture, first)
            stage.set_environment(constant([0.1, 0.2, 0.3]))
            self.assertEqual(first.id, 0)
            self.assertEqual(revision, stage.shader_revision)
            self.assertEqual(other.environment_intensity, 1)
            self.assertEqual(other.environment_rotation, 0)
        finally:
            self.scene.remove_stage("other")
        self.assertEqual(texture.id, 0)
        self.assertIsNone(other.environment)
        self.draw()

    def test_enclosing_canvas_retains_its_texture_bindings(self):
        stage = self.stage
        stage.set_environment(self.env)
        DirectionalShadowMap(
            self.scene, stage, direction=Vector3(0, 0, -1), resolution=32
        )
        old = self.get_int(gl.GL_ACTIVE_TEXTURE)
        textures = {6: self.texture(0, 0, 1), 7: self.texture(0, 1, 0)}
        previous = {}
        try:
            for slot, texture in textures.items():
                GL.active_texture(slot)
                previous[slot] = self.get_int(gl.GL_TEXTURE_BINDING_2D)
                GL.bind_texture(gl.GL_TEXTURE_2D, texture.id)
            GL.active_texture(0)
            self.draw()
            for slot, texture in textures.items():
                GL.active_texture(slot)
                value = self.get_int(gl.GL_TEXTURE_BINDING_2D)
                self.assertEqual(value, texture.id)
        finally:
            for slot, name in previous.items():
                GL.active_texture(slot)
                GL.bind_texture(gl.GL_TEXTURE_2D, name)
            gl.glActiveTexture(old)

    def test_validate_before_rendering(self):
        with self.assertRaises(TypeError):
            self.stage.set_environment(self.env.size)
        for value in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                self.stage.environment_intensity = value
        with self.assertRaises(ValueError):
            self.stage.environment_rotation = np.inf
        self.assertEqual(self.stage.environment_intensity, 1)
        self.assertEqual(self.stage.environment_rotation, 0)
