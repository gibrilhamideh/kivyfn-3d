"""Exercise the light grid with real PBR draws and texture slot limits."""

from unittest.mock import patch

import numpy as np
from kivy.graphics import opengl as gl
from kivyfn.three import (
    DirectionalShadowMap,
    GraphicsCapabilityError,
    IrradianceVolume,
)
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.math.vector import Vector3
from test_environment_render import constant
from test_pbr import PBRFixture


def volume(rgb):
    values = np.full((2, 2, 2, 6, 3), rgb, float)
    return IrradianceVolume(values, minimum=(-2, -2, -2), maximum=(2, 2, 2))


class IrradianceRenderTests(PBRFixture):
    def setUp(self):
        super().setUp()
        self.stage.apply_uniform("light_intensity", 0)

    def test_three_axes_and_one_cell_fade(self):
        # +Z receives independent gradients on X, Y and Z. The center of
        # the FBO falls halfway across the grid in all three dimensions.
        values = np.zeros((2, 2, 3, 6, 3))
        values[:, :, 1:, 4, 0] = 0.5
        values[1, :, :, 4, 1] = 1
        values[:, 1, :, 4, 2] = 1
        grid = IrradianceVolume(
            values, minimum=(-0.8, -2, -1), maximum=(0.8, 2, 1)
        )
        self.stage.set_irradiance(grid)
        row = self.draw()
        np.testing.assert_allclose(row[32], [184, 185, 184], atol=3)
        np.testing.assert_array_equal(row[[0, -1]], 0)
        self.assertTrue(0 < row[51, 0] < row[44, 0])
        self.assertLess(row[19, 0], 55)
        self.assertGreater(row[19, 2], 180)
        self.plane.set_translation(Vector3(0, 0, 1))
        self.check([184, 185, 250])

    def test_faces_follow_mapped_normals(self):
        values = np.zeros((2, 2, 2, 6, 3))
        values[..., 0, 0] = 1
        values[..., 1, 1] = 1
        values[..., 4, 2] = 1
        grid = IrradianceVolume(
            values, minimum=(-1, -1, -1), maximum=(1, 1, 1)
        )
        self.stage.set_irradiance(grid)
        self.check([0, 0, 250])
        self.mat.normal_texture = self.texture(255, 128, 255)
        self.check([184, 0, 184])
        self.mat.normal_texture = self.texture(0, 128, 255)
        self.check([0, 184, 184])

    def test_baked_patch_lights_only_the_facing_surface(self):
        grid = IrradianceVolume.bake(
            [[0, 0, 1]], [[0, 0, -1]], [[1, 0, 0]], [np.pi],
            minimum=(-1, -1, -1), maximum=(1, 1, 1), resolution=(3, 3, 3),
        )
        self.stage.set_irradiance(grid)
        self.assertGreater(self.draw()[32, 0], 175)
        self.mat.normal_texture = self.texture(128, 128, 0)
        self.check([0, 0, 0])

    def test_only_diffuse_bounce_is_added(self):
        stage = self.stage
        stage.set_irradiance(volume([0, 0.5, 0]))
        self.mat.emissive_factor = [1, 0, 0]
        self.check([255, 184, 0])
        self.mat.metallic_factor = 1
        self.check([255, 0, 0])
        self.mat.metallic_factor = 0
        self.mat.occlusion_texture = self.texture(0, 255, 255)
        self.check([255, 0, 0])
        self.mat.occlusion_texture = None
        stage.set_environment(constant([0, 0, 0.5]))
        self.assertGreater(self.draw()[32, 2], 175)
        stage.set_environment(None)
        self.check([255, 184, 0])
        stage.set_irradiance(None)
        self.check([255, 0, 0])

    def test_shadow_toggles_reload_and_replacement(self):
        stage = self.stage
        stage.set_irradiance(volume([2, 0, 0]))
        revision = stage.shader_revision
        first = stage._irradiance.binding.texture
        stage.irradiance_intensity = 0.25
        self.check([184, 0, 0])
        stage.set_irradiance(volume([0, 2, 0]))
        self.assertEqual(stage.shader_revision, revision)
        self.assertEqual(first.id, 0)
        shadows = DirectionalShadowMap(
            self.scene, stage, direction=Vector3(0, 0, -1), resolution=32
        )
        self.check([0, 184, 0])
        stage.shader.reload()
        self.check([0, 184, 0])
        shadows.close()
        self.check([0, 184, 0])
        stage.set_irradiance(None)
        self.assertIsNone(stage.target.irradiance_slot)
        self.assertNotIn("uniform sampler2D kfn_probes", stage.program.fs)
        self.check([0, 0, 0])

    def test_slot_exhaustion_and_link_failure_keep_the_sky(self):
        stage = self.stage
        stage.set_environment(constant([0, 0, 0.5]))
        before = self.draw()
        grid = volume([1, 0, 0])
        get = GL.get_int

        def limit(name):
            return 7 if name == gl.GL_MAX_TEXTURE_IMAGE_UNITS else get(name)

        with patch.object(GL, "get_int", side_effect=limit):
            with self.assertRaises(GraphicsCapabilityError):
                stage.set_irradiance(grid)
        fail = RuntimeError("simulated shader failure")
        with patch.object(stage.shader, "irradiance_source", side_effect=fail):
            with self.assertRaises(GraphicsCapabilityError):
                stage.set_irradiance(grid)
        self.assertIsNone(stage.irradiance)
        self.assertEqual(stage.used_texture_slots(), set(range(1, 7)))
        np.testing.assert_array_equal(self.draw(), before)
        stage.set_irradiance(grid)
        lit = self.draw()
        with patch.object(Texture2D, "from_pixels", side_effect=fail):
            with self.assertRaises(GraphicsCapabilityError):
                stage.set_irradiance(volume([0, 1, 0]))
        self.assertIs(stage.irradiance, grid)
        np.testing.assert_array_equal(self.draw(), lit)

    def test_validate_and_release_stage(self):
        stage = self.stage
        for value in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                stage.irradiance_intensity = value
        with self.assertRaises(TypeError):
            stage.set_irradiance(object())
        other = self.scene.create_screen_stage("other", stage.shader)
        grid = volume([1, 0, 0])
        try:
            other.set_irradiance(grid)
            texture = other._irradiance.binding.texture
            other.set_irradiance(grid)
            self.assertIs(texture, other._irradiance.binding.texture)
            self.assertIsNone(stage.irradiance)
        finally:
            self.scene.remove_stage("other")
        self.assertEqual(texture.id, 0)
        self.assertIsNone(other.irradiance)

    def test_reload_rebuilds_or_removes_only_the_volume(self):
        stage = self.stage
        sky = constant([0, 0, 0.5])
        stage.set_environment(sky)
        baseline = self.draw()
        stage.set_irradiance(volume([1, 0, 0]))
        before = self.draw()
        probes = stage._irradiance
        # Simulate a lost name without leaking the test context's texture.
        probes.binding.texture.delete()
        probes._reload()
        np.testing.assert_array_equal(self.draw(), before)
        probes.binding.texture.delete()
        fail = RuntimeError("simulated lost sampler")
        with patch.object(Texture2D, "from_pixels", side_effect=fail):
            probes._reload()
        self.assertIsNone(stage.irradiance)
        self.assertIs(stage.environment, sky)
        np.testing.assert_array_equal(self.draw(), baseline)
