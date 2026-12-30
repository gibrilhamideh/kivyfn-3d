"""Read back leaf coverage, lighting and shadows on a real GL context."""

from unittest import TestCase

import numpy as np
from kivy.graphics import opengl as gl
from test_pbr import PBRFixture

from kivyfn.three import (
    DirectionalShadowMap,
    InstancedMesh3D,
    Material,
    Object3D,
    get_graphics_capabilities,
)
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.math.vector import Vector3

CLEAR = [255, 0, 255]
GREEN = [0, 255, 0]
DARK = [0, 0, 0]


class MaterialTests(TestCase):
    def test_copy_preserves_and_can_override_foliage_settings(self):
        leaf = Material(
            alpha_mode="mask",
            alpha_cutoff=0.3,
            double_sided=True,
            backlight_factor=1.2,
        )
        self.assertEqual(leaf.copy().uniforms, leaf.uniforms)
        copy = leaf.copy(alpha_cutoff=0, backlight_factor=0)
        self.assertEqual(copy.alpha_cutoff, 0)
        self.assertEqual(copy.backlight_factor, 0)
        self.assertEqual(leaf.alpha_cutoff, 0.3)
        self.assertEqual(leaf.backlight_factor, 1.2)

    def test_invalid_mode_cutoff_and_backlight(self):
        with self.assertRaises(ValueError):
            Material(alpha_mode="blend")
        with self.assertRaises(ValueError):
            Material(alpha_cutoff=-0.01)
        with self.assertRaises(ValueError):
            Material(backlight_factor=-1)


class FoliageTests(PBRFixture):
    def leaf(self):
        # Combined alpha is 0.30 on the left and exactly 0.50 on the right.
        texture = Texture2D.from_pixels(
            size=(2, 1),
            pixels=bytes([0, 255, 0, 153, 0, 255, 0, 255]),
            min_filter="nearest",
            mag_filter="nearest",
        )
        self.addCleanup(texture.delete)
        return Material(
            base_color=[1, 1, 1, 0.5],
            base_color_texture=texture,
            alpha_mode="mask",
            alpha_cutoff=0.5,
            double_sided=True,
        )

    def ambient(self):
        self.stage.apply_uniform("ambient_color", [1, 1, 1])
        self.stage.apply_uniform("light_intensity", 0)

    def check_halves(self, left, right):
        row = self.draw()
        np.testing.assert_allclose(row[15], left, atol=2)
        np.testing.assert_allclose(row[48], right, atol=2)

    def test_alpha_product_cutoff_and_live_edits(self):
        self.ambient()
        mat = self.leaf()
        self.plane.set_material(mat)
        self.check_halves(CLEAR, GREEN)
        mat.alpha_cutoff = 0.25
        self.check_halves(GREEN, GREEN)
        mat.alpha_cutoff = 0.75
        self.check_halves(CLEAR, CLEAR)
        mat.base_color_texture = None
        self.check_halves(CLEAR, CLEAR)
        mat.base_color[3] = 0.75
        self.check_halves([255] * 3, [255] * 3)

    def test_opaque_and_masked_materials_share_a_texture(self):
        self.ambient()
        mat = self.leaf()
        self.mat.base_color_texture = mat.base_color_texture
        self.mat.base_color[3] = 0
        self.assertEqual(self.mat.alpha_mode, "opaque")
        self.assertEqual(self.mat.alpha_cutoff, 0.5)
        self.plane.set_translation(Vector3(-1, 0, 0))
        other = Object3D(self.plane.geometry, mat, tags={"world"})
        other.set_translation(Vector3(1, 0, 0))
        self.scene.root.add_child(other)
        for obj in (self.plane, other):
            obj.set_scale(Vector3(0.5, 1, 1))
        for _ in range(2):
            row = self.draw()
            samples = row[[8, 24, 40, 56]]
            expected = [GREEN, GREEN, CLEAR, GREEN]
            np.testing.assert_allclose(samples, expected, atol=2)

    def test_backface_lighting_is_opt_in(self):
        self.mat.normal_texture = self.texture(230, 128, 204)
        self.stage.apply_uniform("light_direction", [-1, 0, -0.2])
        front = self.draw()[32]
        self.assertGreater(front[0], 100)
        self.plane.rotate_by(180, Vector3(0, 1, 0))
        self.check(DARK)
        self.mat.double_sided = True
        self.check(front)
        self.mat.double_sided = False
        self.check(DARK)

    def test_double_sided_draw_restores_external_culling(self):
        front = self.draw()[32]
        enabled = gl.glIsEnabled(gl.GL_CULL_FACE)
        self.addCleanup(
            gl.glEnable if enabled else gl.glDisable, gl.GL_CULL_FACE
        )
        mode = gl.glGetIntegerv(gl.GL_CULL_FACE_MODE)[0]
        self.addCleanup(gl.glCullFace, mode)
        gl.glCullFace(gl.GL_BACK)
        gl.glEnable(gl.GL_CULL_FACE)
        self.plane.rotate_by(180, Vector3(0, 1, 0))
        self.check(CLEAR)
        self.mat.double_sided = True
        self.check(front)
        self.assertTrue(gl.glIsEnabled(gl.GL_CULL_FACE))
        self.mat.double_sided = False
        self.check(CLEAR)

    def shadows(self, caster, direction=-1):
        self.scene.root.add_child(caster)
        shadows = DirectionalShadowMap(
            self.scene,
            self.stage,
            direction=Vector3(0, 0, direction),
            resolution=64,
            distance=3,
        )
        self.addCleanup(shadows.close)
        return shadows

    def card(self, z):
        obj = Object3D(
            self.plane.geometry, self.leaf(), tags={"shadow_caster"}
        )
        obj.set_translation(Vector3(0, 0, z))
        return obj

    def test_backlight_respects_masked_shadow_from_behind(self):
        self.stage.apply_uniform("light_direction", [0, 0, 1])
        self.assertEqual(self.mat.backlight_factor, 0.0)
        self.check(DARK)
        mat = Material(base_color=[0, 1, 0, 1], backlight_factor=1.0)
        self.plane.set_material(mat)
        lit = self.draw()[15]
        self.assertGreater(lit[1], 100)
        self.assertEqual((lit[0], lit[2]), (0, 0))
        self.shadows(self.card(-2), direction=1)
        self.check_halves(lit, DARK)
        mat.backlight_factor = 0
        self.check_halves(DARK, DARK)

    def test_shadow_pass_restores_base_color_texture_unit(self):
        lit = self.draw()[32]
        shadows = self.shadows(self.card(2))
        slot = shadows.stage.texture_slots["base_color_texture"]
        active = GL.get_int(gl.GL_ACTIVE_TEXTURE)
        self.addCleanup(gl.glActiveTexture, active)
        GL.active_texture(slot)
        previous = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
        self.addCleanup(gl.glBindTexture, gl.GL_TEXTURE_2D, previous)
        self.addCleanup(GL.active_texture, slot)
        sentinel = self.texture(255, 255, 255)
        sentinel.bind_to(slot)
        gl.glActiveTexture(active)
        self.check_halves(lit, DARK)
        self.assertEqual(GL.get_int(gl.GL_ACTIVE_TEXTURE), active)
        GL.active_texture(slot)
        self.assertEqual(GL.get_int(gl.GL_TEXTURE_BINDING_2D), sentinel.id)

    def check_caster(self, caster, mat):
        lit = self.draw()[32]
        self.assertGreater(lit[0], 100)
        self.shadows(caster)
        self.check_halves(lit, DARK)
        mat.alpha_mode = "opaque"
        self.check_halves(DARK, DARK)
        mat.alpha_mode = "mask"
        mat.alpha_cutoff = 0.75
        self.check_halves(lit, lit)
        mat.base_color[3] = 1
        self.check_halves(lit, DARK)

        # A second, untextured caster fills the hole until masking is on.
        plain = Material(base_color=[1, 1, 1, 0.1])
        other = Object3D(self.plane.geometry, plain, tags={"shadow_caster"})
        other.set_translation(Vector3(0, 0, 1))
        self.scene.root.add_child(other)
        self.check_halves(DARK, DARK)
        plain.alpha_mode = "mask"
        self.check_halves(lit, DARK)
        mat.base_color_texture = None
        self.check_halves(DARK, DARK)

    def test_masked_shadow_tracks_material_changes(self):
        caster = self.card(2)
        self.check_caster(caster, caster.material)

    def test_instanced_color_and_shadow_match(self):
        caps = get_graphics_capabilities()
        if not caps.supports_instancing:
            self.skipTest(caps.reason)
        mat = self.leaf()
        mesh = InstancedMesh3D(
            self.plane.geometry, mat, tags={"shadow_caster"}
        )
        mesh.add_instance(Vector3(0, 0, 2))
        self.check_caster(mesh, mat)
        self.assertIsNone(mesh.render_error)
        self.ambient()
        self.plane.visible = False
        mesh.set_material(self.leaf())
        mesh.tag("world")
        self.check_halves(CLEAR, GREEN)
        self.assertIsNone(mesh.render_error)
