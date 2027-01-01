"""Compare actual skinned PBR pixels with rigid references."""

from dataclasses import replace
from functools import partial
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from kivy.graphics import Callback
from kivy.graphics import opengl as gl
from test_pbr import PBRFixture, tinted
from test_skinning import make_model

from kivyfn.three import (
    DirectionalShadowMap,
    GraphicsCapabilityError,
    InstancedMesh3D,
    Material,
    PBRShader,
    get_graphics_capabilities,
)
from kivyfn.three.assets.geometry import Geometry
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3
from kivyfn.three.primitives import Plane
from kivyfn.three.render import skinning
from kivyfn.three.render import stage as rs
from kivyfn.three.skinning.skinned_mesh import SkinnedMesh3D


def weighted(mesh, weights=(1, 0, 0, 0)):
    rows = mesh.vertices.reshape(-1, mesh.stride)
    influences = [1, 0, 1, 0, *weights]
    channels = np.tile(np.float32(influences), (len(rows), 1))
    return Geometry(
        fmt=[
            *mesh.fmt,
            (b"v_joints", 4, "float"),
            (b"v_weights", 4, "float"),
        ],
        vertices=np.column_stack((rows, channels)).ravel(),
        indices=mesh.indices,
        has_colors=mesh.has_colors,
        has_tangents=mesh.has_tangents,
        has_skin=True,
    )


class SkinningLimits(TestCase):
    def test_capacity_is_explicit_and_off_by_default(self):
        self.assertNotIn("joint_matrices", PBRShader().vertex_source)
        for value in (True, -1, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                PBRShader(max_joints=value)

    def test_unusable_vertices_and_excess_joints(self):
        shader = PBRShader(max_joints=2)
        plane = Plane().geometry
        with self.assertRaisesRegex(ValueError, "requires vec4"):
            shader.validate_skin(plane, 2)
        mesh = weighted(plane)
        with self.assertRaisesRegex(ValueError, "max_joints"):
            shader.validate_skin(mesh, 3)
        with self.assertRaisesRegex(ValueError, "indices"):
            shader.validate_skin(mesh, 1)
        for column, value in ((-1, -1), (-3, np.nan), (-6, 0.5), (-8, 2)):
            with self.subTest(column=column, value=value):
                mesh = weighted(plane)
                mesh.vertices[column] = value
                with self.assertRaises(ValueError):
                    shader.validate_skin(mesh, 2)


class SkinnedPBRTests(PBRFixture):
    shader_factory = partial(PBRShader, vertex_colors=True, max_joints=2)

    def actor(self, geometry, material=None):
        model = make_model()
        body = SkinnedMesh3D(
            geometry, material or self.mat, tags={"world", "shadow_caster"}
        )
        model.attach_skinned_mesh(body)
        model.add_child(body)
        self.scene.root.add_child(model)
        return model, body

    def test_stage_rejects_excess_capacity_before_registration(self):
        with patch.object(skinning, "_vertex_vectors", return_value=128):
            PBRShader(max_joints=27).require_capacity()
            with self.assertRaisesRegex(GraphicsCapabilityError, "27"):
                self.scene.create_screen_stage("big", PBRShader(max_joints=28))
            self.assertIsNone(self.scene.stages.registry.get("big"))

    def test_late_stage_rejects_overflow_and_can_retry(self):
        self.actor(weighted(Plane().geometry))
        self.scene.renderer.flush()
        make = self.scene.create_screen_stage
        with self.assertRaisesRegex(ValueError, "max_joints"):
            make("late", PBRShader(max_joints=1), tags={"world"})
        self.assertIsNone(self.scene.stages.registry.get("late"))
        make("late", PBRShader(max_joints=2), tags={"world"})
        self.addCleanup(self.scene.remove_stage, "late")
        self.draw()

    def test_insufficient_attribute_slots_preserve_the_base_program(self):
        caps = replace(get_graphics_capabilities(), max_vertex_attribs=8)
        shader = self.stage.shader
        self.assertEqual(shader.vertex_attributes, 7)
        with (
            patch.object(rs, "get_graphics_capabilities", return_value=caps),
            self.assertRaisesRegex(GraphicsCapabilityError, "10"),
        ):
            self.stage.acquire_instancing(object())
        self.assertEqual(self.stage.program.vs, shader.vertex_source)
        self.assertGreater(self.draw()[32, 0], 100)

    def test_rigid_draws_clear_stale_skin_attributes_in_both_passes(self):
        self.plane.tag("shadow_caster")
        shadows = DirectionalShadowMap(
            self.scene, self.stage, direction=Vector3(0, 0, -1), resolution=64
        )
        self.addCleanup(shadows.close)
        slots, observed = [], []

        def prime(_):
            program = gl.glGetIntegerv(gl.GL_CURRENT_PROGRAM)[0]
            slots.clear()
            for name in (b"v_joints", b"v_weights"):
                slot = gl.glGetAttribLocation(program, name)
                slots.append(slot)
                gl.glEnableVertexAttribArray(slot)

        def check(_):
            for slot in slots:
                state = gl.GL_VERTEX_ATTRIB_ARRAY_ENABLED
                observed.append(gl.glGetVertexAttribiv(slot, state))
                gl.glDisableVertexAttribArray(slot)

        for target in (self.stage.target, shadows.stage.target):
            target.texture_group.insert(0, Callback(prime))
            target.render_group.insert(0, Callback(check))
        self.draw()
        self.draw()
        self.assertEqual(observed, [0] * 8)

    def test_same_skin_mesh_keeps_its_weights_between_frames(self):
        self.plane.visible = False
        geometry = Plane(1, 2, "xy").geometry
        model, _ = self.actor(weighted(geometry, (0, 1, 0, 0)))
        for direction in (-1, 1, -1):
            model.set_bone_translation(1, Vector3(direction, 2, 0))
            row = self.draw()
            self.assertGreater(row[32 + direction * 16, 1], 100)
            self.assertEqual(row[32, 1], 0)

    def test_weighted_offset_color_and_matching_shadow_after_retag(self):
        lit = self.draw()[32]
        plane = Plane(1, 2, "xy")
        colors = tinted(plane.geometry, [0, 1, 0])
        model, body = self.actor(weighted(colors, (1, 2, 1, 2)))
        model.set_translation(Vector3(-1, 0, 1))
        # Mesh-local placement must cancel with the inverse in its palette.
        body.set_translation(Vector3(1, 0, 0))
        left, right = (16, 48)
        row = self.draw()
        self.assertGreater(row[left, 1], 100)
        self.assertLess(row[left, 0], 40)
        np.testing.assert_allclose(row[right], lit, atol=2)
        shadows = DirectionalShadowMap(
            self.scene,
            self.stage,
            direction=Vector3(0, 0, -1),
            resolution=96,
            distance=3,
        )
        self.addCleanup(shadows.close)
        body.untag("world")
        row = self.draw()
        np.testing.assert_allclose(row[left], 0, atol=2)
        np.testing.assert_allclose(row[right], lit, atol=2)
        # The second bone contributes 2/3 of the 3-unit displacement.
        model.set_bone_translation(1, Vector3(3, 2, 0))
        row = self.draw()
        np.testing.assert_allclose(row[left], lit, atol=2)
        np.testing.assert_allclose(row[right], 0, atol=2)
        body.tag("world")
        self.stage.shader.reload()
        row = self.draw()
        np.testing.assert_allclose(row[left], lit, atol=2)
        self.assertGreater(row[right, 1], 100)
        self.assertLess(row[right, 0], 40)

    def test_deformed_normal_and_mirrored_tangent_match_rigid_pose(self):
        rotation = Quaternion.from_axis_angle(Vector3(0, 1, 0), 45)
        scale = Vector3(-1.8, 1, 0.7)
        self.stage.apply_uniform("light_direction", [-0.9, -0.8, -0.4])
        self.plane.set_rotation(rotation)
        self.plane.set_scale(scale)
        plain = self.draw()[32]
        self.mat.normal_texture = self.texture(160, 220, 217)
        mapped = self.draw()[32]
        self.assertGreater(abs(int(mapped[0]) - int(plain[0])), 4)
        self.plane.visible = False
        model, _ = self.actor(weighted(self.plane.geometry))
        # The first bone pivots at x=1 before its inverse bind transform.
        model.set_bone_translation(0, Vector3.zero())
        model.set_bone_scale(0, scale)
        model.set_bone_rotation(0, rotation)
        self.check(mapped)
        self.mat.normal_texture = None
        self.check(plain)

    def test_oblique_normals_follow_inverse_transpose(self):
        geometry = self.plane.geometry
        rows = geometry.vertices.reshape(-1, geometry.stride)
        rows[:, 3:6] = np.float32([1, 0, 1]) / np.sqrt(2)
        scale = Vector3(4, 1, 1)
        self.plane.set_scale(scale)
        lit = self.draw()[32]
        self.plane.visible = False
        model, _ = self.actor(weighted(geometry))
        self.assertLess(self.draw()[32, 0], lit[0] - 10)
        model.set_bone_scale(0, scale)
        self.check(lit)

    def test_zero_weight_vertices_keep_their_input_position(self):
        lit = self.draw()[32]
        self.plane.visible = False
        model, _ = self.actor(weighted(self.plane.geometry, (0, 0, 0, 0)))
        model.set_bone_translation(0, Vector3(9, 0, 0))
        self.check(lit)

    def test_instancing_and_independent_palettes_share_one_stage(self):
        caps = get_graphics_capabilities()
        if not caps.supports_instancing or caps.max_vertex_attribs < 10:
            self.skipTest("Skinned PBR with instancing needs 10 attributes.")
        self.stage.apply_uniform("light_intensity", 0)
        self.stage.apply_uniform("ambient_color", [1, 1, 1])
        white = [255, 255, 255]
        geometry = Plane(0.7, 2, "xy").geometry
        red = Material(base_color=[1, 0, 0, 1])
        blue = Material(base_color=[0, 0, 1, 1])
        a, _ = self.actor(weighted(geometry), red)
        b, _ = self.actor(weighted(geometry), blue)
        a.set_bone_translation(0, Vector3(0, 0, 1))
        b.set_bone_translation(0, Vector3(2, 0, 1))
        group = InstancedMesh3D(geometry, blue, tags={"world"})
        group.add_instance(Vector3(0, 0, 1))
        self.scene.root.add_child(group)
        for _ in range(2):
            row = self.draw()
            self.assertIsNone(group.render_error)
            samples = row[[4, 16, 32, 48, 60]]
            expected = [white, [255, 0, 0], [0, 0, 255], [0, 0, 255], white]
            np.testing.assert_allclose(samples, expected, atol=2)
