"""Skin palettes must follow the current scene, even between pose samples."""

import unittest
from unittest.mock import patch

import numpy as np
from kivy.lang import Builder

from kivyfn.three import Material, Node3D, Shader
from kivyfn.three.animations.binding import AnimationBinding
from kivyfn.three.animations.channel import AnimationChannel
from kivyfn.three.animations.clip import AnimationClip
from kivyfn.three.animations.controller import AnimationController
from kivyfn.three.animations.interpolation import AnimationInterpolation
from kivyfn.three.animations.keyframe import AnimationKeyframe
from kivyfn.three.animations.sampler import AnimationSampler
from kivyfn.three.animations.target import BoneAnimationTarget
from kivyfn.three.assets.geometry import Geometry
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.math.matrix import Matrix4
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.skinning.skeleton import Skeleton
from kivyfn.three.skinning.skin import Skin
from kivyfn.three.skinning.skinned_mesh import SkinnedMesh3D
from kivyfn.three.skinning.skinned_model import SkinnedModel3D


def make_model():
    names = ("arm", "hand")
    local = (Transform(Vector3(1, 0, 0)), Transform(Vector3(0, 2, 0)))
    bones = Skeleton("rig", names, (0, 1), np.array([-1, 0]), local)
    # The mesh lists its joints in the opposite order to the skeleton.
    inverse_bind = (
        Matrix4().set_translation(Vector3(-1, -2, 0)),
        Matrix4().set_translation(Vector3(-1, 0, 0)),
    )
    skin = Skin(
        "skin", bones, names[::-1], (1, 0), np.array([1, 0]), inverse_bind
    )
    return SkinnedModel3D(skin=skin)


def make_mesh():
    points = [(0, 0), (1, 0), (0, 1)]
    vertices = [(x, y, 0, 0, 1, 0, 0, 0.75, 0.25, 0, 0) for x, y in points]
    geometry = Geometry(
        fmt=[
            (b"v_pos", 3, "float"),
            (b"v_joints", 4, "float"),
            (b"v_weights", 4, "float"),
        ],
        vertices=np.array(vertices, np.float32).ravel(),
        indices=np.array([0, 1, 2], np.uint16),
        has_skin=True,
    )
    return SkinnedMesh3D(geometry, Material(), tags={"actor"})


class SkinningTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        layout = Builder.load_string("FloatLayout:\n    Scene:\n")
        self.scene = layout.children[0]
        self.renderer = self.scene.renderer
        self.parent = Node3D()
        self.parent.set_translation(Vector3(3, 1, 0))
        self.model = make_model()
        self.body, self.glove = make_mesh(), make_mesh()
        self.model.attach_skinned_mesh(self.body)
        self.model.attach_skinned_mesh(self.glove)
        self.model.add_child(self.body)
        # A GLB can place a dependent mesh outside the model's subtree.
        self.glove.set_translation(Vector3(0, 1, 0))
        self.scene.root.add_child(self.glove)
        self.parent.add_child(self.model)
        self.scene.root.add_child(self.parent)

    def assert_pose(self):
        skin = self.model.skin
        skeleton = skin.skeleton
        arm, hand = skeleton.bone_local_transforms
        root = self.model.world_matrix.values @ arm.matrix.values
        bones = np.stack([root, root @ hand.matrix.values])
        np.testing.assert_allclose(skeleton.bone_world_array, bones, atol=1e-5)
        expected = bones[::-1] @ skin.inverse_bind_array
        np.testing.assert_allclose(skin.skin_array, expected, atol=1e-5)
        for mesh in (self.body, self.glove):
            palette = np.linalg.inv(mesh.world_matrix.values) @ expected
            actual = mesh.skin_palette
            np.testing.assert_allclose(actual.array, palette, atol=1e-5)
            packed = np.frombuffer(actual.bytes, np.float32).reshape(2, 4, 4)
            np.testing.assert_allclose(
                packed, palette.transpose(0, 2, 1), atol=1e-5
            )
        self.assertFalse(self.model.bones_dirty)
        self.assertFalse(self.model.skin_dirty)

    def test_first_flush_uses_bind_pose(self):
        self.renderer.flush()
        self.assert_pose()
        np.testing.assert_allclose(self.body.skin_palette.array[0], np.eye(4))

    def test_paused_parent_motion_and_reparenting(self):
        self.model.set_bone_translation(1, Vector3(0, 4, 0))
        self.renderer.flush()
        self.parent.rotate_by(35, Vector3(0, 0, 1))
        self.parent.set_scale(Vector3(2, 1, 3))
        self.renderer.flush()
        self.assert_pose()

        holder = Node3D()
        holder.set_translation(Vector3(-3, 2, 1))
        self.scene.root.add_child(holder)
        holder.add_child(self.model)
        self.renderer.flush()
        self.assert_pose()
        self.assertEqual(tuple(self.model.world_position), (-3, 2, 1))

    def test_scene_root_motion(self):
        self.renderer.flush()
        self.scene.root.translate_by(Vector3(5, 0, 0))
        self.renderer.flush()
        self.assertEqual(tuple(self.model.world_position), (8, 1, 0))
        self.assert_pose()

    def test_moving_parent_between_samples_and_while_paused(self):
        keys = (
            AnimationKeyframe(0, Vector3(0, 2, 0)),
            AnimationKeyframe(1, Vector3(0, 32, 0)),
        )
        linear = AnimationInterpolation.vector3
        sampler = AnimationSampler(keys, "linear", linear)
        channel = AnimationChannel(1, "translation", sampler)
        clip = AnimationClip("reach", (channel,))
        target = BoneAnimationTarget(model=self.model, bone_index=1)
        binding = AnimationBinding(self.model, {1: target})
        controller = AnimationController(binding, {"reach": clip})
        self.addCleanup(controller.clear)
        action = controller.play("reach", fps=30)
        for frame, offset in enumerate((0, 1, 1, 2, 2, 2), start=1):
            if frame == 5:
                action.pause()
            self.parent.translate_by(Vector3(1, 0, 0))
            controller.tick(1 / 60)
            self.renderer.flush()
            self.assert_pose()
            self.assertAlmostEqual(
                self.body.skin_palette.array[0, 1, 3], offset
            )

    def test_coalesce_parent_and_joint_changes_and_skip_idle(self):
        self.renderer.flush()
        model = self.model
        sync = model.sync_skin
        palette = self.body.sync_skin_palette
        with (
            patch.object(model, "sync_skin", wraps=sync) as pose,
            patch.object(
                self.body, "sync_skin_palette", wraps=palette
            ) as mesh,
        ):
            self.parent.translate_by(Vector3(1, 1, 1))
            model.set_joint_translation(0, Vector3(0, 3, 1))
            self.body.translate_by(Vector3(0, 0, 1))
            self.renderer.flush()
            self.assert_pose()
            self.renderer.flush()
            pose.assert_called_once()
            mesh.assert_called_once()

    def add_stage(self, name):
        shader = Shader("depth", THREE_SHADER_PATH / "passes/depth")
        self.scene.create_screen_stage(name, shader, tags={"actor"})

    def assert_bindings(self):
        for mesh in (self.body, self.glove):
            bindings = self.renderer.instances.instances_of(object3d=mesh)
            self.assertEqual(set(bindings), {"main", "late"})
            for instance in bindings.values():
                callback = instance.bind_skin.joint_matrices.bind_callback
                self.assertEqual(callback.count, 2)
                self.assertEqual(callback.data, mesh.skin_palette.bytes)

    def test_late_stage_recreation_and_retag_use_current_palette(self):
        self.add_stage("main")
        self.model.set_joint_translation(0, Vector3(1, 4, 0))
        self.scene.renderer.flush()
        with patch.object(self.body, "sync_skin_palette") as rebuild:
            self.add_stage("late")
            self.assert_bindings()
            self.scene.remove_stage("late")
            self.add_stage("late")
            self.assert_bindings()
            self.body.untag("actor")
            self.renderer.flush()
            self.body.tag("actor")
            self.renderer.flush()
            self.assert_bindings()
            rebuild.assert_not_called()
