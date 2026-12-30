"""Compare skeletal actions with ordered application of their channels."""

import unittest
from unittest.mock import patch

import numpy as np
from kivy.lang import Builder
from test_skinning import make_model

from kivyfn.three.animations.action import AnimationAction
from kivyfn.three.animations.channel import BoundAnimationChannel
from kivyfn.three.animations.clip import AnimationClip
from kivyfn.three.animations.interpolation import AnimationInterpolation
from kivyfn.three.animations.keyframe import AnimationKeyframe
from kivyfn.three.animations.sampler import AnimationSampler
from kivyfn.three.animations.target import (
    BoneAnimationTarget,
    MultiBoneAnimationTarget,
)
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3


def bone(model, index=0):
    return BoneAnimationTarget(model=model, bone_index=index)


def track(target, path, value, end=None, mode="linear", interpolate=None):
    if interpolate is None:
        interpolate = AnimationInterpolation.vector3
        if path == "rotation":
            interpolate = AnimationInterpolation.quaternion
    keys = (AnimationKeyframe(0, value),)
    if end is not None:
        keys += (AnimationKeyframe(1, end),)
    sampler = AnimationSampler(keys, mode, interpolate)
    return BoundAnimationChannel(target, path, sampler)


def tracks(model):
    a, b = bone(model), bone(model, 1)
    return (
        track(a, "scale", Vector3(-2, 3, 0), Vector3(1, 1, 2)),
        track(b, "rotation", Quaternion(0, 0, 0, 0)),
        track(b, "translation", Vector3.one(), Vector3.zero(), "step"),
        track(a, "translation", Vector3.zero(), Vector3(4, 5, 6)),
        track(a, "rotation", Quaternion(), Quaternion(1, 1, 0, 1)),
        track(b, "scale", Vector3(3, -1, 2)),
    )


def action(*channels):
    return AnimationAction(clip=AnimationClip("pose"), channels=channels)


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.skeleton = self.model.skin.skeleton
        self.arm, self.hand = self.skeleton.bone_local_transforms

    def test_compose_once_per_bone_and_queue_once(self):
        bootstrap()
        scene = Builder.load_string("Scene:")
        scene.root.add_child(self.model)
        renderer = scene.renderer
        renderer.flush()
        pose = action(*tracks(self.model))
        writes = []
        write = Transform._write_linear_matrix

        def count(transform):
            writes.append(transform)
            write(transform)

        with (
            patch.object(Transform, "_write_linear_matrix", count),
            patch.object(
                renderer,
                "queue_skinned_model",
                wraps=renderer.queue_skinned_model,
            ) as queue,
        ):
            pose.update()
            self.assertCountEqual(writes, [self.arm, self.hand])
            queue.assert_called_once_with(self.model)
        renderer.flush()
        self.assertFalse(self.model.bones_dirty)

    def test_interleaved_tracks_match_ordered_application(self):
        reference = make_model()
        direct = tracks(reference)
        pose = action(*tracks(self.model))
        initial = self.arm
        members = (initial.translation, initial.rotation, initial.scale)
        matrix = initial.matrix
        values = matrix.values
        for time in (0, 0.4, 1, 0.17, 1.5):
            pose.time = time
            pose.update()
            for channel in direct:
                channel.apply(time)
            expected = reference.skin.skeleton
            np.testing.assert_array_equal(
                self.skeleton.bone_local_array, expected.bone_local_array
            )
            for actual, other in zip(
                self.skeleton.bone_local_transforms,
                expected.bone_local_transforms,
            ):
                self.assertEqual(tuple(actual.rotation), tuple(other.rotation))
                self.assertEqual(actual.translation, other.translation)
                self.assertEqual(actual.scale, other.scale)
                np.testing.assert_array_equal(
                    actual.matrix.values, other.matrix.values
                )
        self.assertIs(self.skeleton.bone_local_transforms[0], initial)
        self.assertIs(self.arm.translation, members[0])
        self.assertIs(self.arm.rotation, members[1])
        self.assertIs(self.arm.scale, members[2])
        self.assertIs(self.arm.matrix, matrix)
        self.assertIs(matrix.values, values)

    def test_partial_pose_direct_edits_and_bound_channel_changes(self):
        target = bone(self.model)
        a = track(target, "translation", Vector3.one())
        b = track(target, "translation", Vector3(2, 0, 0))
        pose = action(a, b)
        pose.update()
        self.assertEqual(self.arm.translation.x, 2)
        self.model.set_bone_scale(0, Vector3(3, 4, -1))
        b.path = "scale"
        b.target = bone(self.model, 1)
        pose.update()
        self.assertEqual(self.arm.scale, Vector3(3, 4, -1))
        self.assertEqual(self.hand.scale, Vector3(2, 0, 0))
        b.sampler = a.sampler
        b.target.bone_index = 0
        pose.update()
        self.assertEqual(self.arm.scale, Vector3.one())
        pose.channels = (b, a)
        b.target.model = make_model()
        b.target.model.clear_skin_dirty()
        b.sampler = track(target, "scale", Vector3(7, 2, 3)).sampler
        pose.update()
        other = b.target.model.skin.skeleton
        self.assertTrue(b.target.model.bones_dirty)
        self.assertEqual(other.bone_local_array[0, 0, 0], 7)
        self.assertEqual(self.arm.scale, Vector3.one())

    def test_shared_transform_preserves_each_bone_snapshot(self):
        self.skeleton.bone_local_transforms = (self.arm, self.arm)
        pose = action(
            track(bone(self.model), "scale", Vector3(3, 4, 5)),
            track(bone(self.model, 1), "scale", Vector3(7, 8, 9)),
        )
        pose.update()
        np.testing.assert_array_equal(
            self.skeleton.bone_local_array[:, 0, 0], [3, 7]
        )

    def test_translation_only_keeps_linear_matrix(self):
        pose = action(
            track(bone(self.model), "translation", Vector3(0, 0, 5)),
            track(bone(self.model, 1), "translation", Vector3(0, 2, 0)),
        )
        self.model.set_bone_scale(0, Vector3(7, 8, 9))
        with patch.object(Transform, "_write_linear_matrix") as write:
            pose.update()
            write.assert_not_called()
        self.assertEqual(self.skeleton.bone_local_array[0, 2, 3], 5)
        self.assertEqual(self.skeleton.bone_local_array[0, 0, 0], 7)

    def test_custom_interpolation_observes_previous_write(self):
        target = bone(self.model)
        self.model.clear_skin_dirty()

        def inspect(start, end, alpha):
            self.assertTrue(self.model.bones_dirty)
            self.assertEqual(self.skeleton.bone_local_array[0, 0, 3], 4)
            self.model.set_bone_translation(1, Vector3(0, 5, 0))
            return end

        pose = action(
            track(target, "translation", Vector3(4, 0, 0)),
            track(
                target,
                "scale",
                Vector3.zero(),
                Vector3.one(),
                "linear",
                inspect,
            ),
        )
        pose.time = 0.5
        pose.update()
        self.assertEqual(self.hand.translation.y, 5)

    def test_multi_target_and_overridden_target(self):
        other = make_model()

        class OffsetTarget(BoneAnimationTarget):
            def set_translation(self, value):
                super().set_translation(value + Vector3.one())

        target = OffsetTarget(model=self.model, bone_index=0)
        both = MultiBoneAnimationTarget((target, bone(other)))
        action(
            track(both, "scale", Vector3(2, 3, 4)),
            track(target, "translation", Vector3.one()),
        ).update()
        self.assertEqual(self.arm.scale, Vector3(2, 3, 4))
        self.assertEqual(self.arm.translation, Vector3(2, 2, 2))
        self.assertEqual(other.skin.skeleton.bone_local_array[0, 1, 1], 3)

    def test_error_keeps_earlier_writes(self):
        self.model.clear_skin_dirty()
        target = bone(self.model)
        bad = AnimationSampler((), "linear", AnimationInterpolation.vector3)
        pose = action(
            track(target, "scale", Vector3(3, 4, 5)),
            BoundAnimationChannel(target, "translation", bad),
        )
        with self.assertRaisesRegex(ValueError, "no keyframes"):
            pose.update()
        self.assertEqual(self.skeleton.bone_local_array[0, 0, 0], 3)
        self.assertTrue(self.model.bones_dirty)
