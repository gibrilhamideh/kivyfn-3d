"""Compare packed and ordinary action updates on the same animation."""

import unittest
from bisect import bisect_left
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from kivyfn.three.animations.binding import AnimationBinding
from kivyfn.three.animations.channel import AnimationChannel
from kivyfn.three.animations.clip import AnimationClip
from kivyfn.three.animations.controller import AnimationController
from kivyfn.three.animations.interpolation import AnimationInterpolation
from kivyfn.three.animations.keyframe import AnimationKeyframe
from kivyfn.three.animations.pose import apply_bone_pose
from kivyfn.three.animations.sampler import AnimationSampler
from kivyfn.three.animations.target import BoneAnimationTarget
from kivyfn.three.math.matrix import Matrix4
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3
from kivyfn.three.skinning.skeleton import Skeleton
from kivyfn.three.skinning.skin import Skin
from kivyfn.three.skinning.skinned_model import SkinnedModel3D


def make_clip(count=60):
    def track(index, path, *values):
        keys = tuple(
            AnimationKeyframe(t, v) for t, v in zip((0.0, 0.4, 1.0), values)
        )
        interpolate = AnimationInterpolation.vector3
        if path == "rotation":
            interpolate = AnimationInterpolation.quaternion
        sampler = AnimationSampler(keys, "linear", interpolate)
        return AnimationChannel(index, path, sampler)

    # Mixed short and long arcs, opposite signs and a zero quaternion.
    turns = (
        Quaternion(0, 0, 0, -1),
        Quaternion(0, 0, 0, 0),
        Quaternion(0, 1, 0, 0),
        Quaternion(0.001, 0, 0, 1).normalize(),
        Quaternion(0, -2, 1, -3).normalize(),
    )
    channels = []
    for i in range(count):
        channels.append(
            track(
                i,
                "translation",
                Vector3(i, 1, 0),
                Vector3.one(),
                Vector3.zero(),
            )
        )
        channels.append(
            track(
                i,
                "rotation",
                Quaternion(),
                turns[i % len(turns)],
                Quaternion(1, 2, 3, 4),
            )
        )
        channels.append(
            track(
                i, "scale", Vector3.one(), Vector3(-1, 0, i), Vector3(2, 3, 1)
            )
        )
    # Vary the channel order independently of the skeleton hierarchy.
    channels = channels[::3][::-1] + channels[1::3] + channels[2::3]
    return AnimationClip("move", tuple(channels))


def bind(clip, count=60):
    names = tuple(str(i) for i in range(count))
    indices = tuple(range(count))
    transforms = tuple(Transform() for _ in indices)
    skeleton = Skeleton(
        "rig", names, indices, np.arange(count) - 1, transforms
    )
    last = count - 1
    skin = Skin(
        "rig", skeleton, ("tip",), (last,), np.array([last]), (Matrix4(),)
    )
    model = SkinnedModel3D(skin=skin)
    targets = {
        i: BoneAnimationTarget(model=model, bone_index=i) for i in indices
    }
    binding = AnimationBinding(model, targets)
    controller = AnimationController(binding, {clip.name: clip})
    return model, controller.create(clip.name, loop=True)


class PackedPoseTests(unittest.TestCase):
    def setUp(self):
        self.clip = make_clip()
        self.model, self.action = bind(self.clip)
        self.bones = self.model.skin.skeleton.bone_local_transforms

    def test_one_search_and_one_notification_per_sample(self):
        with (
            patch(
                "kivyfn.three.animations.packed.bisect_left", wraps=bisect_left
            ) as search,
            patch.object(
                AnimationSampler, "sample", side_effect=AssertionError
            ),
            patch.object(
                self.model,
                "mark_bones_dirty",
                wraps=self.model.mark_bones_dirty,
            ) as dirty,
        ):
            self.action.time = 0.11
            self.action.update()
            search.assert_called_once()
            dirty.assert_called_once_with()

    def test_values_order_endpoints_and_object_identity(self):
        reference, direct = bind(self.clip)
        expected = reference.skin.skeleton
        actual = self.model.skin.skeleton
        first = self.bones[0]
        objects = (
            first.translation,
            first.rotation,
            first.scale,
            first.matrix,
            first.matrix.values,
        )
        for time in (-0.1, 0, 0.17, 0.4, 0.41, 0.999, 1, 1.1, 0.18):
            with self.subTest(time=time), np.errstate(all="raise"):
                apply_bone_pose(direct.channels, time)
                self.action.time = time
                self.action.update()
                for a, b in zip(self.bones, expected.bone_local_transforms):
                    self.assertEqual(a.translation, b.translation)
                    self.assertEqual(a.scale, b.scale)
                    np.testing.assert_allclose(
                        tuple(a.rotation),
                        tuple(b.rotation),
                        atol=1e-14,
                        rtol=0,
                    )
                    np.testing.assert_allclose(
                        a.matrix.values, b.matrix.values, atol=1e-7, rtol=0
                    )
                np.testing.assert_allclose(
                    actual.bone_local_array,
                    expected.bone_local_array,
                    atol=1e-7,
                    rtol=0,
                )
        self.assertIs(first.translation, objects[0])
        self.assertIs(first.rotation, objects[1])
        self.assertIs(first.scale, objects[2])
        self.assertIs(first.matrix, objects[3])
        self.assertIs(first.matrix.values, objects[4])

    def test_keyframe_edits_and_multiple_instances(self):
        other, second = bind(self.clip)
        self.action.time = 0.2
        self.action.update()
        second.time = 1
        second.update()
        transform = self.bones[-1]
        self.assertEqual(transform.translation.x, 30)
        self.action.channels[0].sampler.keyframes[0].value.x = -5
        self.action.update()
        self.assertEqual(transform.translation.x, -2)
        self.assertEqual(other.skin.skeleton.bone_local_array[-1, 0, 3], 0)

    def test_unanimated_bones_and_between_sample_edits(self):
        model, action = bind(self.clip, 61)
        self.assertIsNotNone(action._packed_pose)
        action.play()
        self.addCleanup(action.destroy)
        action.tick(1 / 30)
        model.set_bone_translation(0, Vector3(123, 0, 0))
        model.set_bone_translation(60, Vector3(-7, 0, 0))
        local = model.skin.skeleton.bone_local_array
        action.tick(1 / 60)
        self.assertEqual(local[0, 0, 3], 123)
        action.tick(1 / 60)
        self.assertNotEqual(local[0, 0, 3], 123)
        self.assertEqual(local[60, 0, 3], -7)
        action.destroy()
        self.assertIsNone(action._packed_pose)

    def test_float32_edit_preserves_the_shortest_arc(self):
        self.action.update()
        # These operands give dot == 0 in float32 and dot < 0 in float64.
        keys = self.action.channels[60].sampler.keyframes
        c, s, t = map(np.float32, (0.39073113, 0.92050487, 0.9205048))
        first, second = keys[0].value, keys[1].value
        first.x, first.y, first.z, first.w = c, s, 0, 0
        second.x, second.y, second.z, second.w = t, -c, 0, 0
        expected = first.slerp(second, 0.5).normalize()
        self.action.time = 0.2
        self.action.update()
        np.testing.assert_allclose(
            tuple(self.bones[0].rotation), tuple(expected), atol=1e-7
        )

    def test_pause_loop_and_replay(self):
        self.action.play()
        self.addCleanup(self.action.destroy)
        self.action.time = 0.99
        self.action.pause()
        self.model.clear_skin_dirty()
        self.action.tick(0.1)
        self.assertFalse(self.model.bones_dirty)
        self.action.resume()
        self.action.tick(0.11)
        self.assertAlmostEqual(self.action.time, 0.1)
        self.assertAlmostEqual(self.bones[-1].translation.x, 44.5)
        self.action.play(restart=True)
        self.action.update()
        self.assertEqual(self.bones[-1].translation.x, 59)

    def test_replacing_skeleton_never_updates_old_transforms(self):
        self.action.update()
        other, _ = bind(self.clip)
        self.model.skin.skeleton = other.skin.skeleton
        self.action.time = 0.2
        self.action.update()
        self.assertEqual(other.skin.skeleton.bone_local_array[-1, 0, 3], 30)
        self.assertEqual(self.bones[-1].translation.x, 59)

    def test_late_custom_interpolator_sees_earlier_writes(self):
        calls = []

        def inspect(start, end, alpha):
            calls.append(self.bones[-1].translation.x)
            return Vector3(99, 98, 97)

        self.action.update()
        channel = self.action.channels[1]
        channel.sampler = replace(channel.sampler, interpolator=inspect)
        self.action.time = 0.2
        self.action.update()
        self.assertEqual(calls, [30])
        self.assertEqual(self.bones[-2].translation.x, 99)
        self.assertIsNone(self.action._packed_pose)

    def test_changed_target_and_channel_replacement(self):
        self.action.update()
        other, _ = bind(self.clip)
        self.action.channels[0].target.model = other
        self.action.time = 0.2
        self.action.update()
        self.assertEqual(other.skin.skeleton.bone_local_array[-1, 0, 3], 30)
        self.assertEqual(self.bones[-1].translation.x, 59)
        self.assertIsNone(self.action._packed_pose)
        _, action = bind(self.clip)
        action.channels = ()
        action.update()
        self.assertIsNone(action._packed_pose)

    def test_incompatible_layouts_keep_ordered_sampling(self):
        first, *rest = self.clip.channels
        keys = first.sampler.keyframes
        times = (keys[0], replace(keys[1], time=0.3), keys[2])
        step = replace(first.sampler, interpolation="step")
        shifted = replace(first.sampler, keyframes=times)
        for channels in (
            rest,
            [first, first, *rest],
            [replace(first, sampler=step), *rest],
            [replace(first, sampler=shifted), *rest],
        ):
            _, action = bind(AnimationClip("fallback", tuple(channels)))
            self.assertIsNone(action._packed_pose)
            action.time = 0.4
            action.update()
        _, small = bind(make_clip(4), 4)
        self.assertIsNone(small._packed_pose)
