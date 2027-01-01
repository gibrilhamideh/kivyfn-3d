"""Check local pose blending, layout compatibility and dirty work."""

from math import nan
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from test_skinning import make_model

from kivyfn.three import SkeletonPose
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3


class SkeletonPoseTests(TestCase):
    def setUp(self):
        self.model = make_model()
        self.rig = self.model.skin.skeleton
        self.start = SkeletonPose(self.rig)
        self.end = SkeletonPose(self.rig)
        self.pose = SkeletonPose(self.rig)

    def test_independent_inputs_outputs_and_endpoints(self):
        self.end[0].translation.y = 10
        self.start[1].scale.x = -2
        self.assertEqual(len(self.start), 2)
        for weight, source in [(1, self.end), (0, self.start)]:
            self.pose.blend(self.start, self.end, weight)
            self.assertEqual(self.pose[0].translation, source[0].translation)
            self.assertEqual(self.pose[1].scale, source[1].scale)
            self.pose[0].translation.y = 98
            self.pose[1].scale.x = 98
        self.assertEqual(self.end[0].translation.y, 10)
        self.assertEqual(self.start[1].scale.x, -2)
        self.assertEqual(self.rig.bone_local_transforms[0].translation.y, 0)

    def test_in_place_shortest_arc_and_nonunit_inputs(self):
        axis = Vector3(0, 1, 0)
        self.start[0].rotation = Quaternion.from_axis_angle(axis, 170) * 2
        self.end[0].rotation = Quaternion.from_axis_angle(axis, -170) * 3
        self.end[0].translation.x = 7
        self.end[1].scale.y = 3
        self.start.blend(self.start, self.end, 0.5)
        self.assertEqual(self.start[0].translation.x, 4)
        self.assertEqual(self.start[1].scale.y, 2)
        self.assertAlmostEqual(abs(self.start[0].rotation.y), 1)
        self.assertAlmostEqual(self.start[0].rotation.w, 0)

    def test_cross_model_single_update_and_stable_references(self):
        actor = make_model()
        actor.sync_skin()
        rig = actor.skin.skeleton
        arm, hand = rig.bone_local_transforms
        old = arm.translation, hand.rotation, arm.matrix
        self.end[0].translation.x = 5
        self.end[1].rotation = Quaternion(0, 0, 1, 0)
        self.pose.blend(self.start, self.end, 0.25)
        notify = actor.mark_bones_dirty
        with patch.object(actor, "mark_bones_dirty", wraps=notify) as dirty:
            self.pose.apply(actor)
            dirty.assert_called_once_with()
        self.assertTrue(actor.bones_dirty)
        self.assertIs(arm.translation, old[0])
        self.assertIs(hand.rotation, old[1])
        self.assertIs(arm.matrix, old[2])
        self.assertEqual(arm.translation.x, 2)
        self.assertAlmostEqual(hand.rotation.to_axis_angle()[-1], 45)
        actor.sync_skin()
        self.assertFalse(actor.bones_dirty)
        np.testing.assert_allclose(rig.bone_local_array[1], hand.matrix.values)
        self.assertEqual(rig.bone_world_array[1, 0, 3], 2)

    def test_invalid_blend_or_changed_rig_before_writes(self):
        self.end[0].translation.x = 8
        for weight in (-1, 1.1, nan):
            with self.assertRaises(ValueError):
                self.pose.blend(self.start, self.end, weight)
        self.rig.parent_bone_indices[1] = -1
        with self.assertRaises(ValueError):
            self.pose.blend(self.end, SkeletonPose(self.rig), 0.5)
        self.assertEqual(self.pose[0].translation.x, 1)
        self.model.clear_skin_dirty()
        with self.assertRaises(ValueError):
            self.end.apply(self.model)
        self.assertFalse(self.model.bones_dirty)
        self.assertEqual(self.rig.bone_local_array[0, 0, 3], 1)
