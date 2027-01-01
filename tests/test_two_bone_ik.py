"""World-space targets and local-pose corrections for two-bone chains."""

from math import inf, nan, sqrt
from unittest import TestCase

import numpy as np

from kivyfn.three import TwoBoneIK
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3
from kivyfn.three.skinning.pose import BonePose


def rotate(q, v):
    # Use the existing matrix path as a reference for forward kinematics.
    return Vector3(*(q.to_matrix3().values @ v.tolist()))


class VectorRotationTests(TestCase):
    def test_scaled_rotation_and_zero_match_matrix(self):
        v = Vector3(-1, 0.5, 3)
        for q in (Quaternion(2, -4, 0, 5), Quaternion(0, 0, 0, 0)):
            before = q.tolist()
            rotated = q.rotate_vector(v)
            self.assertIsNot(rotated, v)
            self.assertLess(rotated.distance(rotate(q, v)), 1e-6)
            self.assertEqual(q.tolist(), before)
            self.assertEqual(v, Vector3(-1, 0.5, 3))


class TwoBoneIKTests(TestCase):
    def solve(self, root, mid, tip, goal, hint=None):
        upper, lower = TwoBoneIK.solve(root, mid, tip, goal, hint)
        self.assertAlmostEqual(upper.magnitude(), 1)
        self.assertAlmostEqual(lower.magnitude(), 1)
        joint = root + rotate(upper, mid - root)
        end = joint + rotate(lower, tip - mid)
        self.assertAlmostEqual(root.distance(joint), root.distance(mid), 6)
        self.assertAlmostEqual(joint.distance(end), mid.distance(tip), 6)
        return joint, end

    def test_hint_is_a_point_on_the_bending_side(self):
        root = Vector3(4, -8, 12)
        mid = root + Vector3(1, 0, 0)
        tip = root + Vector3(2, 0, 0)
        for side in (-1, 1):
            pole = root + Vector3(8, 0, side)
            joint, end = self.solve(root, mid, tip, mid, pole)
            expected = root + Vector3(0.5, 0, side * sqrt(0.75))
            self.assertLess(expected.distance(joint), 1e-6)
            self.assertLess(end.distance(mid), 1e-6)

    def test_unchanged_pose_and_parallel_hint_preserve_the_bend(self):
        root = Vector3.zero()
        mid = Vector3(1, 0, 1)
        tip = Vector3(2, 0, 0)
        for pole in (None, root, tip):
            upper, lower = TwoBoneIK.solve(root, mid, tip, tip, pole)
            self.assertAlmostEqual(abs(upper.w), 1)
            self.assertAlmostEqual(abs(lower.w), 1)

        # Carry the old bend through a quarter turn toward the knee.
        joint, end = self.solve(root, mid, tip, Vector3(0, 0, 2))
        self.assertLess(joint.distance(Vector3(-1, 0, 1)), 1e-6)
        self.assertLess(end.distance(Vector3(0, 0, 2)), 1e-6)

    def test_straight_limb_and_collinear_pole_have_a_stable_fallback(self):
        root = Vector3.zero()
        for axis in (Vector3(1, 0, 0), Vector3(0, -1, 0), Vector3(0, 0, 1)):
            a, end = self.solve(root, axis, 2 * axis, axis, -axis)
            b, _ = self.solve(root, axis, 2 * axis, axis)
            self.assertEqual(a, b)
            self.assertLess(end.distance(axis), 1e-6)

    def test_float32_goal_on_the_pole_axis(self):
        root = Vector3.zero()
        mid = Vector3(0, 1, 0)
        tip = Vector3(0, 1, 1)
        target = Vector3(*np.array([0.1, 0.1, 0.2], dtype=np.float32))
        joint, end = self.solve(root, mid, tip, target, target)
        fallback, _ = self.solve(root, mid, tip, target)
        self.assertLess(end.distance(target), 1e-6)
        self.assertEqual(joint, fallback)

    def test_inside_and_outside_reach_with_unequal_lengths(self):
        root = Vector3.zero()
        tip = Vector3(3, 0, 0)
        for x in (1, 2):
            mid = Vector3(x, 0, 0)
            for height, expected in ((0.2, 1), (1, 1), (2, 2), (5, 3)):
                target = Vector3(0, height, 0)
                _, end = self.solve(root, mid, tip, target)
                self.assertLess(end.distance(Vector3(0, expected, 0)), 1e-6)
            _, end = self.solve(root, mid, tip, root)
            self.assertAlmostEqual(end.length, 1)

    def test_fully_folded_and_antiparallel(self):
        root = Vector3.zero()
        mid = Vector3(1, 0, 0)
        tip = Vector3(2, 0, 0)
        hint = Vector3(0, -4, 0)
        joint, end = self.solve(root, mid, tip, root, hint)
        self.assertLess(joint.distance(hint.normalize()), 1e-6)
        self.assertLess(end.length, 1e-6)
        for dz in (0, 1e-9):
            goal = -tip + Vector3(0, 0, dz)
            _, end = self.solve(root, mid, tip, goal)
            self.assertLess(end.distance(goal), 1e-12)
        target = Vector3(0, 0, 1)
        joint, end = self.solve(root, mid, root, target)
        self.assertAlmostEqual(joint.x, sqrt(0.75), 6)
        self.assertLess(end.distance(target), 1e-6)

    def test_lower_inherits_upper_twist_before_bending(self):
        root = Vector3.zero()
        mid = Vector3(0, -1, 0)
        tip = Vector3(0, -1, 1)
        goal = Vector3(0.7, -1, 0.4)
        pole = Vector3(1, 0.5, 0)
        upper, lower = TwoBoneIK.solve(root, mid, tip, goal, pole)
        carried = rotate(upper, tip - mid)
        bend = lower * upper.conjugate()
        axis = Vector3(bend.x, bend.y, bend.z)
        self.assertAlmostEqual(axis.dot(carried), 0, 6)
        end = rotate(upper, mid) + rotate(lower, tip - mid)
        self.assertLess(end.distance(goal), 1e-6)

    def test_invalid_lengths_and_nonfinite_positions(self):
        a, b, c = Vector3.zero(), Vector3.one(), Vector3(2, 0, 1)
        for chain in ((a, a, b), (a, b, b)):
            with self.assertRaises(ValueError):
                TwoBoneIK.solve(*chain, c)
        for i in range(5):
            args = [a, b, c, b, a]
            args[i] = Vector3(nan, 0, inf)
            with self.assertRaises(ValueError):
                TwoBoneIK.solve(*args)

    @staticmethod
    def bone(axis, degrees):
        rotation = Quaternion.from_axis_angle(axis, degrees)
        return BonePose(Vector3(0, -1, 0), rotation, Vector3.one())

    def test_tip_delta_requires_tip_before_editing_pose(self):
        root = self.bone(Vector3(0, 1, 0), 35)
        mid = self.bone(Vector3(1, 0, 0), 12)
        before = root.rotation, mid.rotation
        q = Quaternion.from_axis_angle(Vector3(1, 0, 0), 60)
        with self.assertRaises(ValueError):
            TwoBoneIK.apply(q, q, q, root, mid, tip_delta=q)
        self.assertEqual(before, (root.rotation, mid.rotation))

    def test_local_rotations_and_tip_options_under_rotated_parent(self):
        parent = Quaternion.from_axis_angle(Vector3(1, 1, 0), 65)
        goal = Vector3(-0.2, -1.3, 0.3)
        slope = Quaternion.from_axis_angle(Vector3(1, 0, 0), 12)
        for preserve, delta in ((False, None), (True, None), (True, slope)):
            root = self.bone(Vector3(0, 1, 0), 35)
            mid = self.bone(Vector3(1, 0, 0), -47)
            tip = self.bone(Vector3(0, 0, 1), 22)
            hip = parent * root.rotation
            knee = hip * mid.rotation
            foot = knee * tip.rotation
            joint = rotate(hip, mid.translation)
            end = joint + rotate(knee, tip.translation)
            up, low = TwoBoneIK.solve(Vector3.zero(), joint, end, goal)
            bone = tip if preserve else None
            TwoBoneIK.apply(up, low, parent, root, mid, bone, delta)
            hip = parent * root.rotation
            knee = hip * mid.rotation
            end = rotate(hip, mid.translation) + rotate(knee, tip.translation)
            self.assertLess(end.distance(goal), 1e-6)
            expected = (delta or Quaternion.identity()) if preserve else low
            actual = knee * tip.rotation
            self.assertAlmostEqual(abs(actual.dot(expected * foot)), 1)
            for bone in (root, mid, tip):
                self.assertEqual(bone.translation, Vector3(0, -1, 0))
                self.assertEqual(bone.scale, Vector3.one())
                self.assertAlmostEqual(bone.rotation.magnitude(), 1)
