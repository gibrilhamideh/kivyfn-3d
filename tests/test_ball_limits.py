"""Limits on articulated pivots and the original free ball joint."""

import unittest
from math import inf, nan, pi

from kivyfn.three import (
    BallJoint3D,
    PhysicsWorld3D,
    RigidBody3D,
    SphereCollider,
)
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3


def sphere(world, center=None, radius=0.1):
    shape = SphereCollider(center or Vector3.zero(), radius)
    return world.add(RigidBody3D(shape))


class BallLimitTests(unittest.TestCase):
    def setUp(self):
        self.origin = Vector3.zero()
        self.axis = Vector3(0, 1, 0)
        self.world = PhysicsWorld3D(gravity=self.origin)
        self.body = sphere(self.world)

    def pivot(self, **options):
        joint = BallJoint3D(
            self.body, anchor=self.origin, axis=self.axis, **options
        )
        return self.world.add_joint(joint)

    def test_cone_resists_outward_motion_only(self):
        joint = self.pivot(swing_limit=35)
        axis = Vector3(1, 0, 1).normalize()
        self.body.angular_velocity = axis * 8
        for _ in range(20):
            self.world.step()
            self.assertLessEqual(joint.swing_angle, 35.01)
        self.assertAlmostEqual(joint.swing_angle, 35)
        self.assertLess(self.body.angular_velocity.length, 1e-6)
        self.body.angular_velocity = axis * -2
        self.world.step()
        self.assertLess(joint.swing_angle, 34.5)
        self.assertAlmostEqual(self.body.angular_velocity.dot(axis), -2)

    def test_twist_stops_in_both_directions_and_across_the_seam(self):
        for limits in ((-27, 45), (-180, 180)):
            with self.subTest(limits=limits):
                joint = self.pivot(twist_limits=limits)
                for sign, target in ((1, limits[1]), (-1, limits[0])):
                    self.body.angular_velocity = self.axis * (sign * 12)
                    for _ in range(70):
                        self.world.step()
                    self.assertAlmostEqual(joint.twist_angle, target)
                    self.assertLess(self.body.angular_velocity.length, 1e-6)
                    self.assertAlmostEqual(joint.swing_angle, 0)
                self.world.remove_joint(joint)

    def test_moving_parent_carries_the_axis(self):
        parent = sphere(self.world)
        self.body.rotation = Quaternion.from_axis_angle(Vector3.one(), 30)
        joint = BallJoint3D(
            self.body,
            parent,
            anchor=self.origin,
            axis=self.axis * 5,
            swing_limit=20,
            twist_limits=(-15, 15),
        )
        self.world.add_joint(joint)
        turn = Quaternion.from_axis_angle(Vector3(0, 0, 1), -90)
        self.body.rotation = turn * self.body.rotation
        parent.rotation = turn
        self.assertEqual(joint.axis, Vector3(1, 0, 0))
        self.assertAlmostEqual(joint.twist_angle, 0)
        self.body.angular_velocity = Vector3(6, 0, 0)
        for _ in range(20):
            self.world.step()
        self.assertAlmostEqual(joint.twist_angle, 15)
        self.assertAlmostEqual(joint.swing_angle, 0)
        self.assertAlmostEqual(self.body.angular_velocity.x, 3)
        self.assertAlmostEqual(parent.angular_velocity.x, 3)

    def test_offset_pivot_with_combined_loads_at_several_rates(self):
        for hz in (60, 120, 240):
            with self.subTest(hz=hz):
                world = PhysicsWorld3D(gravity=self.origin, fixed_dt=1 / hz)
                bob = sphere(world, Vector3(0, -0.3, 0), radius=0.06)
                joint = BallJoint3D(
                    bob,
                    anchor=self.origin,
                    axis=self.axis,
                    swing_limit=30,
                    twist_limits=(-18, 25),
                )
                world.add_joint(joint)
                bob.apply_impulse(Vector3(1, 0, -0.6))
                bob.angular_velocity = self.axis * -3
                peak = 0
                low = 0
                for _ in range(hz // 2):
                    world.step()
                    self.assertLess(joint.error, 0.001)
                    self.assertLessEqual(joint.swing_angle, 30.05)
                    self.assertGreaterEqual(joint.twist_angle, -18.05)
                    peak = max(peak, joint.swing_angle)
                    low = min(low, joint.twist_angle)
                self.assertGreater(peak, 29.8)
                self.assertLess(low, -17.8)

    def test_zero_limits_lock_all_rotation(self):
        joint = self.pivot(swing_limit=0, twist_limits=(0, 0))
        self.body.angular_velocity = Vector3(-6, 3, 5)
        for _ in range(5):
            self.world.step()
        self.assertAlmostEqual(joint.swing_angle, 0, places=4)
        self.assertAlmostEqual(joint.twist_angle, 0, places=4)
        self.assertLess(self.body.angular_velocity.length, 1e-5)

    def test_axis_alone_is_a_free_pivot(self):
        joint = self.pivot()
        self.axis.x = 10
        self.assertEqual(joint.axis, Vector3(0, 1, 0))
        self.assertIsNone(joint.twist_limits)
        self.assertIsNone(joint.swing_limit)
        spin = Vector3(1, 2, 0)
        self.body.angular_velocity = spin
        for _ in range(60):
            self.world.step()
        self.assertEqual(self.body.angular_velocity, spin)
        self.assertGreater(joint.swing_angle, 10)
        self.assertGreater(joint.twist_angle, 20)

    def test_full_cone_permits_swing_through_half_turn(self):
        joint = self.pivot(swing_limit=180)
        spin = Vector3(pi, 0, 0)
        self.body.angular_velocity = spin
        for _ in range(120):
            self.world.step()
        self.assertAlmostEqual(joint.swing_angle, 180)
        self.assertEqual(self.body.angular_velocity, spin)
        self.world.step()
        self.assertLess(joint.swing_angle, 179)

    def test_invalid_limits_and_missing_axes(self):
        with self.assertRaises(ValueError):
            BallJoint3D(self.body, anchor=self.origin, swing_limit=20)
        with self.assertRaises(ValueError):
            BallJoint3D(self.body, anchor=self.origin, twist_limits=(-1, 1))
        with self.assertRaises(ValueError):
            BallJoint3D(self.body, anchor=self.origin, axis=self.origin)
        for bad in (-1, 181, inf, nan, False):
            with self.assertRaises((ValueError, TypeError)):
                self.pivot(swing_limit=bad)
        for bad in ((1, 3), (-10, -30), (-181, 1), (0, nan), (0, 181)):
            with self.assertRaises(ValueError):
                self.pivot(twist_limits=bad)
