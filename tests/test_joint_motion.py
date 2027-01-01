"""Rigid-joint dynamics, independent of the renderer and frame rate."""

import unittest
from math import pi

from kivyfn.three import (
    BallJoint3D,
    DistanceJoint3D,
    FixedJoint3D,
    HingeJoint3D,
    PhysicsWorld3D,
    RigidBody3D,
    SphereCollider,
)
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3


def sphere(world, x=0, y=0, mass=1):
    shape = SphereCollider(Vector3(x, y, 0), 0.25)
    return world.add(RigidBody3D(shape, mass=mass))


class JointMotionTests(unittest.TestCase):
    def test_fixed_world_anchor_holds_the_initial_pose(self):
        world = PhysicsWorld3D()
        body = sphere(world, 1, 2)
        initial = Quaternion.from_axis_angle(Vector3(1, 2, -1), 72)
        body.rotation = initial
        point = Vector3(1, 2.5, 0)
        joint = world.add_joint(FixedJoint3D(body, anchor=point))
        body.apply_impulse(Vector3(1, 0, 0), point=Vector3(1, 1.8, 0))
        for _ in range(60):
            world.step()
        self.assertLess(joint.error, 0.001)
        self.assertLess(body.position.distance(Vector3(1, 2, 0)), 0.001)
        self.assertGreater(abs(body.rotation.dot(initial)), 0.99999)

    def test_fixed_pair_preserves_relative_pose_during_rotation(self):
        world = PhysicsWorld3D(gravity=Vector3.zero(), iterations=12)
        a, b = sphere(world, -0.5), sphere(world, 0.5)
        a.rotation = Quaternion.from_axis_angle(Vector3(0, 1, 0), 20)
        b.rotation = Quaternion.from_axis_angle(Vector3(1, 0, 0), -50)
        relative = a.rotation.conjugate() * b.rotation
        arm = a.rotation.conjugate().rotate_vector(b.position - a.position)
        joint = FixedJoint3D(a, b, anchor=Vector3.zero())
        world.add_joint(joint)
        b.apply_impulse(Vector3(0, 1, 0))
        for _ in range(60):
            world.step()
        self.assertGreater(b.position.y - a.position.y, 0.2)
        self.assertLess(joint.error, 0.002)
        delta = b.position - a.position
        self.assertLess(a.rotation.rotate_vector(arm).distance(delta), 0.003)
        expected = a.rotation * relative
        self.assertGreater(abs(expected.dot(b.rotation)), 0.9999)
        self.assertEqual(a.velocity + b.velocity, Vector3(0, 1, 0))

    def test_distance_anchor_transfers_axial_impulse_by_mass(self):
        world = PhysicsWorld3D(gravity=Vector3.zero())
        a, b = sphere(world, -1), sphere(world, 1, mass=3)
        joint = world.add_joint(DistanceJoint3D(a, b))
        self.assertAlmostEqual(joint.length, 2)
        a.apply_impulse(Vector3(-4, 0, 0))
        for _ in range(12):
            world.step()
        self.assertAlmostEqual(a.position.distance(b.position), 2, delta=0.001)
        self.assertAlmostEqual(a.velocity.x, -1, delta=0.001)
        self.assertAlmostEqual(b.velocity.x, -1, delta=0.001)

    def test_distance_tracks_a_rotating_offset_anchor(self):
        world = PhysicsWorld3D(gravity=Vector3.zero())
        body = sphere(world)
        arm = Vector3(0.2, 0, 0)
        pin = Vector3(0.2, 1, 0)
        joint = DistanceJoint3D(body, anchor_a=arm, anchor_b=pin, length=1)
        world.add_joint(joint)
        body.apply_impulse(Vector3(0, -1, 0))
        for _ in range(30):
            world.step()
        surface = body.position + body.rotation.rotate_vector(arm)
        self.assertGreater(body.angular_velocity.z, 0.1)
        self.assertEqual(joint.anchor_a, surface)
        self.assertEqual(joint.anchor_b, pin)
        self.assertAlmostEqual(surface.distance(pin), 1, delta=0.001)

    def test_ball_joint_leaves_twist_free(self):
        world = PhysicsWorld3D(gravity=Vector3.zero())
        a, b = sphere(world, -0.5), sphere(world, 0.5)
        joint = world.add_joint(BallJoint3D(a, b, anchor=Vector3.zero()))
        a.angular_velocity = Vector3(pi, 0, 0)
        for _ in range(60):
            world.step()
        self.assertLess(joint.error, 1e-6)
        up = Vector3(0, 1, 0)
        self.assertEqual(a.rotation.rotate_vector(up), Vector3(0, 0, 1))
        self.assertEqual(b.rotation.rotate_vector(up), up)

    def test_centered_hinge_locks_swing_and_allows_reverse_motion(self):
        world = PhysicsWorld3D(gravity=Vector3.zero())
        a, b = sphere(world), sphere(world)
        axis = Vector3(1, 0, 1).normalize()
        a.rotation = Quaternion.from_axis_angle(Vector3(0, 1, 0), 23)
        b.rotation = Quaternion.from_axis_angle(Vector3(1, 0, 0), 45)
        joint = HingeJoint3D(
            a, b, anchor=Vector3.zero(), axis=axis, limits=(-20, 35)
        )
        world.add_joint(joint)
        self.assertAlmostEqual(joint.angle, 0)
        for speed, stop in ((3, 35), (-4, -20)):
            a.angular_velocity = axis * speed + Vector3(0, 2, 0)
            b.angular_velocity = Vector3(0, -2, 0)
            for _ in range(60):
                world.step()
                self.assertLessEqual(joint.angle, 35.1)
                self.assertGreaterEqual(joint.angle, -20.1)
            self.assertAlmostEqual(joint.angle, stop, delta=0.1)
            relative = a.angular_velocity - b.angular_velocity
            self.assertLess(relative.length, 0.01)
            self.assertLess(a.angular_velocity.cross(axis).length, 0.01)
            self.assertAlmostEqual(a.angular_velocity.dot(axis), speed / 2, 2)

    def test_hinge_stops_at_half_turn_without_wrapping(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                world = PhysicsWorld3D(gravity=Vector3.zero())
                body = sphere(world)
                limits = (0, 180) if sign == 1 else (-180, 0)
                hinge = HingeJoint3D(
                    body,
                    anchor=Vector3.zero(),
                    axis=Vector3(0, 0, 1),
                    limits=limits,
                )
                world.add_joint(hinge)
                body.angular_velocity = Vector3(0, 0, 3 * sign)
                for _ in range(130):
                    world.step()
                self.assertAlmostEqual(hinge.angle, 180 * sign, delta=0.1)
                self.assertLess(body.angular_velocity.length, 0.001)

    def test_pendulum_reverses_under_gravity_at_several_rates(self):
        for hz in (60, 120, 240):
            with self.subTest(hz=hz):
                world = PhysicsWorld3D(fixed_dt=1 / hz, iterations=12)
                bob = sphere(world, y=-1)
                pin, axis = Vector3.zero(), Vector3(0, 0, 1)
                hinge = HingeJoint3D(bob, anchor=pin, axis=axis)
                world.add_joint(hinge)
                bob.apply_impulse(Vector3(1, 0, 0))
                drift = 0
                for interval in range(3):
                    for _ in range(hz // 2):
                        world.step()
                        drift = max(drift, hinge.error)
                    if interval == 0:
                        self.assertGreater(bob.position.x, 0.23)
                        self.assertGreater(hinge.angle, 12)
                self.assertLess(bob.position.x, -0.23)
                self.assertLess(hinge.angle, -12)
                self.assertLess(drift, 0.002)
                self.assertAlmostEqual(bob.position.length, 1, delta=0.002)

    def test_limited_pendulum_stops_at_several_rates(self):
        for hz in (60, 120, 240):
            with self.subTest(hz=hz):
                world = PhysicsWorld3D(gravity=Vector3.zero(), fixed_dt=1 / hz)
                bob = sphere(world, y=-1)
                hinge = HingeJoint3D(
                    bob,
                    anchor=Vector3.zero(),
                    axis=Vector3(0, 0, 1),
                    limits=(-20, 30),
                )
                world.add_joint(hinge)
                bob.apply_impulse(Vector3(3, 0, 0))
                for _ in range(hz // 2):
                    world.step()
                    self.assertLessEqual(hinge.angle, 30.1)
                self.assertAlmostEqual(hinge.angle, 30, delta=0.1)
                self.assertAlmostEqual(bob.position.x, 0.5, delta=0.002)
                self.assertLess(bob.velocity.length, 0.01)

    def test_chain_stays_connected_after_tip_impulse(self):
        world = PhysicsWorld3D(iterations=16)
        bodies = [sphere(world, y=-i - 0.5) for i in range(3)]
        links = []
        above = None
        for i, body in enumerate(bodies):
            joint = BallJoint3D(body, above, anchor=Vector3(0, -i, 0))
            links.append(world.add_joint(joint))
            above = body
        bodies[-1].apply_impulse(Vector3(0.6, 0, 0.8))
        drift = 0
        for _ in range(90):
            world.step()
            drift = max(drift, *(j.error for j in links))
        self.assertLess(drift, 0.005)
        self.assertAlmostEqual(bodies[0].position.length, 0.5, delta=0.005)
        self.assertGreater(bodies[0].position.x, 0.01)
        self.assertGreater(bodies[1].position.z, 0.01)
        self.assertGreater(bodies[-1].position.x, 0.01)
