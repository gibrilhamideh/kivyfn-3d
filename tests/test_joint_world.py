"""Joint ownership, filtering and integration with the fixed-step world."""

import unittest
from math import inf, nan

from kivyfn.three import (
    BallJoint3D,
    BoxCollider,
    DistanceJoint3D,
    FixedJoint3D,
    HingeJoint3D,
    PhysicsWorld3D,
    RigidBody3D,
    SphereCollider,
)
from kivyfn.three.math.vector import Vector3


def sphere(x=0, y=0):
    return RigidBody3D(SphereCollider(Vector3(x, y, 0), 0.25))


def step(world, count):
    for _ in range(count):
        world.step()


class JointWorldTests(unittest.TestCase):
    def test_registration_is_atomic_and_removal_releases_only_links(self):
        world = PhysicsWorld3D()
        other = PhysicsWorld3D()
        a = world.add(sphere())
        b = other.add(sphere(1))
        joint = DistanceJoint3D(a, b)
        with self.assertRaises(ValueError):
            world.add_joint(joint)
        self.assertFalse(world.joints)
        other.remove(b)
        with self.assertRaises(ValueError):
            world.add_joint(joint)
        world.add(b)
        self.assertIs(world.add_joint(joint), joint)
        with self.assertRaises(ValueError):
            world.add_joint(joint)
        with self.assertRaises(ValueError):
            other.remove_joint(joint)
        fixed = world.add_joint(FixedJoint3D(b))
        self.assertEqual(world.joints, (joint, fixed))
        world.remove(a)
        self.assertEqual(world.joints, (fixed,))
        self.assertEqual(world.bodies, (b,))
        world.clear()
        self.assertFalse(world.joints)
        other.add(b)
        other.add_joint(fixed)
        self.assertEqual(other.joints, (fixed,))

    def test_link_suppression_is_per_pair_and_does_not_hide_queries(self):
        world = PhysicsWorld3D(gravity=Vector3.zero())
        a = world.add(sphere())
        b = world.add(sphere(0.5))
        c = world.add(sphere(1))
        first = world.add_joint(DistanceJoint3D(a, b))
        second = world.add_joint(FixedJoint3D(b, a))
        linked = DistanceJoint3D(a, b, collide_connected=True)
        world.add_joint(linked)
        for joint in (first, second):
            world.step()
            (contact,) = world.contacts
            self.assertIs(contact.other, c.colliders[0])
            query = world.collisions.overlap(a.colliders[0])
            self.assertEqual(query, b.colliders)
            world.remove_joint(joint)
        world.step()
        self.assertEqual(len(world.contacts), 2)
        a.layer_mask = 0
        world.step()
        self.assertEqual(len(world.contacts), 1)
        self.assertIs(world.contacts[0].other, c.colliders[0])

    def test_world_and_body_anchors_are_snapshots(self):
        world = PhysicsWorld3D()
        a, b = world.add(sphere()), world.add(sphere(1))
        pin = Vector3(0.5, 0, 0)
        axis = Vector3(0, 0, 2)
        joint = HingeJoint3D(a, b, anchor=pin, axis=axis)
        world.add_joint(joint)
        pin.x = 10
        axis.z = -1
        joint.anchor_a.y = 34
        joint.axis.z = 5
        self.assertEqual(joint.anchor_a, Vector3(0.5, 0, 0))
        self.assertEqual(joint.anchor_b, joint.anchor_a)
        self.assertEqual(joint.axis, Vector3(0, 0, 1))
        self.assertIs(joint.body_a, a)
        self.assertIs(joint.body_b, b)

    def test_suspended_group_sleeps_wakes_and_falls_after_release(self):
        world = PhysicsWorld3D(iterations=12, sleep_time=0.1)
        a = world.add(sphere())
        b = world.add(sphere(y=-1))
        mount = world.add_joint(FixedJoint3D(a))
        link = world.add_joint(DistanceJoint3D(a, b))
        step(world, 30)
        self.assertTrue(a.sleeping and b.sleeping)
        b.apply_impulse(Vector3(1, 0, 0))
        self.assertFalse(a.sleeping or b.sleeping)
        b.velocity = Vector3.zero()
        step(world, 30)
        self.assertTrue(a.sleeping and b.sleeping)
        world.remove_joint(mount)
        self.assertFalse(a.sleeping or b.sleeping)
        step(world, 10)
        self.assertLess(b.position.y, -1.02)
        self.assertLess(link.error, 0.001)
        speed = b.velocity
        world.remove_joint(link)
        self.assertEqual(b.velocity, speed)

    def test_impact_wakes_the_whole_chain(self):
        world = PhysicsWorld3D(gravity=Vector3.zero(), sleep_time=0.05)
        a, b = world.add(sphere()), world.add(sphere(1))
        world.add_joint(DistanceJoint3D(a, b))
        step(world, 8)
        self.assertTrue(a.sleeping and b.sleeping)
        striker = world.add(sphere(-0.51))
        striker.apply_impulse(Vector3(3, 0, 0))
        world.step()
        self.assertFalse(a.sleeping or b.sleeping)
        self.assertGreater(b.velocity.x, 0.9)
        self.assertEqual(len(world.contacts), 1)

    def test_contact_with_wall_stops_both_ends(self):
        world = PhysicsWorld3D(gravity=Vector3.zero(), iterations=16)
        wall = BoxCollider(Vector3(1.5, 0, 0), Vector3(0.5, 2, 2))
        world.collisions.add(wall)
        a, b = world.add(sphere(-1)), world.add(sphere())
        joint = world.add_joint(FixedJoint3D(a, b))
        a.apply_impulse(Vector3(10, 0, 0))
        step(world, 40)
        self.assertLess(joint.error, 1e-5)
        self.assertAlmostEqual(b.position.x, 1, delta=1e-5)
        self.assertAlmostEqual(a.position.x, 0, delta=1e-5)
        self.assertLess(a.velocity.length, 1e-5)
        self.assertEqual(a.position, a.colliders[0].center)

    def test_fast_spin_does_not_jump_to_opposite_stop(self):
        world = PhysicsWorld3D(gravity=Vector3.zero())
        body = world.add(sphere())
        axis = Vector3(0, 0, 1)
        joint = HingeJoint3D(
            body, anchor=body.position, axis=axis, limits=(-25, 25)
        )
        world.add_joint(joint)
        body.angular_velocity = axis * 400
        world.step()
        self.assertGreater(world.last_substeps, 1)
        self.assertAlmostEqual(joint.angle, 25)
        self.assertLess(body.angular_velocity.length, 1e-6)

    def test_replay_independent_of_render_cadence(self):
        def play(fps):
            world = PhysicsWorld3D()
            body = world.add(sphere(y=-1))
            hinge = HingeJoint3D(
                body,
                anchor=Vector3.zero(),
                axis=Vector3(0, 0, 1),
                limits=(-35, 35),
            )
            world.add_joint(hinge)
            body.apply_impulse(Vector3(4, 0, 0))
            ticks = sum(world.advance(1 / fps) for _ in range(fps))
            self.assertEqual(ticks, 120)
            return tuple(body.position), tuple(body.rotation), hinge.angle

        self.assertEqual(play(30), play(144))

    def test_invalid_constraints(self):
        body = sphere()
        world = PhysicsWorld3D()
        with self.assertRaises(TypeError):
            world.add_joint(body)
        with self.assertRaises(ValueError):
            FixedJoint3D(body, body)
        with self.assertRaises(TypeError):
            FixedJoint3D(body, collide_connected=1)
        with self.assertRaises(TypeError):
            BallJoint3D(body, anchor=None)
        with self.assertRaises(ValueError):
            DistanceJoint3D(body)
        for length in (0, -1, False, nan, inf):
            with self.assertRaises((TypeError, ValueError)):
                DistanceJoint3D(body, sphere(1), length=length)
        with self.assertRaises(ValueError):
            HingeJoint3D(body, anchor=body.position, axis=Vector3.zero())
        for limits in ((1, -1), (-181, 1), (0, nan), (0, 181), (1, 2)):
            with self.assertRaises(ValueError):
                HingeJoint3D(
                    body,
                    anchor=body.position,
                    axis=Vector3.one(),
                    limits=limits,
                )
