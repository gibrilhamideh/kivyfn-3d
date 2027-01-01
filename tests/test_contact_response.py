"""Impact energy, surface speed and friction in rigid-body contacts."""

import unittest

from kivyfn.three import (
    BoxCollider,
    PhysicsWorld3D,
    RigidBody3D,
    SphereCollider,
)
from kivyfn.three.math.vector import Vector3


def sphere(x=0, y=0):
    return SphereCollider(Vector3(x, y, 0), 0.5)


def floor_world(**options):
    world = PhysicsWorld3D(gravity=Vector3.zero(), **options)
    floor = BoxCollider(Vector3(0, -0.5, 0), Vector3(10, 1, 10))
    world.collisions.add(floor)
    return world


class ContactResponseTests(unittest.TestCase):
    def test_bounce_uses_incident_speed_only_once(self):
        for iterations in (1, 6, 20):
            with self.subTest(iterations=iterations):
                world = floor_world(iterations=iterations)
                body = world.add(RigidBody3D(sphere(y=0.5), restitution=0.75))
                body.velocity = Vector3(2, -4, 0)
                world.step()
                self.assertEqual(body.velocity, Vector3(2, 3, 0))
                (hit,) = world.contacts
                self.assertAlmostEqual(hit.impulse, 7)
                self.assertEqual(hit.friction_impulse, Vector3.zero())

    def test_threshold_uses_normal_speed_only(self):
        world = floor_world(restitution_threshold=2)
        body = world.add(RigidBody3D(sphere(y=0.5), restitution=1))
        body.velocity = Vector3(8, -1, 0)
        world.step()
        self.assertEqual(body.velocity, Vector3(8, 0, 0))

    def test_unequal_masses_use_relative_speed_and_higher_restitution(self):
        for speed, rebound in ((4, 2), (0.25, 0)):
            with self.subTest(speed=speed):
                world = PhysicsWorld3D(gravity=Vector3.zero())
                a = world.add(RigidBody3D(sphere(-1), restitution=0.25))
                b = world.add(RigidBody3D(sphere(), mass=3, restitution=0.5))
                a.velocity = Vector3(5 + speed, 0, 0)
                b.velocity = Vector3(5, 0, 0)
                world.step()
                self.assertAlmostEqual(b.velocity.x - a.velocity.x, rebound)
                momentum = a.velocity.x + 3 * b.velocity.x
                self.assertAlmostEqual(momentum, 20 + speed)
                # Lost energy in the mass-center frame, reduced mass 3/4.
                before = (5 + speed) ** 2 + 3 * 5**2
                after = a.velocity.length_sq + 3 * b.velocity.length_sq
                loss = 0.375 * (speed**2 - rebound**2)
                self.assertAlmostEqual(0.5 * (before - after), loss)

    def test_off_center_bounce_uses_contact_point_velocity(self):
        world = PhysicsWorld3D(gravity=Vector3.zero())
        pair = (sphere(y=1), sphere(y=-1))
        target = world.add(RigidBody3D(pair, mass=2, restitution=1))
        ball = world.add(RigidBody3D(sphere(-1, 1)))
        ball.velocity = Vector3(3, 0, 0)
        world.step()
        omega = target.angular_velocity.z
        self.assertLess(omega, 0)
        end_speed = target.velocity.x - omega
        self.assertAlmostEqual(end_speed - ball.velocity.x, 3)
        # The two unit spheres have a combined moment of 2.2 kg m².
        energy = target.velocity.length_sq + 1.1 * omega**2
        self.assertAlmostEqual(energy + 0.5 * ball.velocity.length_sq, 4.5)

    def test_diagonal_sliding_has_one_friction_limit(self):
        world = floor_world()
        body = world.add(RigidBody3D(sphere(y=0.5), friction=0.25))
        body.velocity = Vector3(3, -2, 4)
        world.step()
        (hit,) = world.contacts
        self.assertAlmostEqual(hit.friction_impulse.length, 0.25 * hit.impulse)
        self.assertEqual(hit.friction_impulse, Vector3(-0.3, 0, -0.4))
        self.assertEqual(body.velocity, Vector3(2.7, 0, 3.6))
        self.assertGreater(body.angular_velocity.x, 0)
        self.assertLess(body.angular_velocity.z, 0)

    def test_friction_converts_sliding_to_rolling(self):
        world = floor_world()
        world.gravity = Vector3(0, -9.81, 0)
        body = world.add(RigidBody3D(sphere(y=0.5), friction=0.5))
        body.velocity = Vector3(0.6, 0, 0.8)
        for _ in range(30):
            world.step()
        spin = body.angular_velocity.cross(Vector3(0, -0.5, 0))
        self.assertLess((body.velocity + spin).length, 0.002)
        # A uniform sphere rolls at 5/7 of its original sliding speed.
        self.assertAlmostEqual(body.velocity.length, 5 / 7, delta=0.002)

    def test_spin_drives_equal_and_opposite_tangential_impulses(self):
        world = PhysicsWorld3D(gravity=Vector3.zero())
        a = world.add(RigidBody3D(sphere(-1), friction=0.25))
        b = world.add(RigidBody3D(sphere(), friction=1))
        a.velocity = Vector3(8, 0, 0)
        a.angular_velocity = Vector3(0, 0, 40)
        world.step()
        (hit,) = world.contacts
        # Geometric mean friction 0.5 with normal impulse 4 N·s.
        self.assertEqual(hit.friction_impulse, Vector3(0, -2, 0))
        self.assertEqual(a.velocity, Vector3(4, -2, 0))
        self.assertEqual(b.velocity, Vector3(4, 2, 0))
        self.assertLess(a.angular_velocity.z, 40)
        self.assertLess(b.angular_velocity.z, 0)

    def test_separating_overlap_has_no_friction_or_bounce(self):
        world = floor_world()
        body = RigidBody3D(sphere(y=0.4), friction=1, restitution=1)
        world.add(body)
        body.velocity = Vector3(2, 1, 3)
        world.step()
        (hit,) = world.contacts
        self.assertEqual(hit.impulse, 0)
        self.assertEqual(hit.friction_impulse, Vector3.zero())
        self.assertEqual(body.velocity, Vector3(2, 1, 3))
        self.assertEqual(body.angular_velocity, Vector3.zero())
