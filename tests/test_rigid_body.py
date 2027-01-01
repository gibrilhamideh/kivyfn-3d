"""Rigid motion, shared query semantics and fixed-step replay."""

import unittest
from math import inf, nan, pi

from kivyfn.three import (
    BoxCollider,
    CapsuleCollider,
    CollisionWorld3D,
    PhysicsWorld3D,
    RigidBody3D,
    SphereCollider,
    Terrain3D,
    TerrainCollider,
)
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3


def ball(x=0, y=0, z=0, radius=0.5, **kwargs):
    return SphereCollider(Vector3(x, y, z), radius, **kwargs)


class RigidMotionTests(unittest.TestCase):
    def setUp(self):
        self.zero = Vector3.zero()
        self.world = PhysicsWorld3D(gravity=self.zero)

    def test_semi_implicit_gravity(self):
        self.world.gravity = Vector3(0, -10, 0)
        body = self.world.add(RigidBody3D(ball(y=10), mass=2))
        for _ in range(120):
            self.world.step()
        self.assertEqual(body.velocity, Vector3(0, -10, 0))
        self.assertAlmostEqual(body.position.y, 10 - 5 * 121 / 120)

    def test_force_and_impulse_units(self):
        body = self.world.add(RigidBody3D(ball(), mass=2))
        body.apply_impulse(Vector3(6, 0, 0))
        self.assertEqual(body.velocity, Vector3(3, 0, 0))
        body.apply_force(Vector3(0, 120, 0))
        body.apply_force(Vector3(0, 120, 0))
        self.assertEqual(self.world.advance(1 / 240), 0)
        self.assertEqual(self.world.advance(3 / 240), 2)
        self.assertEqual(body.velocity, Vector3(3, 1, 0))

    def test_solid_sphere_torque_and_offset_impulse(self):
        body = self.world.add(RigidBody3D(ball(x=3, radius=1), mass=5))
        body.apply_impulse(Vector3(0, 4, 0), point=Vector3(4, 0, 0))
        self.assertEqual(body.angular_velocity, Vector3(0, 0, 2))
        body.apply_torque(Vector3(0, 0, -120))
        body.apply_force(Vector3(0, 120, 0), point=Vector3(2, 0, 0))
        self.world.step()
        self.assertEqual(body.angular_velocity, Vector3(0, 0, 1))
        self.world.step()
        self.assertEqual(body.angular_velocity, Vector3(0, 0, 1))

    def test_volume_weighted_center_and_copied_pose(self):
        a, b = ball(x=-8), ball(x=1, radius=1)
        body = self.world.add(RigidBody3D((a, b)))
        self.assertEqual(body.position, self.zero)
        body.rotation = Quaternion.from_axis_angle(Vector3(0, 1, 0), 90)
        body.position = Vector3(2, 0, 0)
        body.position.x = 123
        self.assertEqual(a.center, Vector3(2, 0, 8))
        self.assertEqual(b.center, Vector3(2, 0, -1))
        self.assertEqual(
            self.world.collisions.overlap_sphere(a.center, 1), (a,)
        )

    def test_rigid_pair_co_rotates_without_self_contact(self):
        a, b = ball(-0.4), ball(0.4)
        body = self.world.add(RigidBody3D((a, b)))
        body.angular_velocity = Vector3(0, 0, pi)
        for _ in range(60):
            self.world.step()
            self.assertFalse(self.world.contacts)
        self.assertAlmostEqual(body.rotation.magnitude(), 1)
        self.assertEqual(b.center, Vector3(0, 0.4, 0))
        self.assertEqual(a.center, Vector3(0, -0.4, 0))

    def test_unequal_mass_inelastic_impact(self):
        a = self.world.add(RigidBody3D(ball(-1), velocity=Vector3(4, 0, 0)))
        b = self.world.add(RigidBody3D(ball(), mass=3))
        self.world.step()
        self.assertEqual(a.velocity, Vector3(1, 0, 0))
        self.assertEqual(a.velocity, b.velocity)
        self.assertAlmostEqual(a.position.distance(b.position), 1)
        (hit,) = self.world.contacts
        self.assertAlmostEqual(hit.impulse, 3)
        self.assertEqual(hit.normal, Vector3(-1, 0, 0))
        self.assertIs(hit.collider, a.colliders[0])
        self.assertIs(hit.other, b.colliders[0])

    def test_off_center_collision_conserves_momentum(self):
        pair = (ball(y=1), ball(y=-1))
        body = self.world.add(RigidBody3D(pair, mass=2))
        moving = RigidBody3D(ball(-1, 1), velocity=Vector3(3, 0, 0))
        self.world.add(moving)
        self.world.step()
        self.assertLess(body.angular_velocity.z, 0)
        self.assertEqual(body.velocity * 2 + moving.velocity, Vector3(3, 0, 0))
        spin = 2.2 * body.angular_velocity.z
        self.assertAlmostEqual(spin - moving.velocity.x, -3)
        point_speed = body.velocity.x - body.angular_velocity.z
        self.assertAlmostEqual(point_speed, moving.velocity.x)

    def test_repair_does_not_add_energy_or_stop_retreat(self):
        self.world.collisions.add(ball(-0.25))
        body = self.world.add(RigidBody3D(ball(), velocity=Vector3(1, 0, 0)))
        self.world.step()
        self.assertEqual(body.velocity, Vector3(1, 0, 0))
        self.assertAlmostEqual(body.position.x, 0.75)
        self.assertEqual(self.world.contacts[0].impulse, 0)

    def test_fast_body_against_thin_wall(self):
        wall = BoxCollider(self.zero, Vector3(0.01, 4, 4))
        self.world.collisions.add(wall)
        body = self.world.add(
            RigidBody3D(ball(-1), velocity=Vector3(240, 0, 0))
        )
        self.world.step()
        self.assertGreater(self.world.last_substeps, 1)
        self.assertEqual(body.velocity, self.zero)
        self.assertAlmostEqual(body.position.x, -0.505)

    def test_transverse_motion_is_frictionless(self):
        floor = BoxCollider(Vector3(0, -0.5, 0), Vector3(10, 1, 10))
        self.world.collisions.add(floor)
        self.world.gravity = Vector3(0, -9.81, 0)
        body = self.world.add(RigidBody3D(ball(y=1)))
        body.velocity = Vector3(1, 0, 0)
        for _ in range(120):
            self.world.step()
        self.assertEqual(body.position, Vector3(1, 0.5, 0))
        self.assertEqual(body.velocity, Vector3(1, 0, 0))
        self.assertAlmostEqual(self.world.contacts[0].point.y, 0.0)

    def test_capsule_and_terrain(self):
        grid = Terrain3D([[0, 0], [0, 0]], cell_size=4)
        ground = self.world.collisions.add(TerrainCollider(grid))
        post = CapsuleCollider(Vector3(2, 1, 2), 0.5, 3)
        self.world.collisions.add(post)
        body = self.world.add(RigidBody3D(ball(1.1, 0.4, 2)))
        self.world.step()
        self.assertEqual(body.position, Vector3(1, 0.5, 2))
        self.assertEqual(
            [c.other for c in self.world.contacts], [ground, post]
        )

    def test_disabled_triggers_and_reciprocal_masks(self):
        a = self.world.add(RigidBody3D(ball(layer=2)))
        b = self.world.add(RigidBody3D(ball(0.5, layer=1), layer_mask=1))
        self.world.step()
        self.assertFalse(self.world.contacts)
        b.layer_mask = 1 << 2
        shape = a.colliders[0]
        shape.is_trigger = True
        self.world.step()
        self.assertFalse(self.world.contacts)
        shape.is_trigger = False
        shape.enabled = False
        self.world.step()
        self.assertFalse(self.world.contacts)
        shape.enabled = True
        self.world.step()
        self.assertEqual(len(self.world.contacts), 1)

    def test_fixed_ticks_independent_of_frame_cadence(self):
        def replay(fps):
            world = PhysicsWorld3D()
            world.collisions.add(BoxCollider(self.zero, Vector3(20, 1, 20)))
            body = world.add(RigidBody3D((ball(y=3), ball(1, 3))))
            body.apply_impulse(Vector3(0, 1, 0), point=Vector3(1, 3, 0))
            self.assertEqual(
                sum(world.advance(1 / fps) for _ in range(fps)), 120
            )
            return tuple(body.position), tuple(body.rotation)

        self.assertEqual(replay(30), replay(144))

    def test_catch_up_is_bounded(self):
        self.assertEqual(self.world.advance(1), 8)
        self.assertAlmostEqual(self.world.dropped_time, 112 / 120)
        self.assertEqual(self.world.advance(0), 0)

    def test_shared_index_registration_and_cleanup(self):
        index = CollisionWorld3D()
        world = PhysicsWorld3D(index, gravity=self.zero)
        a, b = ball(), ball(1)
        body = RigidBody3D((a, b))
        index.add(b)
        with self.assertRaises(ValueError):
            world.add(body)
        self.assertEqual(index.colliders, (b,))
        index.remove(b)
        world.add(body)
        fixed = index.add(ball(10))
        with self.assertRaises(ValueError):
            self.world.add(body)
        body.velocity = Vector3(60, 0, 0)
        world.step()
        hit = index.raycast(Vector3(-2, 0, 0), Vector3(1, 0, 0))
        self.assertAlmostEqual(hit.distance, 2)
        world.clear()
        self.assertEqual(index.colliders, (fixed,))
        self.world.add(body)
        self.assertEqual(self.world.bodies, (body,))

    def test_detached_body_cannot_move_a_registered_shape(self):
        shape = ball(1)
        first = RigidBody3D(shape)
        second = self.world.add(RigidBody3D(shape))
        with self.assertRaises(RuntimeError):
            first.position = Vector3(2, 0, 0)
        self.assertEqual(first.position, second.position)
        self.assertEqual(shape.center, second.position)

    def test_contacts_span_all_ticks_in_frame(self):
        self.world.collisions.add(ball())
        self.world.add(RigidBody3D(ball(0.9), velocity=Vector3(3, 0, 0)))
        self.assertEqual(self.world.advance(1 / 60), 2)
        self.assertEqual(len(self.world.contacts), 1)
        self.assertEqual(self.world.advance(0), 0)
        self.assertFalse(self.world.contacts)

    def test_multiple_colliders_cannot_multiply_the_correction(self):
        floor = BoxCollider(Vector3(0, -0.5, 0), Vector3(10, 1, 10))
        self.world.collisions.add(floor)
        body = self.world.add(RigidBody3D((ball(-1, 0.3), ball(1, 0.3))))
        self.world.step()
        self.assertAlmostEqual(body.position.y, 0.5)
        self.assertEqual(body.velocity, self.zero)
        self.assertEqual(len(self.world.contacts), 2)

    def test_invalid_inputs(self):
        for bad in (True, 0, -1, inf, nan):
            with self.assertRaises((ValueError, TypeError)):
                RigidBody3D(ball(), mass=bad)
            with self.assertRaises((ValueError, TypeError)):
                PhysicsWorld3D(fixed_dt=bad)
        a = ball()
        with self.assertRaises(ValueError):
            RigidBody3D((a, a))
        with self.assertRaises(TypeError):
            RigidBody3D(BoxCollider(self.zero, Vector3.one()))
        with self.assertRaises(ValueError):
            self.world.advance(-1)
        with self.assertRaises(ValueError):
            RigidBody3D(a).rotation = Quaternion(0, 0, 0, 0)
