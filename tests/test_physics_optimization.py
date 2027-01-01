"""Compare live collision queries and optimized rigid-body steps."""

from unittest import TestCase

from kivyfn.three import (
    BoxCollider,
    PhysicsWorld3D,
    RigidBody3D,
    SphereCollider,
    Terrain3D,
    TerrainCollider,
)
from kivyfn.three.math.vector import Vector3


def trace(optimized, striker_first):
    world = PhysicsWorld3D(optimize_collisions=optimized, sleep_time=0.025)
    left = SphereCollider(Vector3(2, 0.5, 4), 0.5, owner="left", layer=1)
    right = SphereCollider(Vector3(2.75, 0.5, 4), 0.5, owner="right", layer=1)
    pair = RigidBody3D((left, right), friction=0.4)
    shot = SphereCollider(Vector3(4.25, 0.5, 4.2), 0.5, owner="shot")
    striker = RigidBody3D(shot, layer_mask=1, allow_sleep=False)
    first, last = (striker, pair) if striker_first else (pair, striker)
    world.add(first)
    grid = Terrain3D([[0, 0], [0, 0]], cell_size=8)
    world.collisions.add(TerrainCollider(grid, owner="floor"))
    world.add(last)
    striker.velocity = Vector3(-8, 0, 0)
    for tick in range(24):
        # The ball overlaps the sleeping target before its mask allows a hit.
        if tick == 9:
            striker.layer_mask = 3
        world.step()
        contacts = [
            (
                hit.collider.owner,
                hit.other.owner,
                *hit.normal,
                *hit.point,
                hit.depth,
                hit.impulse,
                *hit.friction_impulse,
            )
            for hit in world.contacts
        ]
        motion = [
            (*b.position, *b.rotation, *b.velocity, *b.angular_velocity)
            for b in world.bodies
        ]
        yield pair.sleeping, contacts, motion


def supported():
    world = PhysicsWorld3D(sleep_time=0.025)
    floor = BoxCollider(Vector3(0, -0.5, 0), Vector3(5, 1, 5))
    world.collisions.add(floor)
    part = SphereCollider(Vector3(0, 0.5, 0), 0.5)
    body = world.add(RigidBody3D(part, layer_mask=1))
    mover = SphereCollider(Vector3(4, 4, 4), 0.5)
    world.add(RigidBody3D(mover, velocity=Vector3(1, 0, 0)))
    for _ in range(5):
        world.step()
    return world, floor, body


class PhysicsOptimizationTests(TestCase):
    def test_option_is_boolean_and_read_only(self):
        world = PhysicsWorld3D()
        self.assertTrue(world.optimize_collisions)
        reference = PhysicsWorld3D(optimize_collisions=False)
        self.assertFalse(reference.optimize_collisions)
        with self.assertRaises(AttributeError):
            world.optimize_collisions = False
        with self.assertRaises(TypeError):
            PhysicsWorld3D(optimize_collisions=1)

    def test_exact_contact_order_and_motion_across_wake(self):
        for striker_first in (True, False):
            with self.subTest(striker_first=striker_first):
                expected = list(trace(False, striker_first))
                self.assertTrue(expected[8][0])
                self.assertFalse(expected[9][0])
                hit = ("shot", "right") if striker_first else ("right", "shot")
                self.assertIn(hit, [c[:2] for c in expected[9][1]])
                self.assertEqual(list(trace(True, striker_first)), expected)

    def test_support_edits_while_another_body_moves(self):
        edits = (
            ("floor", "center", Vector3(0.05, -0.5, 0)),
            ("floor", "enabled", False),
            ("floor", "is_trigger", True),
            ("floor", "layer", 1),
            ("part", "enabled", False),
            ("part", "is_trigger", True),
            ("part", "layer", 1),
        )
        for target, name, value in edits:
            with self.subTest(target=target, field=name):
                world, floor, body = supported()
                self.assertTrue(body.sleeping)
                shape = floor if target == "floor" else body.colliders[0]
                setattr(shape, name, value)
                world.step()
                self.assertFalse(body.sleeping)

    def test_index_edits_wake_only_affected_sleepers(self):
        world, floor, body = supported()
        world.collisions.add(SphereCollider(Vector3(2, 2, 2), 0.5))
        world.step()
        self.assertTrue(body.sleeping)
        extra = world.collisions.add(BoxCollider(floor.center, floor.size))
        world.step()
        self.assertFalse(body.sleeping)
        for _ in range(4):
            world.step()
        self.assertTrue(body.sleeping)
        world.collisions.remove(extra)
        world.step()
        self.assertFalse(body.sleeping)
