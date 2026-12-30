"""Spatial queries must be independent of camera and scene updates."""

import unittest
from math import hypot, inf, nan

from kivyfn.three import (
    BoxCollider,
    CapsuleCollider,
    CollisionWorld3D,
    RaycastHit,
    SphereCollider,
)
from kivyfn.three.math.vector import Vector3


class CollisionWorldTests(unittest.TestCase):
    def setUp(self):
        self.world = CollisionWorld3D(cell_size=1)
        self.zero = Vector3.zero()
        self.right = Vector3(1, 0, 0)

    def test_exact_contacts_for_each_shape_pair(self):
        for make in (
            lambda c: BoxCollider(c, Vector3(2, 2, 2)),
            lambda c: SphereCollider(c, 1),
            lambda c: CapsuleCollider(c, 1, 4),
        ):
            world = self.world
            world.clear()
            shape = world.add(make(Vector3(-2, 0, 0)))
            self.assertEqual(
                world.overlap_box(self.zero, Vector3(2, 2, 2)), (shape,)
            )
            self.assertEqual(world.overlap_sphere(self.zero, 1), (shape,))
            self.assertEqual(world.overlap_capsule(self.zero, 1, 4), (shape,))
            shape.center = Vector3(-2.01, 0, 0)
            self.assertFalse(world.overlap_box(self.zero, Vector3(2, 2, 2)))
            self.assertFalse(world.overlap_sphere(self.zero, 1))
            self.assertFalse(world.overlap_capsule(self.zero, 1, 4))

    def test_rounded_caps_and_box_corners(self):
        box = self.world.add(BoxCollider(self.zero, Vector3(2, 2, 2)))
        query = CapsuleCollider(Vector3(1.8, 2.8, 0), 1, 4)
        self.assertFalse(self.world.overlap(query))
        query.center = Vector3(1.6, 2.8, 0)
        self.assertEqual(self.world.overlap(query), (box,))
        self.assertFalse(self.world.overlap_sphere(Vector3(1.8, 1.8, 0), 1))
        self.world.remove(box)
        cap = self.world.add(CapsuleCollider(self.zero, 1, 6))
        query.center = Vector3(1.8, 4.8, 0)
        self.assertFalse(self.world.overlap(query))
        self.assertFalse(self.world.overlap_sphere(Vector3(1.8, 3.8, 0), 1))
        self.assertEqual(
            self.world.overlap_capsule(Vector3(0, 4, 0), 1, 2), (cap,)
        )

    def test_decimal_contacts_and_small_gaps(self):
        ball = self.world.add(SphereCollider(Vector3(0.7, 0, 0), 0.3))
        self.assertEqual(
            self.world.overlap_sphere(Vector3(1.1, 0, 0), 0.1), (ball,)
        )
        self.assertFalse(
            self.world.overlap_sphere(Vector3(1.10001, 0, 0), 0.1)
        )

    def test_reindex_and_snapshot_vectors(self):
        point = Vector3(-2, 0, 1)
        size = Vector3(0.5, 0.5, 0.5)
        item = self.world.add(BoxCollider(point, size))
        point.x = size.x = 100
        item.center.x = item.size.x = 100
        self.assertEqual(item.size, Vector3(0.5, 0.5, 0.5))
        self.assertEqual(item.center, Vector3(-2, 0, 1))
        for x in (-2.01, -1.99, 5, -50):
            old = item.center
            item.center = Vector3(x, 0, 1)
            self.assertEqual(
                self.world.overlap_sphere(item.center, 0.1), (item,)
            )
            if abs(old.x - x) > 1:
                self.assertFalse(self.world.overlap_sphere(old, 0.1))
                self.assertEqual(self.world.last_candidate_count, 0)
        with self.assertRaises(ValueError):
            item.center = Vector3(nan, 1, 1)
        self.assertEqual(item.center, Vector3(-50, 0, 1))
        self.assertEqual(self.world.overlap_sphere(item.center, 0.1), (item,))

    def test_nearest_hit_ties_and_identity(self):
        ray = self.zero, self.right
        far = self.world.add(SphereCollider(Vector3(5, 0, 0), 1))
        a = self.world.add(SphereCollider(Vector3(3, 0, 0), 1))
        b = self.world.add(CapsuleCollider(Vector3(3, 0, 0), 1, 4))
        hit = self.world.raycast(*ray)
        self.assertIsInstance(hit, RaycastHit)
        self.assertIs(hit.collider, a)
        self.assertEqual(hit.distance, 2)
        self.assertIs(self.world.raycast(*ray, ignore=a).collider, b)
        self.world.remove(a)
        self.world.add(a)
        self.assertIs(self.world.raycast(*ray).collider, b)
        self.assertEqual(self.world.overlap_sphere(a.center, 1), (far, b, a))
        self.assertEqual(self.world.overlap(a), (far, b))

    def test_filters_and_gameplay_metadata(self):
        world = self.world
        item = {"id": "rope"}
        pickup = world.add(
            SphereCollider(
                self.right, 0.5, layer=31, is_trigger=True, owner=item
            )
        )
        wall = world.add(BoxCollider(self.right * 3, Vector3.one()))
        self.assertIs(pickup.owner, item)
        for options, expected in (
            ({}, (pickup, wall)),
            ({"layer_mask": 0}, ()),
            ({"layer_mask": 1 << 31}, (pickup,)),
            ({"include_triggers": False}, (wall,)),
            ({"ignore": pickup}, (wall,)),
        ):
            self.assertEqual(
                world.overlap_sphere(self.zero, 4, **options), expected
            )
            hit = world.raycast(self.zero, self.right, 4, **options)
            if expected:
                self.assertIs(hit.collider, expected[0])
            else:
                self.assertIsNone(hit)
        wall.enabled = False
        pickup.layer = 0
        pickup.is_trigger = False
        hits = world.overlap_sphere(
            self.zero, 4, layer_mask=1, include_triggers=False
        )
        self.assertEqual(hits, (pickup,))
        world.remove(pickup)
        self.assertIsNone(world.raycast(self.zero, self.right))
        wall.enabled = True
        self.assertIs(world.raycast(self.zero, self.right).collider, wall)

    def test_registration_lifetime(self):
        other = CollisionWorld3D()
        shape = self.world.add(SphereCollider(self.zero, 1))
        for world in (self.world, other):
            with self.assertRaises(ValueError):
                world.add(shape)
        with self.assertRaises(ValueError):
            other.remove(shape)
        self.assertEqual(len(self.world), 1)
        self.world.clear()
        self.assertEqual(len(self.world), 0)
        self.assertFalse(self.world.overlap_sphere(self.zero, 1))
        other.add(shape)
        self.assertEqual(other.overlap_sphere(self.zero, 1), (shape,))
        other.remove(shape)
        self.world.add(shape)

    def test_grid_prunes_far_shapes_and_avoids_duplicates(self):
        world = self.world
        for i in range(1, 501):
            world.add(SphereCollider(Vector3(0, 0, i * 3), 1))
        box = world.add(BoxCollider(self.zero, Vector3(3, 3, 3)))
        self.assertEqual(world.overlap_sphere(self.zero, 0.5), (box,))
        self.assertEqual(world.last_candidate_count, 1)
        self.assertIs(world.raycast(self.zero, self.right, 1).collider, box)
        self.assertEqual(world.last_candidate_count, 1)

    def test_large_floor_and_long_range_fallback(self):
        world = self.world
        floor = world.add(BoxCollider(self.zero, Vector3(1e18, 2, 1e18)))
        ball = world.add(SphereCollider(Vector3(4000, 4, 0), 1))
        self.assertEqual(world.overlap_sphere(self.zero, 1e20), (floor, ball))
        self.assertEqual(world.overlap_sphere(Vector3(10, 2, 0), 1), (floor,))
        hit = world.raycast(Vector3(0, 4, 0), self.right)
        self.assertIs(hit.collider, ball)
        self.assertEqual(hit.distance, 3999)
        floor.center = Vector3(0, -100, 0)
        self.assertFalse(world.overlap_sphere(self.zero, 1))
        world.remove(floor)
        self.assertEqual(world.overlap_sphere(self.zero, 1e20), (ball,))

    def test_grid_endpoint_roundoff(self):
        world = self.world
        box = world.add(BoxCollider(Vector3(0.5, 5, 0), Vector3.one()))
        ray = Vector3(-2, 0, 0), Vector3(2, 5, 0)
        hit = world.raycast(*ray, hypot(2, 5))
        self.assertIs(hit.collider, box)
        self.assertIsNone(world.raycast(*ray, hypot(2, 5) - 1e-8))
        ball = world.add(SphereCollider(Vector3(-0.1 - 0.2, 0, 0), 0.3))
        self.assertEqual(world.overlap_sphere(self.right, 1), (ball,))

    def test_reject_invalid_geometry_and_filters(self):
        world = self.world
        for value in (-1, 0, nan, inf, 1e-310):
            with self.assertRaises(ValueError):
                CollisionWorld3D(value)
            with self.assertRaises(ValueError):
                SphereCollider(self.zero, value)
            with self.assertRaises(ValueError):
                BoxCollider(self.zero, Vector3(value, 1, 1))
        with self.assertRaises(ValueError):
            CapsuleCollider(self.zero, 1, 1.99)
        with self.assertRaises(ValueError):
            SphereCollider(self.zero, 1, layer=32)
        with self.assertRaises(ValueError):
            world.raycast(self.zero, self.zero)
        for value in (-1, nan, -inf):
            with self.assertRaises(ValueError):
                world.raycast(self.zero, self.right, value)
        with self.assertRaises(TypeError):
            world.overlap_sphere(self.zero, 1, layer_mask=1.5)
        with self.assertRaises(TypeError):
            world.overlap_box(self.zero, Vector3.one(), include_triggers=1)
        with self.assertRaises(TypeError):
            world.raycast(self.zero, self.right, ignore="tree")
        with self.assertRaises(TypeError):
            world.add(object())
