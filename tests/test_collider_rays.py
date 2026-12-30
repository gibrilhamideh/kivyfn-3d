"""World distances, outward normals and boundaries of closed primitives."""

import unittest
from math import sqrt

from kivyfn.three import (
    BoxCollider,
    CapsuleCollider,
    CollisionWorld3D,
    SphereCollider,
)
from kivyfn.three.math.vector import Vector3


class ColliderRayTests(unittest.TestCase):
    def setUp(self):
        self.world = CollisionWorld3D(cell_size=2)

    def test_parallel_box_rays_and_closed_edges(self):
        box = self.world.add(BoxCollider(Vector3(3, -1, 2), Vector3(2, 4, 6)))
        direction = Vector3(0, 0, -7)
        origin = Vector3(4, 1, 8)
        hit = self.world.raycast(origin, direction, 3)
        self.assertIs(hit.collider, box)
        self.assertEqual(hit.point, Vector3(4, 1, 5))
        self.assertEqual(hit.normal, Vector3(0, 0, 1))
        self.assertEqual(hit.distance, 3)
        self.assertIsNone(self.world.raycast(origin, direction, 2.999))
        self.assertIsNone(self.world.raycast(Vector3(4.01, 1, 8), direction))
        hit = self.world.raycast(Vector3(0, -5, 2), Vector3(1, 1, 0))
        self.assertEqual(hit.normal, Vector3(-1, 0, 0))
        self.assertAlmostEqual(hit.distance, sqrt(8))

    def test_inside_and_surface_starts(self):
        center = Vector3(5, 3, -1)
        for shape in (
            BoxCollider(center, Vector3(2, 2, 2)),
            SphereCollider(center, 1),
            CapsuleCollider(center, 1, 6),
        ):
            self.world.add(shape)
            for origin in (center, Vector3(6, 3, -1)):
                hit = self.world.raycast(origin, Vector3(3, 4, 0), 0)
                self.assertEqual(hit.distance, 0)
                self.assertEqual(hit.point, origin)
                self.assertEqual(hit.normal, Vector3(-0.6, -0.8, 0))
            self.world.remove(shape)

    def test_distant_sphere_and_minimum_height_capsule(self):
        center = Vector3(1e8, 0, 0)
        for shape in (
            SphereCollider(center, 1),
            CapsuleCollider(center, 1, 2),
        ):
            self.world.add(shape)
            direction = Vector3(3, 0, 0)
            hit = self.world.raycast(Vector3(0, 0.6, 0), direction)
            self.assertAlmostEqual(hit.distance, 1e8 - 0.8)
            self.assertEqual(hit.normal, Vector3(-0.8, 0.6, 0))
            miss = Vector3(0, 1.01, 0)
            self.assertIsNone(self.world.raycast(miss, direction))
            self.world.remove(shape)

    def test_diagonal_endpoint_roundoff(self):
        self.world.add(SphereCollider(Vector3.zero(), 1))
        origin = Vector3(2, 2, 2)
        limit = sqrt(12) - 1
        hit = self.world.raycast(origin, -origin, limit)
        self.assertAlmostEqual(hit.distance, limit)
        self.assertLessEqual(hit.distance, limit)
        self.assertEqual(hit.normal, origin.normalize())
        self.assertIsNone(self.world.raycast(origin, -origin, limit - 1e-8))

    def test_capsule_side_seam_and_tangency(self):
        self.world.add(CapsuleCollider(Vector3(3, -1, -2), 1, 6))
        hit = self.world.raycast(Vector3(6, 2, -2), Vector3(-2, -2, 0))
        self.assertAlmostEqual(hit.distance, sqrt(8))
        self.assertEqual(hit.normal, Vector3(1, 0, 0))
        self.assertEqual(hit.point, Vector3(4, 0, -2))
        for y in (-3, -1, 1):
            hit = self.world.raycast(Vector3(2, y, 3), Vector3(0, 0, -1))
            self.assertEqual(hit.distance, 5)
            self.assertEqual(hit.normal, Vector3(-1, 0, 0))

    def test_capsule_caps_and_empty_corners(self):
        self.world.add(CapsuleCollider(Vector3.zero(), 1, 6))
        for sign in (-1, 1):
            origin = Vector3(0, 5 * sign, 0)
            hit = self.world.raycast(origin, Vector3(0, -sign, 0))
            self.assertEqual(hit.distance, 2)
            self.assertEqual(hit.normal, Vector3(0, sign, 0))
            origin = Vector3(3, 2.8 * sign, 0)
            direction = Vector3(-1, 0, 0)
            hit = self.world.raycast(origin, direction)
            self.assertAlmostEqual(hit.distance, 2.4)
            self.assertEqual(hit.normal, Vector3(0.6, 0.8 * sign, 0))
            self.assertIsNone(self.world.raycast(origin, direction, 2.3))
            origin.z = 0.8
            self.assertIsNone(self.world.raycast(origin, direction))
