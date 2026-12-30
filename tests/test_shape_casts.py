"""Continuous sphere and upright capsule contacts in world space."""

import unittest
from math import nan, nextafter

from kivyfn.three import (
    BoxCollider,
    CapsuleCollider,
    CollisionWorld3D,
    RaycastHit,
    SphereCollider,
)
from kivyfn.three.math.vector import Vector3


class ShapeCastTests(unittest.TestCase):
    def setUp(self):
        self.world = CollisionWorld3D(cell_size=1)
        self.zero = Vector3.zero()
        self.right = Vector3(1, 0, 0)

    def test_fast_pass_through_thin_wall(self):
        size = Vector3(0.001, 10, 10)
        wall = self.world.add(BoxCollider(Vector3(3, 0, 0), size))
        start = Vector3(-19, 0, 0)
        axis = Vector3(10, 0, 0)
        for hit in (
            self.world.sphere_cast(start, 0.25, axis, 100),
            self.world.capsule_cast(start, 0.25, 2, axis, 100),
        ):
            self.assertIsInstance(hit, RaycastHit)
            self.assertIs(hit.collider, wall)
            self.assertAlmostEqual(hit.distance, 21.7495)
            self.assertAlmostEqual(hit.point.x, 2.9995)
            self.assertEqual(hit.normal, -self.right)
        self.assertEqual(start, Vector3(-19, 0, 0))
        self.assertEqual(axis, Vector3(10, 0, 0))

    def test_rounded_box_corners(self):
        self.world.add(BoxCollider(self.zero, Vector3(2, 2, 2)))
        # The first two casts pass through the inflated box's empty corner.
        sphere = self.world.sphere_cast
        capsule = self.world.capsule_cast
        self.assertIsNone(sphere(Vector3(-5, 1.6, 1.6), 0.75, self.right))
        start = Vector3(-5, 2.6, 1.6)
        self.assertIsNone(capsule(start, 0.75, 3.5, self.right))
        for hit in (
            sphere(Vector3(-5, 1.5, 1.25), 0.75, self.right),
            capsule(Vector3(-5, 2.5, 1.25), 0.75, 3.5, self.right),
        ):
            self.assertAlmostEqual(hit.distance, 3.5)
            self.assertEqual(hit.point, Vector3(-1, 1, 1))
            self.assertEqual(hit.normal, Vector3(-2 / 3, 2 / 3, 1 / 3))

    def test_edge_contact_and_capsule_of_minimum_height(self):
        self.world.add(BoxCollider(self.zero, Vector3(2, 2, 2)))
        start = Vector3(5, 0, 1.6)
        hit = self.world.sphere_cast(start, 1, -self.right)
        self.assertAlmostEqual(hit.distance, 3.2)
        self.assertEqual(hit.point, Vector3(1, 0, 1))
        self.assertEqual(hit.normal, Vector3(0.8, 0, 0.6))
        other = self.world.capsule_cast(start, 1, 2, -self.right)
        self.assertEqual(other, hit)

    def test_face_corner_seam_preserves_contact_side(self):
        self.world.add(BoxCollider(self.zero, Vector3(2, 2, 2)))
        for side in (-1, 1):
            start = Vector3(1.25 * side, 1.35, 0)
            direction = Vector3(-side, -1, 0)
            hit = self.world.sphere_cast(start, 0.1, direction)
            self.assertEqual(hit.normal, Vector3(0, 1, 0))
            self.assertEqual(hit.point, Vector3(side, 1, 0))

    def test_upright_capsule_side_and_end_caps(self):
        self.world.add(CapsuleCollider(self.zero, 1, 6))
        cast = self.world.capsule_cast
        for sign in (-1, 1):
            start = Vector3(3.2, sign * 4.6, 0)
            hit = cast(start, 1, 4, -self.right)
            self.assertAlmostEqual(hit.distance, 2)
            self.assertEqual(hit.point, Vector3(0.6, sign * 2.8, 0))
            self.assertEqual(hit.normal, Vector3(0.6, sign * 0.8, 0))
        hit = cast(Vector3(5, 0, 0), 1, 4, -self.right)
        self.assertAlmostEqual(hit.distance, 3)
        self.assertAlmostEqual(hit.point.x, 1)
        self.assertEqual(hit.normal, self.right)

    def test_grazing_hits_in_neighboring_cells(self):
        for i in range(30):
            self.world.add(SphereCollider(Vector3(i, 10, 0), 0.2))
        start = Vector3(0.5, 0, 0.25)
        ball = self.world.add(SphereCollider(Vector3(5.5, 0, 1.25), 0.25))
        self.assertIsNone(self.world.raycast(start, self.right, 6))
        hit = self.world.sphere_cast(start, 0.75, self.right, 6)
        self.assertIs(hit.collider, ball)
        self.assertAlmostEqual(hit.distance, 5)
        self.assertEqual(hit.point, Vector3(5.5, 0, 1))
        self.assertLess(self.world.last_candidate_count, len(self.world))
        ball.center = Vector3(5.5, 3, 0.25)
        hit = self.world.capsule_cast(start, 0.75, 5.5, self.right, 6)
        self.assertIs(hit.collider, ball)
        self.assertAlmostEqual(hit.distance, 5)
        self.assertEqual(hit.normal, Vector3(0, -1, 0))
        self.assertLess(self.world.last_candidate_count, len(self.world))

    def test_long_tangent_and_near_miss(self):
        self.world.add(SphereCollider(self.zero, 1))
        start, direction = Vector3(-82, 0, -101), Vector3(3, 0, 4)
        hit = self.world.sphere_cast(start, 4, direction, 131)
        self.assertAlmostEqual(hit.distance, 130)
        self.assertEqual(hit.normal, Vector3(-0.8, 0, 0.6))
        self.assertIsNone(self.world.sphere_cast(start, 3.999, direction, 131))

    def test_short_diagonal_cast_at_a_translated_corner(self):
        size = Vector3(0.0625, 0.03125, 0.09375)
        self.world.add(BoxCollider(Vector3(-2, 1, 1), size))
        start = Vector3(
            -2.148524273429143, 1.1953992734291428, 0.8358507265708572
        )
        args = start, 0.078125, 0.28125, Vector3(3, -3, 3)
        hit = self.world.capsule_cast(*args, 0.125)
        self.assertAlmostEqual(hit.distance, 0.125)
        self.assertIsNone(self.world.capsule_cast(*args, 0.12499))

    def test_shallow_contact_at_end_of_cast(self):
        self.world.add(BoxCollider(Vector3(4, 2, 4), Vector3(4, 6, 6)))
        args = Vector3(-1, -12, -12), 7, 20, Vector3(10, 2, 11)
        hit = self.world.capsule_cast(*args, 15)
        self.assertAlmostEqual(hit.distance, 15)
        self.assertIsNone(self.world.capsule_cast(*args, 14.99999))

    def test_range_limits_center_travel_and_includes_endpoint(self):
        self.world.add(SphereCollider(Vector3(4.25, 0, 0), 0.25))
        args = self.zero, 0.5, self.right
        hit = self.world.sphere_cast(*args, max_distance=3.5)
        self.assertEqual(hit.distance, 3.5)
        self.assertEqual(hit.point, Vector3(4, 0, 0))
        self.assertIsNone(self.world.sphere_cast(*args, 3.49999))

    def test_zero_travel_matches_overlap_at_grid_boundary(self):
        box = self.world.add(BoxCollider(Vector3(1.5, 0, 0), Vector3.one()))
        radius = nextafter(1, 0)
        self.assertEqual(self.world.overlap_sphere(self.zero, radius), (box,))
        hit = self.world.sphere_cast(self.zero, radius, -self.right, 0)
        self.assertIs(hit.collider, box)
        self.assertEqual(hit.distance, 0)

    def test_oblique_descent_onto_large_floor(self):
        floor = BoxCollider(Vector3(0, -1, 0), Vector3(1e6, 2, 1e6))
        self.world.add(floor)
        start = Vector3(0, 5, -2)
        direction = Vector3(3, -4, 0)
        hit = self.world.capsule_cast(start, 0.25, 2, direction, 5)
        self.assertIs(hit.collider, floor)
        self.assertAlmostEqual(hit.distance, 5)
        self.assertEqual(hit.normal, Vector3(0, 1, 0))
        self.assertEqual(hit.point, Vector3(3, 0, -2))

    def test_initial_touch_and_penetration(self):
        for target in (
            BoxCollider(self.zero, Vector3(2, 2, 2)),
            SphereCollider(self.zero, 1),
            CapsuleCollider(self.zero, 1, 4),
        ):
            self.world.add(target)
            for x in (0, 1.25, 1.5):
                start = Vector3(x, 0, 0)
                for hit in (
                    self.world.sphere_cast(start, 0.5, self.right, 0),
                    self.world.capsule_cast(start, 0.5, 2, self.right, 0),
                ):
                    self.assertIs(hit.collider, target)
                    self.assertEqual(hit.distance, 0)
                    self.assertAlmostEqual(hit.normal.length, 1)
            self.world.remove(target)

    def test_first_contact_ties_and_filters(self):
        world = self.world
        far = world.add(SphereCollider(self.right * 5, 1))
        first = world.add(SphereCollider(self.right * 3, 1, is_trigger=True))
        second = world.add(SphereCollider(self.right * 3, 1, layer=2))
        for options, expected in (
            ({}, first),
            ({"ignore": first}, second),
            ({"include_triggers": False}, second),
            ({"layer_mask": 4}, second),
            ({"layer_mask": 1, "include_triggers": False}, far),
        ):
            hit = world.sphere_cast(self.zero, 0.5, self.right, **options)
            self.assertIs(hit.collider, expected)
            hit = world.capsule_cast(self.zero, 0.5, 2, self.right, **options)
            self.assertIs(hit.collider, expected)
        first.enabled = False
        world.remove(second)
        self.assertIs(
            world.sphere_cast(self.zero, 0.5, self.right).collider, far
        )

    def test_invalid_casts_on_empty_world(self):
        for value in (0, -1, nan):
            with self.assertRaises(ValueError):
                self.world.sphere_cast(self.zero, value, self.right)
        with self.assertRaises(ValueError):
            self.world.capsule_cast(self.zero, 1, 1.99, self.right)
        with self.assertRaises(ValueError):
            self.world.sphere_cast(self.zero, 1, self.zero)
        with self.assertRaises(ValueError):
            self.world.capsule_cast(self.zero, 1, 2, self.right, -1)
        with self.assertRaises(TypeError):
            self.world.sphere_cast(self.zero, 1, self.right, layer_mask=0.5)
