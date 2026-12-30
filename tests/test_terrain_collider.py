"""Collision queries on the rendered triangles, seams and open perimeter."""

from math import hypot, sqrt
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from kivyfn.three import (
    BoxCollider,
    CapsuleCollider,
    CharacterController3D,
    CollisionWorld3D,
    Terrain3D,
    TerrainCollider,
)
from kivyfn.three.math.vector import Vector3

DOWN = Vector3(0, -1, 0)
RIGHT = Vector3(1, 0, 0)


class TerrainCollisionTests(TestCase):
    def setUp(self):
        self.world = CollisionWorld3D(cell_size=0.5)
        self.flat = Terrain3D([[0, 0], [0, 0]])
        self.target = self.world.add(TerrainCollider(self.flat))

    def test_static_target_and_world_filters(self):
        target = self.target
        self.assertIs(target.terrain, self.flat)
        with self.assertRaises(TypeError):
            TerrainCollider(object())
        with self.assertRaises(AttributeError):
            target.center = Vector3.one()
        with self.assertRaises(TypeError):
            self.world.overlap(target)
        target.layer = 4
        target.is_trigger = True
        start = Vector3(0.5, 1, 0.5)
        self.assertIsNone(self.world.raycast(start, DOWN, layer_mask=1))
        hit = self.world.raycast(start, DOWN, layer_mask=16)
        self.assertIs(hit.collider, target)
        self.assertIsNone(self.world.raycast(start, DOWN, ignore=target))
        sphere = self.world.sphere_cast
        self.assertIsNone(sphere(start, 0.2, DOWN, include_triggers=False))
        target.enabled = False
        self.assertIsNone(self.world.raycast(start, DOWN))
        self.world.remove(target)
        self.assertFalse(len(self.world))

    def test_ties_and_closer_primitive(self):
        box = BoxCollider(Vector3(0, -1, 0), Vector3(3, 2, 3))
        self.world.add(box)
        p = Vector3(0.5, 2, 0.5)
        for obj in (self.target, box):
            self.assertIs(self.world.raycast(p, DOWN).collider, obj)
            self.assertIs(self.world.sphere_cast(p, 0.5, DOWN).collider, obj)
            self.world.remove(self.target)
            self.world.add(self.target)
        box.center += Vector3(0, 0.5, 0)
        self.assertIs(self.world.capsule_cast(p, 0.3, 1, DOWN).collider, box)

    def test_vertical_queries_follow_both_triangles_and_cell_seams(self):
        grid = Terrain3D(
            [[1, 0, 5], [0, 3, 1]], origin=Vector3(-3, 4, 2), cell_size=2
        )
        self.world.add(TerrainCollider(grid))
        for x, z in ((-2.2, 2.4), (-2, 3), (-1.5, 3.2), (-1, 3), (1, 4)):
            height = grid.sample_height(x, z)
            hit = self.world.raycast(Vector3(x, 20, z), DOWN)
            self.assertAlmostEqual(hit.distance, 20 - height)
            self.assertEqual(hit.normal, grid.sample_normal(x, z))
            hit = self.world.raycast(Vector3(x, -20, z), -DOWN)
            self.assertAlmostEqual(hit.distance, 20 + height)
            self.assertEqual(hit.normal, -grid.sample_normal(x, z))

    def test_rays_crossing_many_cells_and_in_plane(self):
        row = [0] * 400 + [2, 0]
        self.world.clear()
        self.world.add(TerrainCollider(Terrain3D([row, row])))
        start = Vector3(-80, 1, 0.6)
        ray = self.world.raycast
        self.assertIsNone(ray(start, RIGHT, 479.49))
        self.assertEqual(ray(start, RIGHT, 479.5).distance, 479.5)
        self.assertEqual(ray(start, RIGHT).point, Vector3(399.5, 1, 0.6))
        self.assertEqual(ray(Vector3(-2, 0, 0.3), RIGHT).distance, 2)
        self.assertEqual(ray(Vector3(15, 0, 0.3), RIGHT).normal, -RIGHT)

    def test_shape_cast_respects_closed_interval(self):
        sphere = self.world.sphere_cast
        start = Vector3(0.5, 0.2 + 0.1, 0.5)
        self.assertIsNone(sphere(start, 0.2, DOWN, 0.0999))
        self.assertEqual(sphere(start, 0.2, DOWN, 0.1).distance, 0.1)
        start.y = 0.2 + 1e-15
        self.assertEqual(sphere(start, 0.2, DOWN, 0).distance, 0)
        start = Vector3(-0.2 / sqrt(10) - 0.25, 0, 0.5)
        direction = Vector3(1, 3, 0)
        hit = self.world.capsule_cast(start, 0.25, 3, direction, 0.2)
        self.assertLessEqual(hit.distance, 0.2)
        self.assertEqual(hit.point, Vector3(0, 0, 0.5))
        self.assertEqual(hit.normal, -RIGHT)

    def test_capsule_slope_contact_uses_radius_and_height(self):
        grid = Terrain3D([[0, 2], [0, 2]], cell_size=4)
        self.world.clear()
        self.world.add(TerrainCollider(grid))
        center = Vector3(1, 1000, 2)
        hit = self.world.capsule_cast(center, 0.5, 3, DOWN)
        expected = 0.5 + 1 + 0.5 * hypot(1, 0.5)
        self.assertAlmostEqual(hit.distance, 1000 - expected)
        self.assertEqual(hit.normal, grid.sample_normal(1, 2))
        self.assertAlmostEqual(hit.point.y, hit.point.x * 0.5)
        self.assertGreater(hit.point.x, center.x)
        center.y = expected
        self.assertTrue(self.world.overlap_capsule(center, 0.5, 3))
        center.y += 0.001
        self.assertFalse(self.world.overlap_capsule(center, 0.5, 3))

    def test_ridge_vertex_and_edge_contacts(self):
        grid = Terrain3D([[0, 1, 0], [0, 1, 0]])
        self.world.clear()
        self.world.add(TerrainCollider(grid))
        cast = self.world.sphere_cast
        hit = cast(Vector3(-1, 1.4, 0.5), 0.5, RIGHT)
        self.assertAlmostEqual(hit.distance, 1.7)
        self.assertEqual(hit.point, Vector3(1, 1, 0.5))
        self.assertEqual(hit.normal, Vector3(-0.6, 0.8, 0))
        hit = cast(Vector3(-1, 1.3, -0.4), 0.5, RIGHT)
        self.assertAlmostEqual(hit.distance, 2)
        self.assertEqual(hit.point, Vector3(1, 1, 0))
        self.assertEqual(hit.normal, Vector3(0, 0.6, -0.8))

    def test_perimeter_and_underside(self):
        capsule = self.world.capsule_cast
        hit = capsule(Vector3(-3, -0.2, 0.5), 0.25, 1.5, RIGHT)
        self.assertEqual(hit.distance, 2.75)
        self.assertEqual(hit.point, Vector3(0, 0, 0.5))
        hit = capsule(Vector3(0.5, -3, 0.5), 0.25, 1.5, -DOWN)
        self.assertEqual(hit.distance, 2.25)
        self.assertEqual(hit.normal, DOWN)
        self.assertIsNone(capsule(Vector3(-1, 1, 1.251), 0.25, 2, DOWN))
        self.assertFalse(self.world.overlap_sphere(Vector3(0, -2, 0), 0.5))

    def test_box_on_high_edges_and_clipped_diagonal(self):
        for x, z in ((1.5, 0.5), (0.5, 1.5), (1.5, 1.5)):
            hit = self.world.overlap_box(Vector3(x, 0, z), Vector3.one())
            self.assertEqual(hit, (self.target,))
        self.world.clear()
        self.world.add(TerrainCollider(Terrain3D([[0, 1], [1, 0]])))
        size = Vector3(0.4, 0.1, 0.5)
        box = self.world.overlap_box
        self.assertTrue(box(Vector3(0.5, 1.05, 0.5), size))
        self.assertFalse(box(Vector3(0.5, 1.051, 0.5), size))

    def test_short_sweep_visits_only_nearby_cells(self):
        self.world.clear()
        grid = Terrain3D(np.zeros((513, 513)))
        self.world.add(TerrainCollider(grid))
        cell = TerrainCollider._cell
        with patch.object(TerrainCollider, "_cell", autospec=True) as read:
            read.side_effect = cell
            hit = self.world.sphere_cast(Vector3(70, 5, 87), 0.2, DOWN)
            self.assertAlmostEqual(hit.distance, 4.8)
            self.assertLessEqual(read.call_count, 4)

    def test_touching_floor_does_not_mask_a_rising_face(self):
        self.world.clear()
        terrain = Terrain3D([[0, 0, 0, 3, 3]] * 3)
        self.world.add(TerrainCollider(terrain))
        body = CapsuleCollider(Vector3(0.5, 1, 1), 0.5, 2)
        player = CharacterController3D(self.world, body)
        travel = player.move(Vector3(3, 0, 0))
        self.assertGreater(travel.x, 1)
        self.assertLess(travel.x, 1.5)
        self.assertAlmostEqual(travel.y, 0)
        self.assertTrue(player.is_grounded)
        self.assertFalse(player.stuck)
