"""Walkability includes whole cells, triangle slopes and body clearance."""

from unittest import TestCase

import numpy as np

from kivyfn.three import (
    BoxCollider,
    CapsuleCollider,
    SphereCollider,
    Terrain3D,
    TerrainCollider,
)
from kivyfn.three.math.vector import Vector3
from kivyfn.three.navigation._raster import bake


class NavigationRasterTests(TestCase):
    def setUp(self):
        self.flat = Terrain3D(np.zeros((10, 10)))

    def test_triangle_slopes_and_inclusive_limit(self):
        field = Terrain3D([[2, 0, 0, 0], [0, 0, 2, 2]], cell_size=2)
        # First and second cells each have one steep face. The last
        # cell has two 45 degree faces.
        np.testing.assert_equal(
            bake(field, (), 0, 1, 45), [[False, False, True]]
        )
        self.assertFalse(bake(field, (), 0, 1, 44.9).any())
        self.assertTrue(bake(field, (), 0, 1, 55).all())

    def test_radius_fits_the_terrain_at_every_cell_corner(self):
        small = Terrain3D(np.zeros((5, 7)), cell_size=0.25)
        self.assertTrue(bake(small, (), 0, 1, 0).all())
        mask = bake(small, (), 0.25, 1, 0)
        self.assertEqual(mask.shape, (4, 6))
        self.assertEqual(mask.dtype, np.bool_)
        self.assertTrue(mask[1:-1, 1:-1].all())
        self.assertEqual(mask.sum(), 8)
        self.assertFalse(bake(small, (), 0.26, 1, 0).any())

    def test_closed_disk_and_rounded_box_corners(self):
        pole = CapsuleCollider(Vector3(4, 3, 4), 0.5, 5)
        sphere = SphereCollider(Vector3(4, 0.5, 4), 0.5)
        tree = bake(self.flat, [pole], 0.5, 1, 45)
        np.testing.assert_equal(tree, bake(self.flat, [sphere], 0.5, 1, 45))
        self.assertFalse(tree[3, 2])
        self.assertTrue(tree[2, 2])
        crate = BoxCollider(Vector3(4.5, 0, 4.5), Vector3.one())
        mask = bake(self.flat, [crate], 1, 1, 45)
        self.assertFalse(mask[4, 2])
        self.assertTrue(mask[2, 2])
        self.assertFalse(mask[4, 6])

    def test_vertical_clearance_on_translated_ground(self):
        origin = Vector3(-6, 10, 2)
        field = Terrain3D([[0, 0], [0, 1]], origin=origin)
        cases = (9.74, True), (9.75, False), (13, False), (13.01, True)
        for y, clear in cases:
            point = Vector3(-5.5, y, 2.5)
            obstacle = SphereCollider(point, 0.25)
            self.assertEqual(bake(field, [obstacle], 0, 1.75, 60)[0, 0], clear)

    def test_filters_and_closed_boundary(self):
        point = Vector3(3.5, 0, 8.5)
        trigger = SphereCollider(point, 1, is_trigger=True)
        off = CapsuleCollider(point, 1, 3, enabled=False)
        far = SphereCollider(Vector3(1e30, 0, 0), 1)
        items = [trigger, off, far, TerrainCollider(self.flat)]
        self.assertTrue(bake(self.flat, iter(items), 0, 1, 45).all())
        outside = BoxCollider(Vector3(-0.5, 0, 8.5), Vector3.one())
        mask = bake(self.flat, [outside], 0, 1, 45)
        self.assertFalse(mask[8, 0])
        self.assertFalse(mask[7, 0])
        self.assertEqual(mask.sum(), 79)
        with self.assertRaises(TypeError):
            bake(self.flat, [object()], 0, 1, 45)
