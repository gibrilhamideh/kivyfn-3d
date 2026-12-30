"""A terrain query and the visible surface use the same triangles."""

import unittest

import numpy as np

from kivyfn.three import Material, Object3D, Terrain3D
from kivyfn.three.math.vector import Vector3


class TerrainTests(unittest.TestCase):
    def test_height_snapshot_and_origin_are_independent(self):
        source = np.arange(12, dtype=np.uint16).reshape(3, 4)[:, ::-1]
        origin = Vector3(-2, 5, 3)
        terrain = Terrain3D(source, cell_size=2, origin=origin)
        origin.y = terrain.origin.y = 60
        source[:] = 40
        data = terrain.heights.ravel()
        with self.assertRaises(ValueError):
            data.setflags(write=True)
        with self.assertRaises(ValueError):
            terrain.heights[0, 0] = -1
        self.assertEqual(terrain.heights.shape, (3, 4))
        self.assertEqual(terrain.sample_height(-2, 3), 8)
        self.assertEqual(terrain.sample_height(4, 7), 13)
        self.assertEqual(terrain.sample_height(-1, 5), 11.5)
        self.assertEqual(terrain.sample_height(4, 4), 7)

    def test_diagonal_and_normal_selection(self):
        terrain = Terrain3D([[0, 0], [0, 2]], cell_size=2)
        self.assertEqual(terrain.sample_height(0.5, 0.5), 0)
        self.assertEqual(terrain.sample_height(1, 1), 0)
        self.assertEqual(terrain.sample_height(1.5, 1.5), 1)
        self.assertEqual(terrain.sample_normal(1, 1), Vector3(0, 1, 0))
        expected = Vector3(-1, 1, -1).normalize()
        self.assertEqual(terrain.sample_normal(1.5, 1.5), expected)

    def test_world_geometry_agrees_with_face_queries(self):
        heights = [[0, 1, -2], [2, 0, 4], [4, -1, 5], [2, 8, 1]]
        terrain = Terrain3D(heights, cell_size=0.5, origin=Vector3(2, -4, 3))
        mesh = Object3D(terrain.geometry(), Material()).geometry
        self.assertEqual(mesh.triangle_count, 12)
        self.assertEqual(mesh.vertex_count, 12)
        self.assertEqual(mesh.vertices.dtype, np.float32)
        self.assertEqual(mesh.indices.dtype, np.uint16)
        vertices = mesh.vertices.reshape(-1, 8)
        lengths = np.linalg.norm(vertices[:, 3:6], axis=1)
        np.testing.assert_allclose(lengths, 1, atol=1e-6)
        np.testing.assert_equal(vertices[[0, -1], 6:], [[0, 0], [1, 1]])
        faces = mesh.get_positions()[mesh.indices.reshape(-1, 3)]
        for a, b, c in faces.astype(float):
            x, y, z = (a + b + c) / 3
            normal = np.cross(b - a, c - a)
            self.assertGreater(normal[1], 0)
            self.assertAlmostEqual(terrain.sample_height(x, z), y)
            expected = Vector3(*normal).normalize()
            self.assertEqual(terrain.sample_normal(x, z), expected)
        mesh.vertices[:] = 0
        self.assertEqual(terrain.sample_height(2, 3), -4)

    def test_tiling_preserves_all_cells_and_shared_edges(self):
        rows, cols = 146, 175
        z, x = np.ogrid[:rows, :cols]
        terrain = Terrain3D(np.sin(x * z * 0.005))
        with self.assertRaisesRegex(ValueError, "geometries"):
            terrain.geometry()
        count = 0
        atlas = np.full((rows, cols, 8), np.nan, dtype=np.float32)
        for mesh in terrain.geometries():
            self.assertLessEqual(mesh.index_count, 65535)
            self.assertLess(mesh.indices.max(), mesh.vertex_count)
            count += mesh.triangle_count
            vertices = mesh.vertices.reshape(-1, 8)
            x, z = vertices[:, [0, 2]].astype(int).T
            previous = atlas[z, x]
            shared = np.isfinite(previous[:, 0])
            np.testing.assert_equal(vertices[shared], previous[shared])
            atlas[z, x] = vertices
        self.assertTrue(np.isfinite(atlas).all())
        self.assertEqual(count, 2 * (rows - 1) * (cols - 1))

    def test_long_narrow_terrain_at_index_limit(self):
        cells = 65535 // 6
        heights = np.zeros((2, cells + 1))
        for grid in (heights, heights.T):
            terrain = Terrain3D(grid)
            mesh = terrain.geometry()
            self.assertEqual(mesh.index_count, cells * 6)
            self.assertEqual(int(mesh.indices.max()), mesh.vertex_count - 1)
            self.assertEqual(len(list(terrain.geometries())), 1)

    def test_invalid_data_and_samples(self):
        for heights in ([], [0, 1], [[0, 1]], [[1], [2]], [[1, 2], [3]]):
            with self.assertRaises(ValueError):
                Terrain3D(heights)
        for bad in (np.inf, np.nan, 1e42):
            with self.assertRaises(ValueError):
                Terrain3D([[0, bad], [1, 2]])
        for bad in ("1", 1j):
            with self.assertRaises(TypeError):
                Terrain3D([[0, bad], [1, 2]])
        data = [[0, 1], [2, 3]]
        for size in (-1, 0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                Terrain3D(data, cell_size=size)
        terrain = Terrain3D(data)
        for x, z in ((-0.01, 0), (1.01, 0), (0, 1.01), (0, np.nan)):
            with self.assertRaises(ValueError):
                terrain.sample_height(x, z)
            with self.assertRaises(ValueError):
                terrain.sample_normal(x, z)
