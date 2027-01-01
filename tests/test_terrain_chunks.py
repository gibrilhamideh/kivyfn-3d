"""Terrain detail changes retain the collision surface and shared edges."""

import unittest

import numpy as np

from kivyfn.three import Terrain3D, TerrainChunk
from kivyfn.three.math.vector import Vector3


class TerrainChunkTests(unittest.TestCase):
    def test_subdivision_follows_the_original_diagonal(self):
        heights = [[0, 2, -3], [4, 12, 1]]
        terrain = Terrain3D(heights, cell_size=2, origin=Vector3(-3, 5, 7))
        fine = terrain.subdivided()
        self.assertEqual(fine.origin, terrain.origin)
        self.assertEqual(fine.cell_size, 1)
        self.assertEqual(fine.heights.shape, (3, 5))
        np.testing.assert_equal(fine.heights[::2, ::2], heights)
        np.testing.assert_equal(fine.heights[1, 1::2], [3, 4.5])
        for x in np.linspace(-3, 1, 17):
            for z in np.linspace(7, 9, 9):
                expected = terrain.sample_height(x, z)
                self.assertEqual(fine.sample_height(x, z), expected)

    def test_ragged_chunks_keep_fine_edges_at_every_level(self):
        z, x = np.mgrid[:10, :14]
        terrain = Terrain3D(np.sin(x + z * z))
        reference = terrain.geometry().vertices.reshape(10, 14, 8)
        chunks = list(terrain.chunks(8, lod_distances=(5, 12)))
        self.assertEqual(len(chunks), 4)
        total = 0
        for chunk in chunks:
            self.assertIsInstance(chunk, TerrainChunk)
            self.assertEqual(len(chunk.levels), 3)
            fine = chunk.levels[0]
            total += fine.triangle_count
            border = self._check_mesh(fine, reference)
            for mesh in chunk.levels[1:]:
                self.assertLessEqual(mesh.triangle_count, fine.triangle_count)
                actual = self._check_mesh(mesh, reference)
                np.testing.assert_equal(actual, border)
        self.assertEqual(total, 2 * 9 * 13)
        largest = max(chunks, key=lambda c: c.levels[0].triangle_count)
        high, medium, low = largest.levels
        self.assertGreater(high.triangle_count, medium.triangle_count)
        self.assertGreater(medium.triangle_count, low.triangle_count)

    def _check_mesh(self, mesh, reference):
        vertices = mesh.vertices.reshape(-1, 8)
        x, z = vertices[:, [0, 2]].astype(int).T
        np.testing.assert_equal(vertices, reference[z, x])
        faces = mesh.indices.reshape(-1, 3)
        a, b, c = vertices[faces, :3].transpose(1, 0, 2)
        areas = np.cross(b - a, c - a)[:, 1]
        self.assertTrue((areas > 0).all())
        self.assertEqual(areas.sum(), 2 * np.ptp(x) * np.ptp(z))

        # Compare actual triangle edges, including every boundary midpoint.
        ids = (z * reference.shape[1] + x)[faces]
        edges = ids[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        pairs, counts = np.unique(np.sort(edges), axis=0, return_counts=True)
        self.assertTrue((counts <= 2).all())
        border = pairs[counts == 1]
        self.assertEqual(len(border), 2 * (np.ptp(x) + np.ptp(z)))
        return border

    def test_selection_uses_actual_bounds_and_outward_hysteresis(self):
        terrain = Terrain3D(
            np.zeros((3, 4)), cell_size=2, origin=Vector3(-3, 100, 7)
        )
        (chunk,) = terrain.chunks(8, lod_distances=(5, 10), hysteresis=1)
        # The far corner is (3, 11), even though this chunk is partial.
        self.assertEqual(chunk.level_at(6, 15), 0)
        self.assertEqual(chunk.level_at(6, 15.1), 1)
        self.assertEqual(chunk.level_at(9, 7, previous=0), 0)
        self.assertEqual(chunk.level_at(9.1, 7, previous=0), 1)
        self.assertEqual(chunk.level_at(8, 7, previous=1), 0)
        self.assertEqual(chunk.level_at(-14, 8, previous=1), 1)
        self.assertEqual(chunk.level_at(-14.1, 8, previous=1), 2)
        self.assertEqual(chunk.level_at(-13, 8, previous=2), 1)

    def test_chunk_limits_and_invalid_settings(self):
        terrain = Terrain3D(np.zeros((105, 105)))
        (chunk,) = terrain.chunks(104)
        (mesh,) = chunk.levels
        self.assertEqual(mesh.indices.dtype, np.uint16)
        self.assertEqual(mesh.index_count, 104 * 104 * 6)
        for size in (0, 105):
            with self.assertRaises(ValueError):
                list(terrain.chunks(size))
        with self.assertRaises(TypeError):
            list(terrain.chunks(4.5))
        for distances in ((0,), (2, 2), (3, 1), (np.nan,), (1, 2, 3)):
            with self.assertRaises(ValueError):
                list(terrain.chunks(4, lod_distances=distances))
        with self.assertRaises(ValueError):
            list(terrain.chunks(4, hysteresis=-1))
