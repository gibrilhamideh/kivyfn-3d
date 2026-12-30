"""Compare instance culling with independent homogeneous corner tests."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from kivyfn.three.render.frustum import InstanceBounds


def instances(count):
    return np.tile(np.eye(4, dtype=np.float32)[:3], (count, 1, 1))


def perspective(near=1.0, far=10.0):
    clip = np.eye(4, dtype=np.float32)
    clip[2, 2] = -(far + near) / (far - near)
    clip[2, 3] = -2 * far * near / (far - near)
    clip[3] = [0, 0, -1, 0]
    return clip


def brute_force(rows, low, high, clip):
    corners = np.array(list(product(*zip(low, high))), dtype=float)
    points = corners @ rows[:, :, :3].transpose(0, 2, 1)
    points += rows[:, None, :, 3]
    projected = points @ clip[:, :3].T + clip[:, 3]
    xyz = projected[:, :, :3]
    w = projected[:, :, 3:]
    inside = ((xyz >= -w).any(axis=1) & (xyz <= w).any(axis=1)).all(axis=1)
    return np.flatnonzero(inside)


class FrustumTests(unittest.TestCase):
    def test_identity_all_none_empty_and_boundary_roundoff(self):
        rows = instances(19)
        for axis, sign in product(range(3), (-1, 1)):
            i = 1 + 6 * axis + (3 if sign == 1 else 0)
            edge = np.float32(1.5)
            near = np.nextafter(edge, np.float32(2))
            rows[i : i + 3, axis, 3] = np.array([edge, near, 1.51]) * sign
        half = np.full(3, 0.5)
        expected = np.flatnonzero(np.arange(len(rows)) % 3 != 0)
        expected = np.insert(expected, 0, 0)
        for size in (None, 0.1, 1, 10):
            box = InstanceBounds(rows, -half, half, size)
            result = box.select(np.eye(4))
            self.assertEqual(result.dtype, np.intp)
            np.testing.assert_array_equal(result, expected)
            self.assertIsNone(box.select(np.diag([0.2, 0.2, 0.2, 1])))
            outside = np.eye(4)
            outside[1, 3] = 100
            self.assertEqual(box.select(outside).shape, (0,))
            empty = InstanceBounds(rows[:0], -half, half, size)
            self.assertEqual(empty.select(np.eye(4)).shape, (0,))

    def test_perspective_negative_w_and_spanning_boxes(self):
        rows = instances(7)
        rows[:, 2, 3] = [-10.6, -10.5, -1, -0.5, -0.4, 0, 4]
        # All corners of this box are outside, but it contains the frustum.
        rows[-1, :, :3] *= 50
        half = np.full(3, 0.5)
        for size in (None, 1, 20):
            box = InstanceBounds(rows, -half, half, size)
            np.testing.assert_array_equal(
                box.select(perspective()), [1, 2, 3, 6]
            )

    def test_sheared_box_whose_axis_aligned_enclosure_would_pass(self):
        rows = instances(2)
        rows[0, :, :3] = [[1, 0, 0], [-1, 0.04, 0], [0, 0, -0.5]]
        rows[0, :, 3] = [1, 1, 0]
        clip = np.eye(4)
        clip[:2, :2] = [[0.8, 0.8], [-0.8, 0.8]]
        for size in (None, 1, 10):
            box = InstanceBounds(rows, -np.ones(3), np.ones(3), size)
            np.testing.assert_array_equal(box.select(clip), [1])

    def test_random_corners_and_partition_equivalence(self):
        rng = np.random.default_rng(904)
        rows = instances(517)
        rows[:, :, :3] = rng.normal(size=(len(rows), 3, 3))
        rows[:, :, 3] = rng.uniform(-14, 14, size=(len(rows), 3))
        low = np.array([-0.7, -0.3, 0.4])
        high = np.array([0.5, 1.8, 2.2])
        grids = [
            InstanceBounds(rows, low, high, size)
            for size in (None, 0.2, 4, 50)
        ]
        for camera in (np.eye(4), perspective()):
            for _ in range(6):
                view = np.eye(4)
                view[:3] = rng.normal(size=(3, 4))
                clip = camera @ view
                expected = brute_force(rows, low, high, clip)
                for grid in grids:
                    np.testing.assert_array_equal(grid.select(clip), expected)

    def test_only_partial_cells_reach_individual_plane_tests(self):
        rows = instances(6)
        rows[:, 0, 3] = [-20.2, -0.1, 1.1, 1.4, 0.2, 20.1]
        half = np.full(3, 0.2)
        box = InstanceBounds(rows, -half, half, cell_size=1.0)
        with patch.object(box, "_intersects", wraps=box._intersects) as test:
            np.testing.assert_array_equal(box.select(np.eye(4)), [1, 2, 4])
            test.assert_called_once()
            np.testing.assert_array_equal(test.call_args.args[-1], [2, 3])

    def test_mutable_sources_are_snapshotted_but_camera_is_live(self):
        rows = instances(3)
        rows[:, 0, 3] = [-5, 0, 5]
        low, high = -np.ones(3), np.ones(3)
        boxes = [InstanceBounds(rows, low, high, size) for size in (None, 2)]
        rows[:] = 0
        low[:] = high[:] = 100
        for box in boxes:
            clip = np.eye(4)
            np.testing.assert_array_equal(box.select(clip), [1])
            clip[0, 3] = 5
            np.testing.assert_array_equal(box.select(clip), [0])
            clip[0, 3] = -5
            np.testing.assert_array_equal(box.select(clip), [2])

    def test_nonfinite_data_fails_open(self):
        rows = instances(4)
        rows[:, 0, 3] = [0, 5, np.nan, np.inf]
        low, high = -np.ones(3), np.ones(3)
        for size in (None, 2):
            with np.errstate(all="raise"):
                box = InstanceBounds(rows, low, high, size)
                np.testing.assert_array_equal(box.select(np.eye(4)), [0, 2, 3])
                clip = np.eye(4)
                for value in (np.nan, np.inf, -np.inf, np.finfo(float).max):
                    clip[0, 2] = value
                    self.assertIsNone(box.select(clip))
                bad = np.full(3, np.nan)
                for lower in (bad, high + 1):
                    invalid = InstanceBounds(rows, lower, high, size)
                    self.assertIsNone(invalid.select(np.eye(4)))

    def test_large_offsets_and_far_plane_cancellation(self):
        rows = instances(3)
        rows[:, 0, 3] = [1000001.0, 1000001.125, 1000005.0]
        clip = np.eye(4, dtype=np.float32)
        clip[0, 3] = -1000000
        point = np.zeros(3)
        for size in (None, 0.1, 10):
            box = InstanceBounds(rows, point, point, size)
            np.testing.assert_array_equal(box.select(clip), [0, 1])
        rows[:, 0, 3] = 0
        rows[:, 2, 3] = [-0.01, -1000.0, -2000.0]
        clip = perspective(0.01, 1000)
        box = InstanceBounds(rows, point, point, 5)
        np.testing.assert_array_equal(box.select(clip), [0, 1])
