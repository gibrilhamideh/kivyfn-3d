"""Projected size, stable per-handle history and cube seam selection."""

import unittest
from itertools import product

import numpy as np

from kivyfn.three.assets.instances import InstanceCollection
from kivyfn.three.math.vector import Vector3
from kivyfn.three.render.frustum import InstanceBounds
from kivyfn.three.render.lod import LODSelector


def perspective():
    clip = np.eye(4)
    clip[3] = [0, 0, -1, 0]
    return clip


def brute_force(row, corners, matrices, eye=None):
    points = corners @ row[:, :3].T + row[:, 3]
    largest = 0
    for matrix in matrices:
        transformed = points @ matrix[:, :3].T + matrix[:, 3]
        low = transformed.min(axis=0)
        high = transformed.max(axis=0)
        center = (low + high) * 0.5
        radius = (high - low) * 0.5
        if eye is None:
            if high[3] < 0:
                continue
            if low[3] <= 0:
                return np.inf
            value = radius[1] / center[3]
        else:
            if np.all(low[:3] <= eye) and np.all(eye <= high[:3]):
                return np.inf
            value = radius[:3].max() / np.max(np.abs(center[:3] - eye))
        largest = max(largest, value)
    return largest


class LODSelectionTests(unittest.TestCase):
    def setUp(self):
        self.data = InstanceCollection(lambda: None)
        self.low, self.high = -np.ones(3), np.ones(3)
        self.selector = LODSelector((0.5, 0.25, 0.125, 0), 0)

    def place(self, *depths):
        positions = np.zeros((len(depths), 3))
        positions[:, 2] = depths
        handles = self.data.add_instances(positions)
        self.data.commit()
        return handles

    def planar(self, selected=None, bias=1.0, clips=None):
        return self.selector.select(
            self.data,
            selected,
            clips or [perspective()],
            InstanceBounds(self.data.matrices, self.low, self.high),
            bias,
        )

    def check(self, result, *expected):
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), len(expected))
        for rows, wanted in zip(result, expected):
            self.assertEqual(rows.dtype, np.intp)
            np.testing.assert_array_equal(rows, wanted)

    def faded(self, selected=None, bias=1.0, height=None):
        clip = perspective() if height is None else np.diag([1, height, 1, 1])
        bounds = InstanceBounds(self.data.matrices, self.low, self.high)
        levels, fades, visible = self.selector.select_faded(
            self.data, selected, [clip], bounds, bias
        )
        self.assertEqual(len(levels), len(visible))
        for rows, weights in zip(levels, fades, strict=True):
            self.assertEqual(weights.dtype, np.float32)
            self.assertEqual(weights.shape, rows.shape)
        return levels, fades, visible

    def test_fade_endpoints_and_reversing_without_history(self):
        self.place(0)
        self.selector = LODSelector((0.5, 0), 0.3, fade_width=0.25)
        for height in (0.375, 0.4375, 0.5, 0.5625, 0.625, 0.4375, 0.375):
            levels, fades, visible = self.faded(height=height)
            self.assertEqual(visible, (1, 0) if height >= 0.5 else (0, 1))
            if height in (0.375, 0.625):
                expected = ([0], []) if height == 0.625 else ([], [0])
                self.check(levels, *expected)
                np.testing.assert_array_equal(np.concatenate(fades), [0])
            else:
                self.check(levels, [0], [0])
                weight = (height - 0.375) * 4
                np.testing.assert_array_equal(fades, [[weight], [-weight]])

    def test_faded_streams_preserve_order_and_count_primary_once(self):
        self.place(-4, -2, -8, -20, -1, -3)
        self.selector = LODSelector((0.5, 0.25, 0), 0.1, 0.2)
        selected = np.array([5, 0, 2, 4, 2, 1])
        levels, fades, visible = self.faded(selected)
        self.check(levels, [1, 4], [0, 1, 5], [0, 2])
        self.assertEqual(visible, (2, 2, 1))
        np.testing.assert_array_equal(selected, [5, 0, 2, 4, 2, 1])
        np.testing.assert_array_equal(fades[0], [0.5, 0])
        np.testing.assert_array_equal(fades[1], [0.5, -0.5, 0])
        np.testing.assert_array_equal(fades[2], [-0.5, 0])
        levels, fades, visible = self.faded(selected, bias=2.0)
        self.check(levels, [0, 1, 4, 5], [0, 2], [2])
        self.assertEqual(visible, (4, 1, 0))
        np.testing.assert_array_equal(fades[1], [-0.5, 0.5])

    def test_close_thresholds_never_draw_three_meshes(self):
        self.place(0)
        self.selector = LODSelector((0.5, 0.4375, 0), 0.0, 0.8)
        for height in (0.5, 0.484375, 0.46875, 0.453125, 0.4375):
            levels, fades, visible = self.faded(height=height)
            self.assertEqual(sum(visible), 1)
            if height == 0.46875:
                self.check(levels, [], [0], [])
                np.testing.assert_array_equal(fades[1], [0])
            elif height > 0.46875:
                self.check(levels, [0], [0], [])
            else:
                self.check(levels, [], [0], [0])
        for height, expected in ((0.9, (1, 0, 0)), (0.1, (0, 0, 1))):
            levels, fades, visible = self.faded(height=height)
            self.assertEqual(visible, expected)
            self.assertEqual(tuple(map(len, levels)), expected)
            np.testing.assert_array_equal(np.concatenate(fades), [0])

    def test_empty_culled_and_disabled_fades(self):
        self.selector = LODSelector((0.5, 0), 0, 0.2)
        self.check(self.faded()[0], [], [])
        self.place(-2)
        levels, _, visible = self.faded(np.array([], dtype=np.intp))
        self.check(levels, [], [])
        self.assertEqual(visible, (0, 0))
        self.selector = LODSelector((0.5, 0), 0.2)
        for height in (0.6, 0.45):
            levels, fades, visible = self.faded(height=height)
            self.check(levels, [0], [])
            self.assertEqual(visible, (1, 0))
            np.testing.assert_array_equal(fades[0], [0])

    def test_threshold_ties_bias_and_sorted_selection(self):
        self.place(-2, -4, -8, -16, -3, -5)
        self.check(self.planar(), [0], [1, 4], [2, 5], [3])
        self.check(self.planar(bias=2), [0, 1, 4], [2, 5], [3], [])
        selected = np.array([5, 0, 2, 4, 2])
        self.check(self.planar(selected), [0], [4], [2, 5], [])
        np.testing.assert_array_equal(selected, [5, 0, 2, 4, 2])
        self.check(self.planar(np.empty(0, dtype=int)), [], [], [], [])
        self.selector = LODSelector((0,), 0.2)
        self.check(self.planar(selected), [0, 2, 4, 5])

    def test_orthographic_depth_invariant_with_reflection(self):
        a, b, c = self.place(-20, 0, 100)
        a.set_scale(Vector3(1, -0.5, 1))
        b.set_scale(Vector3(1, 2, 1))
        c.set_scale(Vector3(-0.25, 1, 4))
        c.rotate_by(90, Vector3(0, 0, 1))
        self.data.commit()
        clip = np.diag([2, 0.3, 0.01, 1])
        self.check(self.planar(clips=[clip]), [1], [], [0], [2])

    def test_eye_crossing_and_behind_other_model(self):
        self.place(-3, -1, -0.2, 0, 0.5, 1, 3)
        self.high[1] = 0.01
        self.low[1] = -0.01
        with np.errstate(all="raise"):
            self.check(self.planar(), [1, 2, 3, 4, 5], [], [], [0, 6])
        self.high[1], self.low[1] = 1, -1
        front = perspective()
        back = perspective()
        back[3, 2] = 1
        for clips in ([front, back], [back, front]):
            self.check(
                self.planar(clips=clips), [1, 2, 3, 4, 5], [0, 6], [], []
            )

    def test_relative_hysteresis_and_multilevel_jumps(self):
        self.place(0)
        self.selector = LODSelector((0.5, 0.125, 0), 0.25)
        for height, expected in (
            (0.45, 1),
            (0.56, 1),
            (0.625, 0),
            (0.375, 0),
            (0.374, 1),
            (0.05, 2),
            (0.14, 2),
            (0.16, 1),
            (0.8, 0),
            (0.05, 2),
            (0.8, 0),
        ):
            clip = np.diag([1, height, 1, 1])
            levels = self.planar(clips=[clip])
            self.assertEqual(
                [i for i, rows in enumerate(levels) if len(rows)], [expected]
            )

    def test_history_survives_culling_and_follows_live_handles(self):
        a, b, c = self.place(-1.5, -3, -1.5)
        self.selector = LODSelector((0.5, 0), 0.2)
        self.check(self.planar(), [0, 2], [1])
        # A and C shrink below the nominal threshold. B grows above it.
        self.data.set_translations([[0, 0, -2.2], [0, 0, -1.9], [0, 0, -2.2]])
        self.data.commit()
        self.check(self.planar(np.array([1])), [], [1])
        self.check(self.planar(), [0, 2], [1])
        a.hide()
        c.hide()
        self.data.commit()
        self.check(self.planar(), [], [0])
        d = self.data.add_instance(Vector3(0, 0, -1.9))
        self.data.commit()
        self.check(self.planar(), [1], [0])
        b.remove()
        a.show()
        c.show()
        d.set_translation(Vector3(0, 0, -2.2))
        self.data.commit()
        self.check(self.planar(), [0, 1, 2], [])
        for item in (a, c, d):
            item.hide()
        self.data.commit()
        self.check(self.planar(), [], [])
        c.show()
        self.data.commit()
        self.check(self.planar(), [0], [])
        self.data.clear_instances()
        self.place(-2.2)
        self.check(self.planar(), [], [0])

    def test_overlapping_hysteresis_bands_hold_the_previous_level(self):
        self.place(-2)
        self.selector = LODSelector((0.6, 0.5, 0.4, 0), 0.5)
        self.check(self.planar(), [], [0], [], [])
        self.check(self.planar(bias=0.2), [], [], [], [0])
        self.check(self.planar(), [], [], [], [0])
        self.check(self.planar(bias=2), [0], [], [], [])
        self.check(self.planar(), [0], [], [], [])

    def test_fresh_rows_and_independent_camera_histories(self):
        self.place(-1.5, -1.5)
        self.selector = LODSelector((0.5, 0), 0.2)
        self.check(self.planar(np.array([0])), [0], [])
        self.data.set_translations([[0, 0, -2.2], [0, 0, -2.2]])
        self.data.commit()
        self.check(self.planar(), [0], [1])
        self.selector = LODSelector((0.5, 0), 0.2)
        self.check(self.planar(), [], [0, 1])

    def test_cube_dominant_face_shared_seam_and_eye_inside(self):
        eye = np.array([2, -1, 5])
        offsets = np.array(
            [[4, 4, 0], [-4, 0, -4], [0, 0, 8], [0, 0, 0], [1, 0, 0]]
        )
        self.data.add_instances(eye + offsets)
        self.data.commit()
        self.selector = LODSelector((1, 0.12, 0), 0)
        bounds = InstanceBounds(self.data.matrices, self.low, self.high)
        args = [np.eye(4)], bounds
        with np.errstate(all="raise"):
            rows = self.selector.select(self.data, None, *args, 0.5, eye)
        self.check(rows, [3, 4], [0, 1], [2])
        indices = np.array([1, 2])
        rows = self.selector.select(self.data, indices, *args, 1, eye)
        self.check(rows, [], [1, 2], [])

    def test_cube_shares_hysteresis_between_dominant_faces(self):
        (item,) = self.place(-1.5)
        selector = LODSelector((0.5, 0), 0.2)

        def select():
            bounds = InstanceBounds(self.data.matrices, self.low, self.high)
            return selector.select(
                self.data, None, [np.eye(4)], bounds, 1, np.zeros(3)
            )

        self.check(select(), [0], [])
        item.set_translation(Vector3(-2.2, 0, -1.2))
        self.data.commit()
        self.check(select(), [0], [])
        item.set_translation(Vector3(0, 3, 1))
        self.data.commit()
        self.check(select(), [], [0])

    def test_random_corners_with_offset_bounds_and_sheared_models(self):
        rng = np.random.default_rng(197)
        handles = self.data.add_instances(rng.uniform(-20, 20, size=(150, 3)))
        for handle in handles:
            handle.set_scale(Vector3(*rng.uniform(-2, 2, 3)))
            handle.rotate_by(rng.uniform(-180, 180), Vector3(1, 2, 3))
        self.data.commit()
        original = self.data.matrices.copy()
        low, high = np.array([-1.7, -1, 0]), np.array([0.1, 1.1, 4])
        corners = np.array(list(product(*zip(low, high))))
        models = [np.eye(4), np.eye(4)]
        models[1][:3] = [[-2, 1, 0, 5], [1, 3, 2, 1], [1, 0, 2, 10]]
        thresholds = (0.8, 0.3, 0.15, 0)
        selector = LODSelector(thresholds, 0)
        bounds = InstanceBounds(self.data.matrices, low, high)
        for eye in (None, np.array([3, -2, 1])):
            matrices = (
                models
                if eye is not None
                else [perspective() @ m for m in models]
            )
            rows = selector.select(self.data, None, matrices, bounds, 0.8, eye)
            expected = [[] for _ in thresholds]
            for i, row in enumerate(original):
                size = brute_force(row, corners, matrices, eye) * 0.8
                for level, threshold in enumerate(thresholds):
                    if size >= threshold:
                        expected[level].append(i)
                        break
            self.check(rows, *expected)
        np.testing.assert_array_equal(self.data.matrices, original)
