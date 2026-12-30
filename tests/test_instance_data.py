"""CPU-side instance data, independent of an active instancing backend."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from kivyfn.three.assets.instances import Instance3D, InstanceCollection
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3


class InstanceDataTests(unittest.TestCase):
    def setUp(self):
        self.changed = Mock()
        self.data = InstanceCollection(self.changed)

    def test_empty_and_unchanged_commits(self):
        data = self.data
        self.assertEqual(data.matrices.shape, (0, 3, 4))
        self.assertEqual(data.instances, ())
        self.assertEqual(data.visible_instances, ())
        self.assertEqual(data.add_instances(np.empty((0, 3))), ())
        data.set_translations(np.empty((0, 3)))
        data.clear_instances()
        data.commit()
        self.changed.assert_not_called()
        self.assertEqual(data.revision, 0)
        self.assertEqual(data.dirty_range, (0, 0))

        handle = data.add_instance()
        self.assertIsInstance(handle, Instance3D)
        self.assertTrue(handle.visible)
        self.assertEqual(data.instance_count, 1)
        self.assertEqual(data.visible_instance_count, 1)
        self.assertEqual(data.matrices.shape, (0, 3, 4))
        self.changed.assert_called_once_with()
        data.commit()
        np.testing.assert_array_equal(data.matrices[0], np.eye(4)[:3])
        handle.show()
        handle.set_translation(Vector3.zero())
        handle.set_scale(Vector3.one())
        handle.set_rotation(Quaternion.identity())
        data.set_translations(np.zeros((1, 3)))
        data.commit()
        self.changed.assert_called_once_with()
        self.assertEqual(data.revision, 1)
        self.assertEqual(data.dirty_range, (0, 1))

    def test_affine_rows_match_node_and_inputs_are_copied(self):
        t = Vector3(4, -3, 9)
        q = Quaternion(2, -3, 1, 2)
        s = Vector3(-1.5, 2, 3)
        reference = Transform(t, q, s)
        handle = self.data.add_instance(t, q, s)
        t.x = q.z = s.y = 12
        handle.translation.z = 11
        handle.rotation.w = 11
        handle.scale.x = 11
        self.data.commit()
        self.assertEqual(tuple(handle.translation), (4, -3, 9))
        self.assertEqual(tuple(handle.scale), (-1.5, 2, 3))
        np.testing.assert_allclose(
            tuple(handle.rotation), tuple(reference.rotation)
        )
        self.assert_matrix(reference)

        axis = Vector3(1, 2, -1)
        for item in (reference, handle):
            item.translate_by(Vector3(-3, 1, 0))
            item.rotate_by(37, axis)
            item.scale_by(Vector3(0.5, -2, 4))
        self.data.commit()
        self.assert_matrix(reference)
        for item in (reference, handle):
            item.set_translation(Vector3(5, 3, 2))
            item.set_scale(Vector3(1, 2, -2))
            item.set_rotation(Quaternion.from_axis_angle(axis, -64))
        self.data.commit()
        self.assert_matrix(reference)

    def assert_matrix(self, reference):
        np.testing.assert_allclose(
            self.data.matrices[0], reference.matrix.values[:3], atol=1e-6
        )

    def test_bulk_reuses_packed_rows_and_handles(self):
        data = self.data
        rows = np.arange(30000, dtype=np.float32).reshape(-1, 3)
        with patch.object(Transform, "__init__", side_effect=AssertionError):
            handles = data.add_instances(rows)
            rows[1:] = 0
            handles[3].set_scale(Vector3(1, -2, 4))
            data.commit()
            packed = data.matrices
            lookup = data.visible_instances
            self.assertTrue(packed.flags.c_contiguous)
            self.assertEqual(packed.dtype, np.float32)
            self.assertEqual(packed.shape, (10000, 3, 4))
            self.assertEqual(tuple(handles[1].translation), (3, 4, 5))
            self.assertEqual(len({h.id for h in handles}), 10000)
            data.set_translations(rows)
            data.commit()
            self.assertIs(data.matrices, packed)
            self.assertIs(data.visible_instances, lookup)
            np.testing.assert_array_equal(packed[:, :, 3], rows)
            np.testing.assert_array_equal(
                packed[3, :, :3], np.diag([1, -2, 4])
            )
            self.assertEqual(data.dirty_range, (1, 10000))

    def test_sparse_changes_coalesce_in_visible_order(self):
        data = self.data
        rows = np.zeros((7, 3), dtype=np.float32)
        handles = data.add_instances(rows)
        handles[0].hide()
        handles[3].visible = False
        data.commit()
        self.assertEqual(data.dirty_range, (0, 5))
        self.changed.reset_mock()
        handles[2].set_translation(Vector3.one())
        handles[5].set_scale(Vector3(1, 2, -1))
        self.changed.assert_called_once_with()
        data.commit()
        self.assertEqual(data.dirty_range, (1, 4))
        self.assertEqual(data.revision, 2)
        self.assertEqual(data.matrices[1, 1, 3], 1)
        self.assertEqual(data.matrices[3, 2, 2], -1)
        data.commit()
        self.assertEqual(data.dirty_range, (1, 4))
        self.assertEqual(data.revision, 2)
        self.changed.assert_called_once_with()

        rows[2] = 1
        rows[4] = (7, 8, 9)
        data.set_translations(rows)
        data.commit()
        self.assertEqual(data.dirty_range, (2, 3))
        rows[3] = (1, 2, 3)
        data.set_translations(rows)
        data.commit()
        self.assertEqual(data.dirty_range, (0, 0))
        self.assertEqual(tuple(handles[3].translation), (1, 2, 3))
        handles[3].show()
        data.commit()
        self.assertEqual(data.dirty_range, (0, 6))
        np.testing.assert_array_equal(data.matrices[:, :, 3], rows[1:])

    def test_hidden_edits_do_not_expand_visible_uploads(self):
        data = self.data
        rows = np.zeros((5, 3))
        a, b, c, d, e = data.add_instances(rows)
        a.hide()
        e.hide()
        data.commit()
        a.translate_by(Vector3.one())
        e.set_scale(Vector3.one() * 2)
        data.commit()
        self.assertEqual(data.dirty_range, (0, 0))
        rows[0] = 2
        rows[-1] = 3
        data.set_translations(rows)
        data.commit()
        self.assertEqual(data.dirty_range, (0, 0))
        e.translate_by(Vector3.one())
        c.translate_by(Vector3.one())
        a.translate_by(Vector3.one())
        data.commit()
        self.assertEqual(data.dirty_range, (1, 2))
        self.assertEqual(data.visible_instances, (b, c, d))
        np.testing.assert_array_equal(data.matrices[1, :, 3], np.ones(3))

    def test_removal_hide_and_clear_keep_surviving_ids_and_order(self):
        data = self.data
        rows = np.arange(12).reshape(4, 3)
        a, b, c, d = data.add_instances(rows)
        ids = [item.id for item in (a, b, c, d)]
        data.commit()
        a.remove()
        b.hide()
        b.hide()
        d.hide()
        self.assertEqual(data.instances, (b, c, d))
        self.assertEqual(data.instance_count, 3)
        self.assertEqual(data.visible_instance_count, 1)
        self.assertEqual(data.visible_instances, (a, b, c, d))
        data.commit()
        self.assertEqual(data.visible_instances, (c,))
        np.testing.assert_array_equal(data.matrices[0, :, 3], rows[2])

        data.remove_instance(b)
        d.show()
        c.translate_by(Vector3.one())
        data.commit()
        self.assertEqual([item.id for item in data.instances], ids[2:])
        self.assertEqual(data.visible_instances, (c, d))
        np.testing.assert_array_equal(data.matrices[0, :, 3], rows[2] + 1)
        np.testing.assert_array_equal(data.matrices[1, :, 3], rows[3])
        c.hide()
        d.hide()
        data.commit()
        self.assertEqual(data.visible_instance_count, 0)
        self.assertEqual(data.matrices.shape, (0, 3, 4))
        data.clear_instances()
        self.assertEqual(data.instance_count, 0)
        newer = data.add_instance()
        self.assertNotIn(newer.id, ids)
        data.commit()
        self.assertEqual(data.visible_instances, (newer,))
        self.assertEqual(data.dirty_range, (0, 1))

    def test_invalid_handles_cannot_modify_another_row(self):
        data = self.data
        removed = data.add_instance()
        removed.remove()
        cleared = data.add_instance()
        data.clear_instances()
        current = data.add_instance()
        data.commit()
        self.changed.reset_mock()
        for handle in (removed, cleared):
            with self.assertRaises(ValueError):
                handle.remove()
            with self.assertRaises(ValueError):
                handle.hide()
            with self.assertRaises(ValueError):
                handle.set_translation(Vector3.one())
            with self.assertRaises(ValueError):
                _ = handle.rotation
        foreign = InstanceCollection(Mock()).add_instance()
        with self.assertRaises(ValueError):
            data.remove_instance(foreign)
        with self.assertRaises(TypeError):
            data.remove_instance(None)
        self.changed.assert_not_called()
        self.assertEqual(data.instances, (current,))
        self.assertTrue(current.visible)

    def test_bad_bulk_input_is_atomic(self):
        data = self.data
        rows = np.arange(6).reshape(2, 3)
        handles = data.add_instances(rows)
        data.commit()
        self.changed.reset_mock()
        for malformed in (
            np.zeros(3),
            np.zeros((2, 2)),
            np.zeros((2, 3, 1)),
            np.zeros((2, 3), dtype=complex),
            np.full((2, 3), "3"),
            [[0, 0, 0], [0, np.nan, 0]],
            [[0, 0, 0], [np.inf, 0, 0]],
            [[0, 0, 0], [0, 0, 1e40]],
        ):
            for change in (data.set_translations, data.add_instances):
                with self.assertRaises((TypeError, ValueError)):
                    change(malformed)
        with self.assertRaises(ValueError):
            data.set_translations(np.zeros((3, 3)))
        self.changed.assert_not_called()
        self.assertEqual(data.instances, handles)
        data.commit()
        self.assertEqual(data.revision, 1)
        np.testing.assert_array_equal(data.matrices[:, :, 3], rows)

    def test_bad_transform_input_is_atomic(self):
        data = self.data
        item = data.add_instance()
        data.commit()
        self.changed.reset_mock()
        bad = Vector3(1, 2, np.nan)
        zero = Quaternion(0, 0, 0, 0)
        for change in (
            lambda: data.add_instance(translation=bad),
            lambda: data.add_instance(scale=Vector3.zero()),
            lambda: data.add_instance(rotation=zero),
            lambda: item.translate_by(bad),
            lambda: item.set_translation(Vector3(1e40, 0, 0)),
            lambda: item.set_rotation(zero),
            lambda: item.rotate_by(0, Vector3.zero()),
            lambda: item.rotate_by(np.inf, Vector3.one()),
            lambda: item.set_scale(Vector3(1e-60, 1, 1)),
            lambda: item.scale_by(Vector3(2, 3, 0)),
            lambda: item.set_scale(bad),
        ):
            with self.assertRaises(ValueError):
                change()
        with self.assertRaises(TypeError):
            item.visible = 1
        with self.assertRaises(TypeError):
            item.set_translation((1, 2, 3))
        self.changed.assert_not_called()
        data.commit()
        self.assertEqual(data.revision, 1)
        self.assertEqual(data.instances, (item,))
        np.testing.assert_array_equal(data.matrices[0], np.eye(4)[:3])
