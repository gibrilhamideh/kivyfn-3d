"""Hierarchy batching must preserve the public flat skeleton order."""

import unittest
from unittest.mock import patch

import numpy as np

from kivyfn.three.math.matrix import Matrix4
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3
from kivyfn.three.skinning.skeleton import Skeleton
from kivyfn.three.skinning.skin import Skin

# Two interleaved trees with shared, skipped and repeated parent indices.
BRANCHES = (-1, 0, 1, 1, 2, 0, 5, 6, -1, 8, 9, 8, 11, 12, 11, 0)


def make_skeleton(parents):
    names = tuple(f"bone{i}" for i in range(len(parents)))
    indices = tuple(range(100, 100 + len(names)))
    poses = tuple(Transform(Vector3(i, i % 4, -i)) for i in indices)
    return Skeleton("rig", names, indices, np.asarray(parents), poses)


def ordered_world(rig, root):
    result = np.empty_like(rig.bone_world_array)
    for i in range(rig.bone_count):
        parent = int(rig.parent_bone_indices[i])
        source = root.values if parent < 0 else result[parent]
        result[i] = source @ rig.bone_local_array[i]
    return result


class SkeletonTests(unittest.TestCase):
    def setUp(self):
        self.root = Matrix4()
        self.root.values[0] = (-1, 0.25, 0, 5)
        self.root.values[1] = (0, 2, -0.5, 7)

    def check_pose(self, rig):
        world = rig.bone_world_array
        world.fill(np.nan)
        local = rig.bone_local_array.copy()
        expected = ordered_world(rig, self.root)
        rig.sync_bones(self.root)
        self.assertIs(rig.bone_world_array, world)
        np.testing.assert_array_equal(rig.bone_local_array, local)
        np.testing.assert_allclose(world, expected, rtol=1e-6, atol=1e-6)

    def test_one_product_per_level_and_reused_buffers(self):
        rig = make_skeleton(BRANCHES)
        plan = rig._hierarchy
        self.assertTrue(plan.packed)
        buffers = plan.local, plan.world, plan.scratch
        for i in range(3):
            self.root.values[2, 3] += 0.75
            rig.set_bone_scale(1, Vector3(-2, i, 0.5))
            rig.set_bone_translation(8, Vector3(3, 7, i))
            rig.bone_local_array[5, 0, 1] += 0.125
            with patch.object(np, "matmul", wraps=np.matmul) as multiply:
                self.check_pose(rig)
            self.assertEqual(multiply.call_count, 4)
            self.assertIs(rig._hierarchy, plan)
            self.assertIs(plan.local, buffers[0])
            self.assertIs(plan.world, buffers[1])
            self.assertIs(plan.scratch, buffers[2])

    def test_level_order_needs_no_reordering(self):
        for parents in (
            [-1] * 16,
            [-1] + [0] * 63,
            [-1] * 4 + list(range(12)),
            [-1, 0, 0, 0, 1, 2, 1, 3, 2, 3, 3],
        ):
            with self.subTest(parents=parents):
                rig = make_skeleton(parents)
                self.assertFalse(rig._hierarchy.packed)
                self.check_pose(rig)

    def test_small_rigs_and_long_chains_stay_ordered(self):
        for parents in ([-1], [-1, 0, 0], range(-1, 127)):
            rig = make_skeleton(parents)
            self.assertIsNone(rig._hierarchy)
            self.check_pose(rig)

    def test_public_parent_edits_and_restoration(self):
        parents = np.array(BRANCHES, dtype=np.int32)
        rig = make_skeleton(parents)
        self.check_pose(rig)
        parents[5] = 3
        self.check_pose(rig)
        rig.parent_bone_indices = np.arange(rig.bone_count, dtype=float) - 1
        self.check_pose(rig)
        rig.parent_bone_indices = np.array(BRANCHES, dtype=np.int32)
        self.check_pose(rig)

    def test_replaced_arrays_and_precision(self):
        rig = make_skeleton(BRANCHES)
        self.check_pose(rig)
        rig.bone_local_array = rig.bone_local_array[::-1].copy()
        rig.bone_world_array = np.empty_like(rig.bone_world_array)[::-1]
        self.check_pose(rig)
        rig.bone_local_array = rig.bone_local_array.astype(np.float64)
        rig.bone_world_array = rig.bone_world_array.astype(np.float64)
        rig.bone_local_array[0, 1, 3] += 1e-8
        self.check_pose(rig)
        expected = ordered_world(rig, self.root)
        np.testing.assert_array_equal(rig.bone_world_array, expected)

    def test_shortened_arrays_cannot_silently_duplicate_bones(self):
        for name in ("bone_local_array", "parent_bone_indices"):
            with self.subTest(name=name), self.assertRaises(IndexError):
                rig = make_skeleton(BRANCHES)
                setattr(rig, name, getattr(rig, name)[:-1])
                rig.sync_bones(self.root)

    def test_joint_order_and_independent_skeletons(self):
        rig = make_skeleton(BRANCHES)
        other = make_skeleton(BRANCHES)
        self.assertIsNot(rig._hierarchy.world, other._hierarchy.world)
        joints = (13, 7, 1, 8)
        names = tuple(rig.bone_names[i] for i in joints)
        indices = tuple(rig.bone_indices[i] for i in joints)
        inverse = tuple(Matrix4() for _ in indices)
        skin = Skin("mesh", rig, names, indices, np.array(joints), inverse)
        self.check_pose(rig)
        other.set_bone_translation(0, Vector3(-8, 2, 1))
        self.check_pose(other)
        skin.sync_skin()
        expected = ordered_world(rig, self.root)[list(joints)]
        np.testing.assert_allclose(skin.skin_array, expected)
        for joint, index in zip(indices, joints):
            self.assertEqual(rig.require_bone(joint), index)


if __name__ == "__main__":
    unittest.main()
