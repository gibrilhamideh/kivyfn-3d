"""Resolve in pose order, independent of GLB indices and naming style."""

from dataclasses import FrozenInstanceError
from unittest import TestCase

import numpy as np

from kivyfn.three import HumanoidJointMap
from kivyfn.three.math.transform import Transform
from kivyfn.three.skinning.skeleton import Skeleton

NAMES = ("base", "body", "a.L", "a.R", "b.L", "b.R", "c.L", "c.R", "spare")
PARENTS = (-1, 0, 1, 1, 2, 3, 4, 5, 0)
JOINTS = {
    "left_thigh": "a.L",
    "left_shin": "b.L",
    "left_foot": "c.L",
    "right_thigh": "a.R",
    "right_shin": "b.R",
    "right_foot": "c.R",
}


def rig(names=NAMES, parents=PARENTS):
    return Skeleton(
        "test",
        names,
        tuple(range(90, 81, -1)),
        np.array(parents),
        tuple(Transform() for _ in names),
    )


class HumanoidJointMapTests(TestCase):
    def test_interleaved_chains_and_explicit_pelvis(self):
        skeleton = rig()
        result = HumanoidJointMap.resolve(skeleton, JOINTS)
        self.assertEqual(result.pelvis_path, (0, 1))
        self.assertEqual(result.pelvis, 1)
        self.assertEqual(result.left_leg, (2, 4, 6))
        self.assertEqual(result.right_leg, (3, 5, 7))
        named = JOINTS | {"pelvis": "body"}
        self.assertEqual(HumanoidJointMap.resolve(skeleton, named), result)
        with self.assertRaises(FrozenInstanceError):
            result.pelvis_path = (0,)

    def test_explicit_name_can_disambiguate_qualified_aliases(self):
        names = (*NAMES[:6], "one:C.L", "c.R", "two:c.l")
        skeleton = rig(names)
        aliases = {role: (name,) for role, name in JOINTS.items()}
        resolve = HumanoidJointMap.resolve
        self.assertIsNone(resolve(skeleton, aliases=aliases))
        exact = {"left_foot": "one:C.L"}
        result = resolve(skeleton, exact, aliases=aliases)
        self.assertEqual(result.left_leg, (2, 4, 6))
        self.assertIsNone(resolve(skeleton, JOINTS, aliases=aliases))
        exact["left_foot"] = "two:c.l"
        self.assertIsNone(resolve(skeleton, exact, aliases=aliases))

    def test_missing_repeated_unknown_or_wrong_bindings(self):
        skeleton = rig()
        partial = JOINTS.copy()
        partial.pop("left_shin")
        for mapping in (
            partial,
            JOINTS | {"left_foot": "absent"},
            JOINTS | {"left_foot": "c.R"},
            JOINTS | {"left_foot": "spare"},
            JOINTS | {"pelvis": "base"},
            JOINTS | {"wrong_role": "body"},
        ):
            with self.subTest(mapping=mapping):
                self.assertIsNone(HumanoidJointMap.resolve(skeleton, mapping))
        duplicate = rig((*NAMES[:-1], "a.L"))
        self.assertIsNone(HumanoidJointMap.resolve(duplicate, JOINTS))

    def test_reject_broken_links_and_separate_pelvises(self):
        for index, parent in ((3, 0), (4, 1), (6, 5), (7, -1), (2, -1)):
            parents = list(PARENTS)
            parents[index] = parent
            with self.subTest(index=index):
                skeleton = rig(parents=parents)
                self.assertIsNone(HumanoidJointMap.resolve(skeleton, JOINTS))
