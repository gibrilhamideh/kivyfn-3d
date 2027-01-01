"""Resolve body segments without assuming a particular GLB or skin order."""

from dataclasses import FrozenInstanceError, replace
from math import inf, nan
from unittest import TestCase

from kivyfn.three import RagdollBone, RagdollRig
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3
from kivyfn.three.skinning.skeleton import Skeleton


def skeleton(names, parents):
    return Skeleton(
        "test",
        tuple(names),
        tuple(reversed(range(len(names)))),
        parents,
        tuple(Transform() for _ in names),
    )


def humanoid():
    names = ["Origin", "pelvis", "Spine_2", "spine1", "neck", "HEAD"]
    parents = [-1, 0, 1, 2, 3, 4]
    for side in ("L", "R"):
        arm = len(names)
        for role in ("Upper_Arm", "twist", "Forearm", "Hand"):
            names.append(f"rig:{role}.{side}")
        parents.extend([3, arm, arm + 1, arm + 2])
        leg = len(names)
        for role in ("Thigh", "Shin", "roll", "Foot"):
            names.append(f"{role}_{side}")
        parents.extend([1, leg, leg + 1, leg + 2])
    return names, parents


class RagdollRigTests(TestCase):
    def test_automatic_roles_follow_ancestry_and_skip_helpers(self):
        model = skeleton(*humanoid())
        rig = RagdollRig.humanoid(model)
        self.assertEqual(len(rig.bones), 11)
        by_name = {s.name: s for s in rig.bones}
        self.assertEqual(by_name["torso"].start, 2)
        self.assertEqual(by_name["head"].end, 5)
        self.assertEqual(by_name["right_shin"].end, 21)
        self.assertEqual(by_name["left_forearm"].joint, "hinge")
        attached = {
            s.name: rig.bones[p].name
            for s, p in zip(rig.bones, rig.parents)
            if p != -1
        }
        self.assertEqual(attached["torso"], "pelvis")
        self.assertEqual(attached["right_thigh"], "pelvis")
        self.assertEqual(attached["left_upper_arm"], "torso")
        self.assertEqual(attached["left_forearm"], "left_upper_arm")
        self.assertEqual(attached["head"], "torso")

    def test_exact_override_and_optional_head_tip(self):
        names, parents = humanoid()
        names.extend(["other:Foot.L", "HEAD_END"])
        parents.extend([12, 5])
        model = skeleton(names, parents)
        with self.assertRaisesRegex(ValueError, "left_foot"):
            RagdollRig.humanoid(model)
        explicit = {"left_foot": "other:Foot.L"}
        rig = RagdollRig.humanoid(model, joints=explicit)
        ends = {s.name: s.end for s in rig.bones}
        self.assertEqual(ends["head"], 23)
        self.assertEqual(ends["left_shin"], 22)

    def test_wrong_roles_or_disconnected_limbs(self):
        names, parents = humanoid()
        model = skeleton(names, parents)
        for mapping in (
            {"finger": "HEAD"},
            {"head": "missing"},
            {"left_hand": "Foot_R"},
            {"left_forearm": "rig:Forearm.R"},
        ):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                RagdollRig.humanoid(model, joints=mapping)
        parents[6] = 1
        with self.assertRaisesRegex(ValueError, "left_upper_arm"):
            RagdollRig.humanoid(skeleton(names, parents))

    def test_custom_rig_sorts_and_reuses_equivalent_layouts(self):
        model = skeleton("abcd", [-1, 0, 1, 2])
        root = RagdollBone("base", 0, 1, 4, 0.3, "root")
        end = RagdollBone("end", 2, 3, 2, 0.2, "fixed")
        rig = RagdollRig(model, iter([end, root]))
        self.assertEqual(rig.bones, (root, end))
        self.assertEqual(rig.parents, (-1, 0))
        rig.validate(skeleton("abcd", [-1, 0, 1, 2]))
        with self.assertRaises(ValueError):
            rig.validate(skeleton("abcX", [-1, 0, 1, 2]))
        with self.assertRaises(ValueError):
            rig.validate(skeleton("abcd", [-1, 0, 0, 2]))
        with self.assertRaises(FrozenInstanceError):
            rig.parents = ()

    def test_invalid_segment_graph(self):
        model = skeleton("abcde", [-1, 0, 1, 0, -1])
        root = RagdollBone("base", 0, 1, 4, 0.3, "root")
        child = RagdollBone("arm", 1, 2, 2, 0.2)
        for definitions in (
            (),
            (child,),
            (root, replace(child, name="base")),
            (root, replace(child, start=0)),
            (root, replace(child, end=3)),
            (root, replace(child, end=4)),
            (root, replace(child, end=9)),
            (root, replace(child, joint="root")),
            (replace(root, end=2), child),
        ):
            with self.subTest(b=definitions), self.assertRaises(ValueError):
                RagdollRig(model, definitions)

    def test_settings_and_axis_snapshot(self):
        axis = Vector3(0, 0, 5)
        bone = RagdollBone("leg", 0, 1, 1, 0.2, "hinge", axis=axis)
        axis.z = 0
        self.assertEqual(bone.axis, Vector3(0, 0, 1))
        for invalid in (
            dict(name=" "),
            dict(start=True),
            dict(end=0),
            dict(mass=nan),
            dict(radius=0),
            dict(extension=-0.1),
            dict(joint="unsupported"),
            dict(axis=Vector3.zero()),
            dict(joint="fixed"),
            dict(limits=(1, 2)),
            dict(limits=(-1, inf)),
            dict(swing_limit=0),
            dict(joint="ball", swing_limit=190),
        ):
            with self.assertRaises((ValueError, TypeError)):
                replace(bone, **invalid)
