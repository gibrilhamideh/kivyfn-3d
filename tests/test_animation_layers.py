"""Verify weighted masks, additive rotation order and independent clocks."""

from dataclasses import FrozenInstanceError
from unittest import TestCase
from unittest.mock import patch

from test_animation_graph import clip
from test_skinning import make_model

from kivyfn.three import AnimationGraph, BoneMask, SkeletonPose
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3

X, Y = Vector3(1, 0, 0), Vector3(0, 1, 0)
turn = Quaternion.from_axis_angle


class LayerTests(TestCase):
    def setUp(self):
        self.model = make_model()
        self.skeleton = self.model.skin.skeleton
        self.a = SkeletonPose(self.skeleton)
        self.b = SkeletonPose(self.skeleton)
        self.out = SkeletonPose(self.skeleton)
        self.mask = BoneMask(self.skeleton, {"hand": 1})

    def test_subtrees_inherit_exclude_and_override_once(self):
        weights = {"arm": 0.4}
        mask = BoneMask(self.skeleton, weights)
        weights["hand"] = 0
        self.assertEqual(mask.weights, (0.4, 0.4))
        self.assertEqual(BoneMask(self.skeleton, weights).weights, (0.4, 0))
        node = BoneMask(self.skeleton, {"arm": 1}, descendants=False)
        self.assertEqual(node.weights, (1, 0))
        with self.assertRaises(FrozenInstanceError):
            node.weights = ()

    def test_masked_override_uses_short_arc_and_local_weights(self):
        mask = BoneMask(self.skeleton, {"hand": 0.5})
        self.b[0].translation = X * 20
        self.b[1].translation = Y * 6
        self.b[1].scale = X * 4 + Vector3.one()
        self.b[1].rotation = -turn(Y, 100)
        self.out.layer(self.a, self.b, mask, 0.5)
        self.assertEqual(self.out[0].translation, X)
        self.assertEqual(self.out[1].translation, Y * 3)
        self.assertEqual(self.out[1].scale, Vector3.one() + X)
        self.assertAlmostEqual(abs(self.out[1].rotation.dot(turn(Y, 25))), 1)
        self.out[0].translation.x = 123
        self.assertEqual(self.a[0].translation, X)

    def test_additive_reference_in_parent_axes_and_in_place_stack(self):
        ref = SkeletonPose(self.skeleton)
        ref[1].rotation = turn(X, 35)
        self.a[1].rotation = turn(X, 75)
        self.b[1].rotation = turn(Y, 90) * ref[1].rotation
        self.b[1].translation += X * 4
        self.b[1].scale += Y * 2
        self.a.layer(self.a, self.b, self.mask, 0.5, reference=ref)
        actual = self.a[1]
        self.assertEqual(actual.translation, Y * 2 + X * 2)
        self.assertEqual(actual.scale, Vector3.one() + Y)
        expect = turn(Y, 45) * turn(X, 75)
        self.assertAlmostEqual(abs(actual.rotation.dot(expect)), 1)
        self.a.layer(self.a, ref, self.mask, reference=ref)
        self.assertAlmostEqual(abs(actual.rotation.dot(expect)), 1)

    def test_zero_weight_and_aliasing_do_not_modify_inputs(self):
        self.b[1].translation = X * 8
        self.out.layer(self.a, self.b, self.mask, 0)
        self.assertEqual(self.out[1].translation, Y * 2)
        self.b.layer(self.a, self.b, self.mask, 0.5)
        self.assertEqual(self.b[1].translation, Y + X * 4)
        self.out.layer(self.a, self.b, self.mask)
        self.out[1].translation.x = 0
        self.assertEqual(self.b[1].translation.x, 4)

    def test_two_graphs_one_final_write(self):
        lower = AnimationGraph("move")
        lower.add_state("move", clip(2, 6), loop=True)
        upper = AnimationGraph("reach")
        upper.add_state("reach", clip(0, 6, target=1))
        walk, reach = lower.bind(self.model), upper.bind(self.model)
        with patch.object(self.model, "mark_bones_dirty") as dirty:
            base = walk.tick(0.5, apply=False)
            overlay = reach.tick(0.25, apply=False)
            self.out.layer(base, overlay, self.mask)
            self.out.apply(self.model)
            dirty.assert_called_once_with()
        self.assertAlmostEqual(self.out[0].translation.x, 4)
        self.assertAlmostEqual(self.out[1].translation.x, 1.5)
        self.assertEqual(base[1].translation, Y * 2)
        self.assertEqual(walk.phase, 0.5)
        self.assertEqual(reach.phase, 0.25)

    def test_invalid_weights_and_layout_fail_before_writing(self):
        for value in (-0.1, 1.01, float("nan"), float("inf"), True):
            with self.assertRaises((TypeError, ValueError)):
                BoneMask(self.skeleton, {"arm": value})
            with self.assertRaises((TypeError, ValueError)):
                self.out.layer(self.a, self.b, self.mask, value)
        with self.assertRaises(ValueError):
            BoneMask(self.skeleton, {"missing": 1})
        other = make_model().skin.skeleton
        other.bone_names = ("arm", "arm")
        with self.assertRaises(ValueError):
            BoneMask(other, {"arm": 1})
        with self.assertRaises(ValueError):
            self.out.layer(self.a, self.b, BoneMask(other, {}))
        with self.assertRaises(ValueError):
            self.out.layer(
                self.a, self.b, self.mask, reference=SkeletonPose(other)
            )
        self.assertEqual(self.out[0].translation, X)
