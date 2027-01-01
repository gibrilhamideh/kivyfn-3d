"""Water locomotion, flow and orientation-independent stroke sampling."""

from unittest import TestCase

import numpy as np

from kivyfn.three import SwimmingController, SwimPose, WaterSample
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3
from kivyfn.three.skinning.skeleton import Skeleton


class SwimmingTests(TestCase):
    def setUp(self):
        self.swim = SwimmingController()
        self.lake = WaterSample(3, 7, Vector3.zero())
        self.stop = Vector3.zero()

    def test_wading_entry_and_exit_use_hysteresis(self):
        swim = self.swim
        swim.update(0.1, 2.1, self.lake, self.stop)
        self.assertTrue(swim.wading)
        self.assertTrue(0 < swim.wade_scale < 1)
        swim.update(0.1, 1.7, self.lake, self.stop)
        self.assertTrue(swim.swimming)
        swim.update(0.1, 1.87, self.lake, self.stop)
        self.assertTrue(swim.swimming)
        swim.update(0.1, 2.0, self.lake, self.stop)
        self.assertTrue(swim.wading)
        self.assertFalse(swim.swimming)
        swim.update(0.1, 4, None, self.stop)
        self.assertFalse(swim.wading)
        self.assertEqual(swim.wade_scale, 1)

    def test_sink_hold_and_resurface_at_nonzero_water_level(self):
        swim = self.swim
        y = self.lake.level - swim.immersion

        def move(seconds, lift=0):
            nonlocal y
            for _ in range(int(seconds * 120)):
                step = swim.update(
                    1 / 120, y, self.lake, self.stop, vertical=lift
                )
                y += step.y

        move(1, -1)
        self.assertTrue(swim.diving)
        move(2)
        self.assertAlmostEqual(y, 3 - swim.immersion - 2.5, places=4)
        move(6, -1)
        self.assertAlmostEqual(y, -4 + 0.08, places=4)
        move(4, 1)
        move(2)
        self.assertFalse(swim.diving)
        self.assertAlmostEqual(y, 3 - swim.immersion, places=5)
        self.assertLess(swim.effort, 1e-4)

    def test_flow_and_drag_with_normalized_diagonal_input(self):
        swim = self.swim
        river = WaterSample(0, 3, Vector3(0, 0, 1))
        for _ in range(120):
            swim.update(1 / 60, -1.31, river, self.stop)
        self.assertAlmostEqual(swim.velocity.z, 1, places=4)
        for _ in range(120):
            swim.update(1 / 60, -1.31, river, Vector3(1, 0, 1), running=True)
        relative = swim.velocity - river.flow
        self.assertAlmostEqual(relative.length, swim.fast_speed, places=3)
        swim.update(0.1, 3 - swim.immersion, self.lake, self.stop)
        self.assertTrue(0 < swim.velocity.length < relative.length)
        swim.reset()
        self.assertEqual(swim.velocity, self.stop)
        self.assertFalse(swim.swimming)

    def test_reject_bad_limits(self):
        for key in ("speed", "immersion", "buoyancy", "drag"):
            with self.assertRaises(ValueError):
                SwimmingController(**{key: 0})
        with self.assertRaises(ValueError):
            self.swim.update(-1, 0, None, self.stop)


def _skeleton():
    return Skeleton(
        "test", ("pelvis", "alpha", "beta", "gamma", "head"),
        (0, 1, 2, 3, 4), np.array([-1, 0, 1, 2, 0]),
        tuple(Transform(Vector3(0, 1, 0)) for _ in range(5)),
    )


class StrokeTests(TestCase):
    def test_rotation_of_parent_basis_and_repeatable_phase(self):
        skeleton = _skeleton()
        basis = Quaternion.from_axis_angle(Vector3(0, 1, 0), 126)
        stroke = SwimPose(skeleton, right_arm=(1, 2, 3), head=4, basis=basis)
        idle = stroke.sample(0, 0)[1].rotation.copy()
        self.assertLess(abs(idle.dot(stroke.sample(0.25, 0)[1].rotation)), 1)
        reach = stroke.sample(0, 1)[1].rotation.copy()
        hand = (basis * reach).rotate_vector(Vector3(0, 1, 0))
        self.assertGreater(hand.y, 0.85)
        self.assertLess(hand.z, 0)
        self.assertLess(abs(reach.dot(stroke.sample(0.5, 1)[1].rotation)), 0.9)
        self.assertAlmostEqual(reach.dot(stroke.sample(1, 1)[1].rotation), 1)
        original = skeleton.bone_local_transforms[1]
        self.assertEqual(original.rotation.w, 1)

    def test_reject_disconnected_or_shared_limbs(self):
        with self.assertRaises(ValueError):
            SwimPose(_skeleton(), left_arm=(1, 3, 2))
        with self.assertRaises(ValueError):
            SwimPose(_skeleton(), left_leg=(1, 2, 3), head=2)
