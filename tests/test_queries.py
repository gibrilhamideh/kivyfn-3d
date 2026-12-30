"""Ray and Boolean queries must leave cached world transforms intact."""

import unittest
from unittest.mock import patch

import numpy as np
from kivy.lang import Builder

from kivyfn.three import Node3D
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.controls.interaction import RaycastPicker
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3
from kivyfn.three.modifiers.boolean import BooleanModifier
from kivyfn.three.primitives import Cube


class RayTests(unittest.TestCase):
    def setUp(self):
        transform = Transform(translation=Vector3(3, 1, 2))
        self.cube = Cube(size=2, transform=transform)
        self.before = self.cube.world_matrix.values.copy()
        self.direction = Vector3(0, 0, -1)

    def test_repeated_hits(self):
        for _ in range(2):
            hit = self.cube.intersects_ray(Vector3(3, 1, 10), self.direction)
            self.assertIsNotNone(hit)
            distance, point = hit
            self.assertAlmostEqual(distance, 7)
            np.testing.assert_allclose(tuple(point), (3, 1, 3))
            np.testing.assert_array_equal(
                self.cube.world_matrix.values, self.before
            )

    def test_bounds_and_triangle_misses(self):
        for x in (20, 4.25):
            with self.subTest(x=x):
                origin = Vector3(x, 1, 10)
                self.assertIsNone(
                    self.cube.intersects_ray(origin, self.direction)
                )
                np.testing.assert_array_equal(
                    self.cube.world_matrix.values, self.before
                )

    def test_picker_compares_world_distances_under_scaled_parent(self):
        bootstrap()
        scene = Builder.load_string("FloatLayout:\n    Scene:\n").children[0]
        parent = Node3D()
        parent.set_translation(Vector3(3, 1, 2))
        parent.set_scale(Vector3(2, 3, 4))
        parent.rotate_by(90, Vector3(0, 1, 0))
        far = Cube(size=2, pickable=True)
        far.set_translation(Vector3(0, 0, 1))
        parent.add_child(far)
        scene.root.add_child(parent)
        near = Cube(size=2, pickable=True)
        near.set_translation(Vector3(13, 1, 2))
        scene.root.add_child(near)
        scene.renderer.flush()

        # The far cube is just 2.5 units away in its scaled local space.
        picker = RaycastPicker("test")
        picker.attach(scene)
        ray = Vector3(21, 1, 2), Vector3(-1, 0, 0)
        with patch.object(picker, "make_ray", return_value=ray):
            for target, x in ((near, 14), (far, 11)):
                hit = picker.pick(None)
                self.assertIs(hit.target, target)
                self.assertAlmostEqual(hit.distance, 21 - x, places=5)
                np.testing.assert_allclose(
                    tuple(hit.point), (x, 1, 2), atol=1e-5
                )
                near.pickable = False


class BooleanTests(unittest.TestCase):
    def test_result_preserves_an_independent_origin(self):
        base = Cube(origin=Vector3(1, 2, 0))
        result = BooleanModifier().apply_to_object(base)
        self.assertIsNot(result.origin, base.origin)
        self.assertEqual(tuple(result.origin), tuple(base.origin))

    def test_repeated_single_and_multiple_cutters(self):
        base = Cube(transform=Transform(translation=Vector3(3, 1, 2)))
        shifted = Cube(transform=Transform(translation=Vector3(4, 5, 6)))
        cutters = [Cube(), shifted]
        nodes = [base, *cutters]
        before = [node.world_matrix.values.copy() for node in nodes]
        modifier = BooleanModifier()

        # Exercise conversion through the public API without a mesh backend.
        with patch.object(
            modifier, "_apply_geometries", return_value=base.geometry
        ) as apply:
            for count in (1, 2, 1, 2):
                modifier.apply_to_object(base, cutters=cutters[:count])
                geometries = apply.call_args.kwargs["cutter_geometries"]
                centers = [tuple(g.bounds.center) for g in geometries]
                self.assertEqual(centers, [(-3, -1, -2), (1, 4, 4)][:count])
                for node, values in zip(nodes, before):
                    np.testing.assert_array_equal(
                        node.world_matrix.values, values
                    )
