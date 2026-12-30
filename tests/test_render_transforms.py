"""Check transform costs by counting operations instead of timing frames."""

import unittest
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from kivy.lang import Builder

from kivyfn.three import Node3D, Shader
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl.context import BindTransform
from kivyfn.three.math.matrix import Matrix3, Matrix4
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Cube


@contextmanager
def count_work():
    counts = Counter()

    def track(method, key):
        def call(*args, **kwargs):
            counts[key] += 1
            return method(*args, **kwargs)

        return call

    inverse = track(np.linalg.inv, "inverse")
    model = track(Matrix4.to_uniform, "model")
    normal = track(Matrix3.to_uniform, "normal")
    with (
        patch.object(np.linalg, "inv", inverse),
        patch.object(Matrix4, "to_uniform", model),
        patch.object(Matrix3, "to_uniform", normal),
    ):
        yield counts


class TransformTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        layout = Builder.load_string("FloatLayout:\n    Scene:\n")
        self.scene = layout.children[0]
        self.renderer = self.scene.renderer
        self.parent = Node3D()
        self.cube = Cube(tags={"lit"}, origin=Vector3(1, 2, 0))
        self.parent.add_child(self.cube)
        self.scene.root.add_child(self.parent)
        self.renderer.flush()

    def stage(self, name):
        shader = Shader("directional", THREE_SHADER_PATH / "lit/directional")
        return self.scene.create_screen_stage(name, shader, tags={"lit"})

    def binding(self, name):
        active = self.renderer.instances.instances_of(object3d=self.cube)
        return active[name].bind_transform

    def assert_current(self, name):
        binding = self.binding(name)
        world = self.cube.world_matrix.values
        normal = np.eye(4, dtype=np.float32)
        normal[:3, :3] = np.linalg.inv(world[:3, :3].astype(float)).T
        model_value = binding.model_mat.changes["model_mat"]
        normal_value = binding.normal_mat.changes["normal_mat"]
        np.testing.assert_array_equal(model_value.tolist(), world.T)
        np.testing.assert_array_equal(normal_value.tolist(), normal.T)
        return model_value, normal_value

    def test_translation_work_is_independent_of_stage_count(self):
        cubes = [self.cube]
        for _ in range(3):
            cubes.append(Cube(tags={"lit"}))
            self.parent.add_child(cubes[-1])
        self.renderer.flush()
        for n in range(4):
            if n:
                self.stage(str(n))
            with self.subTest(stages=n), count_work() as counts:
                self.parent.translate_by(Vector3(1, 0, 0))
                self.renderer.flush()
                self.assertEqual(counts, {"model": len(cubes)} if n else {})
                self.assertEqual(self.cube.world_position.x, n + 1)
                counts.clear()
                self.renderer.flush()
                self.assertFalse(counts)

    def test_one_conversion_per_matrix_with_distinct_stage_bindings(self):
        self.stage("a")
        self.stage("b")
        self.assertIsNot(self.binding("a"), self.binding("b"))
        with count_work() as counts:
            self.cube.rotate_by(27, Vector3(1, 0, 0))
            self.renderer.flush()
        self.assertEqual(counts, {"inverse": 1, "model": 1, "normal": 1})
        model, normal = self.assert_current("a")
        other_model, other_normal = self.assert_current("b")
        self.assertIs(model, other_model)
        self.assertIs(normal, other_normal)
        snapshot = model.get()
        self.cube.translate_by(Vector3(0, 3, 0))
        self.renderer.flush()
        new_model, new_normal = self.assert_current("a")
        self.assertIsNot(model, new_model)
        self.assertEqual(model.get(), snapshot)
        self.assertIs(normal, new_normal)
        self.assert_current("b")

    def test_parent_rotation_shear_reflection_and_reparent(self):
        self.stage("a")
        self.cube.rotate_by(40, Vector3(0, 1, 0))
        self.renderer.flush()
        self.assert_current("a")
        self.parent.set_scale(Vector3(-2, 0.5, 3))
        self.renderer.flush()
        self.assert_current("a")
        self.parent.rotate_by(12, Vector3(1, 0, 0))
        self.renderer.flush()
        self.assert_current("a")
        self.scene.root.add_child(self.cube)
        self.renderer.flush()
        self.assert_current("a")

    def test_late_stage_and_hidden_instances_follow_current_matrix(self):
        self.stage("original")
        self.cube.set_scale(Vector3(2, 3, 4))
        self.renderer.flush()
        self.stage("late")
        self.assert_current("late")
        self.scene.hide_stage("original")
        self.cube.hide()
        self.parent.rotate_by(25, Vector3(0, 0, 1))
        self.renderer.flush()
        self.cube.show()
        self.scene.show_stage("original")
        self.renderer.flush()
        self.assert_current("original")
        self.assert_current("late")

    def test_last_binding_removal_releases_cached_normal(self):
        self.stage("a")
        self.stage("b")
        self.scene.remove_stage("a")
        with count_work() as counts:
            self.cube.translate_by(Vector3(0, 1, 0))
            self.renderer.flush()
        self.assertEqual(counts, {"model": 1})
        self.cube.untag("lit")
        self.renderer.flush()
        self.assertFalse(self.renderer.instances._normal_cache)
        self.cube.set_scale(Vector3(5, 2, 1))
        self.renderer.flush()
        self.cube.tag("lit")
        self.renderer.flush()
        self.assert_current("b")
        self.parent.remove_child(self.cube)
        self.renderer.flush()
        self.assertFalse(self.renderer.instances._normal_cache)

    def test_singular_matrix_requires_an_inverse_only_when_rendered(self):
        self.cube.set_scale(Vector3(1, 0, 1))
        self.renderer.flush()
        self.assertEqual(self.cube.world_matrix.values[1, 1], 0)
        self.cube.set_scale(Vector3(1, 2, 1))
        self.renderer.flush()
        self.stage("a")
        self.cube.set_scale(Vector3(1, 0, 1))
        with self.assertRaises(np.linalg.LinAlgError):
            self.renderer.flush()
        with self.assertRaises(np.linalg.LinAlgError):
            self.renderer.instances.sync_transform(self.cube)
        self.cube.set_scale(Vector3(2, 1, 1))
        self.renderer.flush()
        self.assert_current("a")

    def test_direct_binding_api_preserves_matrix_layout(self):
        normal = Matrix3(np.arange(9))
        model = Matrix4(np.arange(16))
        binding = BindTransform()
        binding.sync(model_mat=model, normal_mat=normal)
        actual = binding.normal_mat.changes["normal_mat"]
        self.assertEqual(actual.get(), normal.to_matrix4().to_uniform().get())
        actual = binding.model_mat.changes["model_mat"]
        self.assertEqual(actual.get(), model.to_uniform().get())

    def test_stage_removal_releases_scene_viewport_callbacks(self):
        observers = self.scene.scene_viewport.get_property_observers
        keys = ("x", "y", "width", "height")
        active = self.stage("a")
        counts = [len(observers(key)) for key in keys]
        for _ in range(3):
            self.stage("b")
            self.scene.remove_stage("b")
        self.assertEqual([len(observers(key)) for key in keys], counts)
        self.scene.scene_viewport.width = 400
        self.assertEqual(active.viewport.width, 400)
