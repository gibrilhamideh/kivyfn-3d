"""Instanced picks use the last renderer flush and keep the group target."""

import unittest
from unittest.mock import patch

import numpy as np
from kivy.lang import Builder

from kivyfn.three import InstancedMesh3D, Material, Node3D
from kivyfn.three.assets import instanced_mesh
from kivyfn.three.assets.geometry import Geometry
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.controls.interaction import (
    InteractionController,
    RaycastPicker,
    RenderIdPicker,
)
from kivyfn.three.math.vector import Vector3
from kivyfn.three.primitives import Cube


class InstancePickingTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.flush = self.scene.renderer.flush
        self.addCleanup(self.flush)
        self.addCleanup(self.scene.root.clear_children)
        self.direction = Vector3(0, 0, -1)

    def attach(self, geometry=None, parent=None):
        if geometry is None:
            geometry = Cube(2).geometry
        with patch.object(instanced_mesh, "get_graphics_capabilities"):
            mesh = InstancedMesh3D(geometry, Material(), pickable=True)
        (parent or self.scene.root).add_child(mesh)
        return mesh

    def test_empty_and_shifting_visible_rows(self):
        mesh = self.attach()
        ray = Vector3(4, 0, 10), self.direction
        self.flush()
        self.assertIsNone(mesh.intersects_ray(*ray))
        self.assertIsNone(mesh.get_local_bounds())
        self.assertIsNone(self.scene.root.get_local_bounds())
        self.assertEqual(mesh.get_anchor_position("center"), Vector3.zero())
        left = mesh.add_instance(Vector3(-4, 0, 0))
        far = mesh.add_instance(Vector3(4, 0, 0))
        near = mesh.add_instance(Vector3(4, 0, 4))
        self.flush()
        self.assertIsNone(mesh.intersects_ray(Vector3(0, 0, 10), ray[1]))
        triangles = mesh.collider.iter_triangles
        with patch.object(
            mesh.collider, "iter_triangles", wraps=triangles
        ) as f:
            distance, point, handle = mesh.raycast_instance(*ray)
            f.assert_called_once_with()
        self.assertIs(handle, near)
        self.assertEqual((distance, point), (5, Vector3(4, 0, 5)))
        self.assertEqual(mesh.intersects_ray(*ray), (distance, point))
        left.remove()
        near.hide()
        self.flush()
        self.assertIs(mesh.raycast_instance(*ray)[2], far)
        near.show()
        far.remove()
        self.flush()
        self.assertIs(mesh.raycast_instance(*ray)[2], near)
        near.remove()
        self.flush()
        self.assertIsNone(mesh.intersects_ray(*ray))
        self.assertIsNone(self.scene.root.get_local_bounds())

    def test_bounds_follow_visible_copies_and_group_transform(self):
        mesh = self.attach()
        mesh.set_translation(Vector3(0, 5, 0))
        item = mesh.add_instance(Vector3(5, 0, 0), scale=Vector3(2, -3, 1))
        item.rotate_by(90, Vector3(0, 0, 1))
        other = mesh.add_instance(Vector3(11, 0, 0))
        self.flush()
        bounds = mesh.get_local_bounds()
        np.testing.assert_allclose(tuple(bounds.min), (2, -2, -1), atol=1e-6)
        np.testing.assert_allclose(tuple(bounds.max), (12, 2, 1), atol=1e-6)
        anchor = self.scene.root.get_anchor_position("center")
        np.testing.assert_allclose(tuple(anchor), (7, 5, 0), atol=1e-6)
        other.hide()
        self.flush()
        center = mesh.get_anchor_position("center")
        np.testing.assert_allclose(tuple(center), (5, 0, 0), atol=1e-6)
        item.hide()
        self.flush()
        self.assertIsNone(mesh.get_local_bounds())

    def test_pending_edits_wait_for_renderer_flush(self):
        mesh = self.attach()
        item = mesh.add_instance(Vector3(4, 0, 0))
        ray = Vector3(4, 0, 10), self.direction
        self.flush()
        item.set_translation(Vector3(-3, 0, 0))
        self.assertIs(mesh.raycast_instance(*ray)[2], item)
        self.assertEqual(mesh.get_geometry_bounds().center, Vector3(4, 0, 0))
        self.flush()
        self.assertIsNone(mesh.raycast_instance(*ray))
        self.assertEqual(mesh.get_geometry_bounds().center, Vector3(-3, 0, 0))
        self.assertIsNone(mesh.intersects_ray(Vector3.zero(), Vector3.zero()))

    def test_ray_under_nonuniform_rotated_parent(self):
        parent = Node3D()
        parent.set_scale(Vector3(2, 3, 4))
        parent.rotate_by(41, Vector3(0, 1, 0))
        parent.set_translation(Vector3(5, 1, 2))
        self.scene.root.add_child(parent)
        mesh = self.attach(parent=parent)
        mesh.rotate_by(19, Vector3(1, 1, 0))
        item = mesh.add_instance(Vector3(3, 0, 0), scale=Vector3(-2, 1, 0.5))
        item.rotate_by(90, Vector3(0, 1, 0))
        self.flush()
        world = mesh.world_matrix
        before = world.values.copy()
        origin = world.transform_point(Vector3(8, 0, 0))
        expected = world.transform_point(Vector3(3.5, 0, 0))
        direction = (expected - origin) * 2
        distance, point, handle = mesh.raycast_instance(origin, direction)
        self.assertIs(handle, item)
        self.assertAlmostEqual(distance, (expected - origin).length, places=5)
        np.testing.assert_allclose(tuple(point), tuple(expected), atol=1e-5)
        np.testing.assert_array_equal(world.values, before)
        parent.hide()
        self.flush()
        self.assertIsNone(mesh.intersects_ray(origin, direction))

    def test_unindexed_triangle_miss_inside_bounds(self):
        positions = np.array([0, 0, 0, 2, 0, 0, 0, 2, 0], dtype=np.float32)
        geo = Geometry(fmt=[(b"v_pos", 3, "float")], vertices=positions)
        mesh = self.attach(geo)
        handle = mesh.add_instance(Vector3(3, 0, 1))
        self.flush()
        self.assertEqual(mesh.get_anchor_position("center"), Vector3(4, 1, 1))
        ray = Vector3(4.5, 1.5, 8), self.direction
        self.assertTrue(mesh.collider.intersects_bounds(*ray))
        self.assertIsNone(mesh.raycast_instance(*ray))
        hit = mesh.raycast_instance(Vector3(3.5, 0.5, 8), self.direction)
        self.assertEqual(hit, (7, Vector3(3.5, 0.5, 1), handle))

    def test_nearest_object_and_id_refinement(self):
        mesh = self.attach()
        item = mesh.add_instance(Vector3(5, 0, 0))
        ordinary = Cube(2, pickable=True)
        ordinary.set_translation(Vector3(5, 0, 3))
        self.scene.root.add_child(ordinary)
        self.flush()
        picker = RaycastPicker("main")
        picker.attach(self.scene)
        ray = Vector3(5, 0, 10), self.direction
        with patch.object(picker, "make_ray", return_value=ray):
            hit = picker.pick(None)
            self.assertIs(hit.target, ordinary)
            self.assertIsNone(hit.instance)
            ordinary.pickable = False
            hit = picker.pick(None)
            self.assertIs(hit.target, mesh)
            self.assertIs(hit.instance, item)
            self.assertEqual(hit.distance, 9)
        picker = RenderIdPicker("id")
        picker.attach(self.scene)
        with (
            patch.object(picker, "make_ray", return_value=ray),
            patch.object(
                picker, "read_render_id", return_value=mesh.render_id
            ),
        ):
            hit = picker.pick(None)
            self.assertIs(hit.target, mesh)
            self.assertIs(hit.instance, item)
            self.assertEqual(hit.point, Vector3(5, 0, 1))
            item.hide()
            self.flush()
            self.assertIsNone(picker.pick(None))

    def test_drag_and_release_keep_pressed_handle(self):
        mesh = self.attach()
        mesh.add_instance(Vector3(-3, 0, 0))
        right = mesh.add_instance(Vector3(3, 0, 0))
        self.flush()
        events = []

        def record(_, event):
            events.append((event.target, event.instance))

        mesh.bind(on_press=record, on_drag=record, on_release=record)
        picker = RaycastPicker("main")
        controller = InteractionController(picker)
        controller.attach(self.scene)
        rays = [(Vector3(x, 0, 10), self.direction) for x in (3, -3, -3)]
        with patch.object(picker, "make_ray", side_effect=rays):
            self.assertTrue(controller.on_touch_down(None))
            self.assertTrue(controller.on_touch_move(None))
            self.assertTrue(controller.on_touch_up(None))
        self.assertEqual(events, [(mesh, right)] * 3)
        self.assertIsNone(controller.pressed)
