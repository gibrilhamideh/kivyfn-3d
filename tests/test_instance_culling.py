"""Exercise camera-specific selections with real Kivy draw callbacks."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from kivy.graphics import opengl as gl
from kivy.lang import Builder

from kivyfn.three import (
    Camera,
    InstancedMesh3D,
    InstancedModel3D,
    Material,
    Node3D,
    Shader,
    get_graphics_capabilities,
)
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl.instancing import VertexArray
from kivyfn.three.math.vector import Vector3
from kivyfn.three.parsers.obj import ObjAsset, ObjBlueprint
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Cube
from kivyfn.three.render.renderer import RenderStats


class CullingTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        caps = get_graphics_capabilities()
        if not caps.supports_instancing:
            self.skipTest(caps.reason)
        self.scene = Builder.load_string("Scene:")
        self.root = self.scene.root
        self.renderer = self.scene.renderer
        self.shader = Shader("id", THREE_SHADER_PATH / "passes/id")
        self.addCleanup(self.shader.destroy)
        self.camera = Camera(projection="orthographic", ortho_size=6, far=30)
        self.main = self.stage("main", self.camera)
        self.addCleanup(self.renderer.flush)
        self.addCleanup(self.root.clear_children)

    def stage(self, name, camera):
        stage = self.scene.create_texture_2d_stage(
            name,
            self.shader,
            "id_color",
            tags={"x"},
            size=96,
            camera=camera,
            use_render_id=True,
        )
        self.addCleanup(stage.target.texture.delete)
        self.addCleanup(self.scene.remove_stage, name)
        self.addCleanup(camera.detach, stage.view)
        return stage

    def mesh(self, *, cull=True, cells=None, arrays=False):
        g = Cube().geometry
        if arrays:
            vertices = g.vertices.reshape(-1, g.stride)[g.indices].ravel()
            g = replace(g, vertices=vertices, indices=g.indices[:0])
        mesh = InstancedMesh3D(
            g, Material(), tags={"x"}, frustum_culling=cull, cell_size=cells
        )
        self.root.add_child(mesh)
        return mesh

    def draw(self, group):
        self.renderer.flush()
        self.scene.canvas.ask_update()
        self.scene.canvas.draw()
        self.assertIsNone(group.render_error)
        self.assertEqual(gl.glGetError(), 0)
        return self.renderer.get_stats("main")

    def pixels(self, stage):
        raw = stage.target.read_pixels()
        return np.frombuffer(raw, np.uint8).reshape(96, 96, 4)[:, :, 3]

    def test_options_and_default_draw_all(self):
        for cell in (-1, 0, np.inf, np.nan):
            with self.subTest(cell=cell), self.assertRaises(ValueError):
                self.mesh(cells=cell)
        for cell in (True, "3"):
            with self.assertRaises(TypeError):
                self.mesh(cells=cell)
        with self.assertRaises(TypeError):
            self.mesh(cull=1)
        with self.assertRaises(ValueError):
            self.mesh(cull=False, cells=2)
        group = self.mesh(cull=False)
        self.assertFalse(group.frustum_culling)
        self.assertIsNone(group.cell_size)
        group.add_instance(Vector3(100, 0, 0))
        self.assertEqual(self.draw(group), RenderStats(1, 1, 1, 12))

    def test_two_views_equal_counts_and_camera_only_changes(self):
        mesh = self.mesh(cells=2)
        mesh.add_instances([[-2, 0, 0], [12, 0, 0]])
        self.assertTrue(mesh.frustum_culling)
        self.assertEqual(mesh.cell_size, 2)
        self.draw(mesh)
        other = Camera(projection="orthographic", ortho_size=6)
        other.set_look_at(Vector3(10, 0, 10), Vector3(10, 0, 0))
        right = self.stage("right", other)
        expected = RenderStats(1, 1, 1, 12, 1)
        self.assertEqual(self.draw(mesh), expected)
        self.assertEqual(self.renderer.get_stats("right"), expected)
        left_image = self.pixels(self.main)
        right_image = self.pixels(right)
        self.assertTrue(left_image[:, :32].any())
        self.assertFalse(left_image[:, 64:].any())
        self.assertTrue(right_image[:, 64:].any())
        self.assertFalse(right_image[:, :32].any())
        self.camera.set_look_at(other.position, other.target)
        self.assertEqual(self.draw(mesh), expected)
        np.testing.assert_array_equal(self.pixels(self.main), right_image)
        self.camera.set_look_at(Vector3(0, 0, 10), Vector3.zero())
        self.assertEqual(self.draw(mesh), expected)
        np.testing.assert_array_equal(self.pixels(self.main), left_image)
        np.testing.assert_array_equal(self.pixels(right), right_image)

    def test_handle_visibility_pending_edits_and_offscreen_raycast(self):
        mesh = self.mesh(arrays=True)
        a, b, c = mesh.add_instances([[20, 0, 0], [1, 0, 0], [50, 0, 0]])
        c.hide()
        self.assertEqual(self.draw(mesh), RenderStats(1, 1, 1, 12, 1))
        self.assertEqual(mesh.visible_instance_count, 2)
        self.assertEqual(mesh.instances, (a, b, c))
        ray = Vector3(20, 0, 10), Vector3(0, 0, -1)
        self.assertIs(mesh.raycast_instance(*ray)[2], a)
        self.assertEqual(mesh.get_geometry_bounds().max.x, 20.5)
        b.set_translation(Vector3(10, 0, 0))
        self.assertEqual(self.renderer.get_stats().visible_instances, 1)
        with patch.object(VertexArray, "draw_arrays") as call:
            self.assertEqual(self.draw(mesh), RenderStats(1, 0, 0, 0, 2))
            call.assert_not_called()
        self.assertFalse(self.pixels(self.main).any())
        a.remove()
        c.show()
        mesh.set_translations([[10, 0, 0], [-1, 0, 0]])
        self.assertEqual(self.draw(mesh), RenderStats(1, 1, 1, 12, 1))
        self.assertTrue(self.pixels(self.main)[:, :48].any())
        self.assertEqual(mesh.instances, (b, c))
        mesh.hide()
        self.assertEqual(self.draw(mesh), RenderStats(1, 0, 0, 0))
        mesh.show()
        mesh.clear_instances()
        self.assertEqual(self.draw(mesh), RenderStats(1, 0, 0, 0))

    def test_group_parent_viewport_and_perspective(self):
        mesh = self.mesh()
        parent = Node3D()
        self.root.add_child(parent)
        parent.add_child(mesh)
        mesh.add_instances([[0, 2.5, 0], [0, 0, 20], [0, 0, -30]])
        self.assertEqual(self.draw(mesh), RenderStats(1, 1, 1, 12, 2))
        self.main.viewport.local_viewport.height = 32
        self.assertEqual(self.draw(mesh), RenderStats(1, 0, 0, 0, 3))
        self.camera.projection = "perspective"
        self.camera.fov = 90
        self.assertEqual(self.draw(mesh), RenderStats(1, 1, 1, 12, 2))
        self.camera.far = 60
        self.assertEqual(self.draw(mesh), RenderStats(1, 2, 1, 24, 1))
        parent.set_translation(Vector3(200, 0, 0))
        self.assertEqual(self.draw(mesh), RenderStats(1, 0, 0, 0, 3))
        self.root.add_child(mesh)
        self.assertEqual(self.draw(mesh), RenderStats(1, 2, 1, 24, 1))

    def test_camera_and_group_offsets_do_not_shrink_edge_padding(self):
        x = 1_000_000
        self.camera.set_look_at(Vector3(x, 0, 10), Vector3(x, 0, 0))
        self.camera.ortho_size = 4.05
        mesh = self.mesh(cells=1)
        mesh.set_translation(Vector3(x, 0, 0))
        # Float32 world coordinates can round the first copy into view.
        mesh.add_instances([[2.5251, 0, 0], [10, 0, 0]])
        self.assertEqual(self.draw(mesh), RenderStats(1, 1, 1, 12, 1))

    def test_sparse_and_skipped_uploads(self):
        mesh = self.mesh(cells=4)
        a, b, c = mesh.add_instances([[-2, 0, 0], [20, 0, 0], [2, 0, 0]])
        expected = RenderStats(1, 2, 1, 24, 1)
        self.assertEqual(self.draw(mesh), expected)
        bounds = mesh._culling.bounds()
        with (
            patch.object(bounds, "select", wraps=bounds.select) as select,
            patch.object(gl, "glBufferData", wraps=gl.glBufferData) as alloc,
            patch.object(
                gl, "glBufferSubData", wraps=gl.glBufferSubData
            ) as upload,
        ):
            self.draw(mesh)
            select.assert_not_called()
            self.camera.ortho_size = 7
            self.draw(mesh)
            select.assert_called_once()
            b.set_translation(Vector3(30, 0, 0))
            self.draw(mesh)
            upload.assert_not_called()
            c.set_translation(Vector3(1, 0, 0))
            self.draw(mesh)
            self.assertEqual(upload.call_args.args[1:3], (48, 48))
            a.set_translation(Vector3(-1, 0, 0))
            self.renderer.flush()
            self.assertEqual(self.renderer.get_stats(), expected)
            c.set_translation(Vector3(2, 0, 0))
            self.draw(mesh)
            self.assertEqual(upload.call_args.args[1:3], (0, 96))
            alloc.assert_not_called()

    def test_model_bounds_and_stream_lifetime(self):
        a = ObjAsset("body", Cube().geometry, tags={"body"})
        b = ObjAsset("top", Cube().geometry, tags={"top"})
        b.transform.set_translation(Vector3(0, 5, 0))
        model = InstancedModel3D(
            ObjBlueprint({"a": a, "b": b}),
            tags={"x"},
            frustum_culling=True,
            cell_size=4,
        )
        body, top = model.parts
        self.assertTrue(top.frustum_culling)
        model.add_instances([[0, -5, 0], [20, 0, 0]])
        self.root.add_child(model)
        self.root.remove_child(model)
        self.root.add_child(model)
        expected = RenderStats(1, 2, 2, 24, 2)
        self.assertEqual(self.draw(model), expected)
        self.assertTrue(self.pixels(self.main).any())
        draw = body._draws[self.main]
        stream = draw.transforms
        self.assertIs(stream, top._draws[self.main].transforms)
        model.translate_by(Vector3(10, 0, 0))
        self.assertEqual(self.draw(model), RenderStats(1, 0, 0, 0, 4))
        top.translate_by(Vector3(-10, 0, 0))
        self.assertEqual(self.draw(model), expected)
        self.assertTrue(self.pixels(self.main).any())
        body.untag("x")
        self.assertEqual(self.draw(model), RenderStats(1, 1, 1, 12, 1))
        self.assertTrue(stream.name)
        top.untag("x")
        self.assertEqual(self.draw(model), RenderStats(1, 0, 0, 0))
        self.assertFalse(stream.name)
        self.assertFalse(model._culling._stages)
        model.tag("x")
        self.assertEqual(self.draw(model), expected)

    def test_point_shadow_faces_and_seam_are_counted_independently(self):
        shader = Shader("depth-cube", THREE_SHADER_PATH / "passes/depth-cube")
        self.addCleanup(shader.destroy)
        cube = self.scene.create_texture_cube_stage(
            "point", shader, "shadow_map", tags={"x"}, size=32
        )
        self.addCleanup(cube.target.texture.delete)
        self.addCleanup(self.scene.remove_stage, "point")
        cube.view.position = Vector3.zero()
        cube.view.far = 20
        cube.apply_uniform("shadow_far", 20.0)
        mesh = self.mesh()
        mesh.add_instances([[5, 0, 0], [5, 0, 5], [-6, 0, 0], [0, 0, 50]])
        self.scene.hide_stage("main")
        self.renderer.flush()
        expected = RenderStats(6, 3, 3, 48, 1)
        self.assertEqual(self.renderer.get_stats(), expected)
        self.draw(mesh)
        self.assertEqual(self.renderer.get_stats("point"), expected)
        buffers = mesh._draws[cube]._face_arrays
        self.assertEqual(len(buffers), 3)
        self.assertIsNone(cube.target.bound_face)
        with patch.object(gl, "glBufferSubData") as upload:
            self.draw(mesh)
            upload.assert_not_called()
        cube.view.position = Vector3(0, 0, 45)
        self.draw(mesh)
        self.assertEqual(
            self.renderer.get_stats(), RenderStats(6, 1, 1, 12, 3)
        )
