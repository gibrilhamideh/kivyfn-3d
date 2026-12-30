"""Exercise actual Kivy draws, shared uploads and error recovery."""

import unittest
from dataclasses import replace
from unittest.mock import PropertyMock, patch

import numpy as np
from kivy.clock import Clock
from kivy.graphics import Callback
from kivy.graphics import opengl as gl
from kivy.lang import Builder
from kivyfn.ui.layouts.boxlayout import FnBoxLayout

from kivyfn.three import (
    Camera,
    GraphicsCapabilities,
    GraphicsCapabilityError,
    InstancedMesh3D,
    Material,
    Shader,
    StaticBatch3D,
    get_graphics_capabilities,
)
from kivyfn.three.assets import instanced_mesh
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl.instancing import VertexArray
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Cube
from kivyfn.three.render.instance_shader import instanced_vertex_source
from kivyfn.three.render.renderer import RenderStats


class InstancingContractTests(unittest.TestCase):
    def test_unsupported_context_is_explicit_and_opt_in(self):
        caps = GraphicsCapabilities("test", "2.0", reason="no instancing")
        with patch.object(
            instanced_mesh, "get_graphics_capabilities", return_value=caps
        ) as probe:
            cube = Cube()
            StaticBatch3D().add_child(cube)
            probe.assert_not_called()
            with self.assertRaises(GraphicsCapabilityError) as raised:
                InstancedMesh3D(cube.geometry, cube.material)
            self.assertIs(raised.exception.capabilities, caps)

    def test_only_valid_rigid_triangles(self):
        g = Cube().geometry
        for updates in [
            {"mode": "lines"},
            {"has_skin": True},
            {"indices": g.indices[:-1]},
            {"indices": np.array([1, 2, 65535], np.uint16)},
            {"vertices": g.vertices.astype(np.float64)},
            {"fmt": [(b"kfn_row0", 3, "float"), *g.fmt[1:]]},
        ]:
            with (
                self.subTest(keys=updates.keys()),
                self.assertRaises(ValueError),
            ):
                InstancedMesh3D(replace(g, **updates), Material())

    def test_shader_comments_and_optional_normals(self):
        model = "uniform highp mat4 model_mat;"
        normal = "uniform mat4 normal_mat;"
        for bad in (
            "// " + model,
            "/* " + model + " */",
            model * 2,
            model + " int kfn_instanced;",
        ):
            with self.assertRaises(ValueError):
                instanced_vertex_source(bad)
        shader = instanced_vertex_source(model + "// " + normal)
        self.assertNotIn("kfn_normal", shader)
        self.assertIn("kfn_normal", instanced_vertex_source(normal + model))


class InstancedMeshTests(unittest.TestCase):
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
        self.main = self.stage("main")
        self.mesh = self.group()

    def group(self, geometry=None):
        group = InstancedMesh3D(
            geometry or Cube().geometry, Material(), tags={"x"}
        )
        self.root.add_child(group)
        return group

    def stage(self, name):
        camera = Camera(projection="orthographic", ortho_size=6)
        stage = self.scene.create_texture_2d_stage(
            name,
            self.shader,
            "id_color",
            size=96,
            tags={"x"},
            camera=camera,
            use_render_id=True,
        )
        self.addCleanup(stage.target.texture.delete)
        self.addCleanup(self.scene.remove_stage, name)
        self.addCleanup(camera.detach, stage.view)
        return stage

    def render(self, copies, draws):
        self.renderer.flush()
        self.scene.canvas.ask_update()
        self.scene.canvas.draw()
        self.assertEqual(gl.glGetError(), 0)
        stats = self.renderer.get_stats("main")
        self.assertEqual(stats, RenderStats(1, copies, draws, copies * 12))
        raw = self.main.target.read_pixels()
        return np.frombuffer(raw, np.uint8).reshape(96, 96, 4)[:, :, :3]

    def test_ordinary_draw_never_fetches_stale_instance_rows(self):
        self.mesh.add_instance()
        self.renderer.flush()
        group = self.main.target
        rows = []
        observed = []

        def prime(_):
            program = gl.glGetIntegerv(gl.GL_CURRENT_PROGRAM)[0]
            for i in range(3):
                row = gl.glGetAttribLocation(program, f"kfn_row{i}".encode())
                rows.append(row)
                gl.glEnableVertexAttribArray(row)

        def check(_):
            for row in rows:
                state = gl.GL_VERTEX_ATTRIB_ARRAY_ENABLED
                observed.append(gl.glGetVertexAttribiv(row, state))
                gl.glDisableVertexAttribArray(row)

        group.texture_group.insert(0, Callback(prime))
        group.render_group.insert(0, Callback(check))
        self.render(1, 1)
        self.assertEqual(observed, [0, 0, 0])

    def test_pixels_with_ordinary_neighbors_and_stable_handles(self):
        self.mesh.render_id = 0xFF0000
        obj = Cube(tags={"x"})
        obj.render_id = 0x00FF00
        self.root.add_child(obj)
        a = self.mesh.add_instance(Vector3(-2, 0, 0))
        b = self.mesh.add_instance(Vector3(2, 0, 0))
        self.assertEqual(self.renderer.get_stats().estimated_draw_calls, 0)
        pixels = self.render(3, 2)
        self.assertIsNone(self.mesh.render_error)
        self.assertGreater(pixels[:, :32, 0].sum(), 0)
        self.assertGreater(pixels[:, 64:, 0].sum(), 0)
        self.assertGreater(pixels[:, 32:64, 1].sum(), 0)
        a.remove()
        right = self.render(2, 2)
        self.assertFalse(right[:, :32, 0].any())
        self.assertTrue(right[:, 64:, 0].any())
        b.hide()
        self.assertFalse(self.render(1, 1)[:, :, 0].any())
        b.show()
        np.testing.assert_array_equal(self.render(2, 2), right)
        self.mesh.clear_instances()
        self.assertFalse(self.render(1, 1)[:, :, 0].any())

    def test_sparse_uploads_shared_between_passes_and_skipped_frames(self):
        late = self.stage("late")
        a, b, c = self.mesh.add_instances(np.zeros((3, 3)))
        self.render(3, 1)
        draws = self.mesh._draws
        self.assertIs(draws[self.main].buffers, draws[late].buffers)
        with (
            patch.object(gl, "glBufferData", wraps=gl.glBufferData) as alloc,
            patch.object(
                gl, "glBufferSubData", wraps=gl.glBufferSubData
            ) as upload,
        ):
            self.mesh.translate_by(Vector3(0, 1, 0))
            self.render(3, 1)
            upload.assert_not_called()
            b.set_translation(Vector3(1, 1, 0))
            b.set_translation(Vector3(1, 0, 0))
            self.render(3, 1)
            self.assertEqual(upload.call_count, 1)
            self.assertEqual(upload.call_args.args[1:3], (48, 48))
            self.mesh.hide()
            a.set_translation(Vector3(-1, 0, 0))
            self.render(0, 0)
            c.set_translation(Vector3(2, 0, 0))
            self.render(0, 0)
            self.assertEqual(upload.call_count, 1)
            self.mesh.show()
            self.render(3, 1)
            self.assertEqual(upload.call_args.args[1:3], (0, 144))
            alloc.assert_not_called()
        self.assertEqual(self.renderer.get_stats(), RenderStats(2, 6, 2, 72))

    def test_multiple_groups_release_and_recreate_stage_bindings(self):
        ordinary = self.main.program.vs
        second = self.group()
        self.mesh.add_instance()
        second.add_instance()
        self.render(2, 2)
        buffers = second._draws[self.main].buffers
        self.mesh.untag("x")
        self.render(1, 1)
        self.assertIn("kfn_instanced", self.main.program.vs)
        self.assertFalse(self.mesh._draws)
        self.root.remove_child(second)
        self.render(0, 0)
        self.assertFalse(buffers.names)
        self.assertEqual(self.main.program.vs, ordinary)
        second.add_instance()
        self.root.add_child(second)
        self.render(2, 1)

    def test_overlay_anchor_after_copy_motion_and_removal(self):
        a = self.mesh.add_instance(Vector3(-1, 0, 0))
        b = self.mesh.add_instance(Vector3(1, 0, 0))
        self.renderer.flush()
        marker = FnBoxLayout(size_hint=(None, None), size=(6, 6))
        overlay = self.mesh.attach_overlay(
            marker, name="pin", stage="main", anchor="center"
        )
        self.addCleanup(self.mesh.detach_overlay, "pin")

        def anchor():
            self.renderer.flush()
            self.scene.overlays.flush()
            return overlay._resolve_anchor_position().x

        self.assertEqual(anchor(), 0)
        a.set_translation(Vector3(0, 0, 0))
        self.assertEqual(anchor(), 0.5)
        b.remove()
        self.assertEqual(anchor(), 0)

    def test_replaced_shared_buffers_refresh_both_vertex_arrays(self):
        extra = self.stage("extra")
        self.mesh.add_instance()
        expected = self.render(1, 1)
        draws = list(self.mesh._draws.values())
        arrays = [draw._vao for draw in draws]
        draws[0].buffers.release()
        np.testing.assert_array_equal(self.render(1, 1), expected)
        for draw, old in zip(draws, arrays):
            self.assertIsNot(draw._vao, old)
        self.assertEqual(
            extra.target.read_pixels(), self.main.target.read_pixels()
        )

    def test_cube_shadow_six_faces(self):
        shader = Shader("depth-cube", THREE_SHADER_PATH / "passes/depth-cube")
        self.addCleanup(shader.destroy)
        stage = self.scene.create_texture_cube_stage(
            "shadow", shader, "shadow_map", tags={"x"}, size=32
        )
        self.addCleanup(stage.target.texture.delete)
        self.addCleanup(self.scene.remove_stage, "shadow")
        self.mesh.add_instances(np.zeros((12, 3)))
        self.render(12, 1)
        self.assertIsNone(self.mesh.render_error)
        stats = self.renderer.get_stats("shadow")
        self.assertEqual(stats, RenderStats(6, 12, 6, 864))

    def test_failed_growth_keeps_old_buffer_out_of_draw(self):
        self.mesh.add_instance()
        self.render(1, 1)
        self.mesh.add_instance()
        with (
            patch.object(gl, "glBufferData"),
            patch.object(VertexArray, "draw_elements") as draw,
        ):
            self.render(0, 0)
            draw.assert_not_called()
        self.assertIsInstance(self.mesh.render_error, RuntimeError)
        self.mesh.retry_render()
        self.render(2, 1)
        self.assertIsNone(self.mesh.render_error)

    def test_array_draw_without_indices(self):
        g = self.mesh.geometry
        rows = g.vertices.reshape(-1, g.stride)[g.indices]
        arrays = self.group(
            replace(g, vertices=rows.ravel(), indices=g.indices[:0])
        )
        arrays.add_instance()
        self.assertTrue(self.render(1, 1).any())
        self.assertIsNone(arrays.render_error)

    def test_deferred_failure_stops_one_draw_and_can_retry(self):
        self.mesh.add_instance()
        self.render(1, 1)
        failure = RuntimeError("test draw error")
        events = []
        self.mesh.bind(on_render_error=lambda *args: events.append(args))
        with patch.object(
            VertexArray, "draw_elements", side_effect=failure
        ) as draw:
            self.render(0, 0)
            self.render(0, 0)
            draw.assert_called_once()
        self.assertIs(self.mesh.render_error, failure)
        self.assertFalse(events)
        Clock.tick()
        self.assertEqual(events, [(self.mesh, "main", failure)])
        self.mesh.retry_render()
        self.assertTrue(self.render(1, 1).any())
        self.assertIsNone(self.mesh.render_error)

    def test_helper_between_matrix_declarations(self):
        self.mesh.add_instance(Vector3(-2, 0, 0))
        self.mesh.add_instance(Vector3(2, 0, 0))
        expected = self.render(2, 1)
        helper = "mat4 world() { return model_mat; }"
        source = self.shader.vertex_source
        decl = "uniform mat4 model_mat;"
        normal = "uniform mat4 normal_mat;"
        for block in (
            [decl, helper, normal],
            ["#ifdef OPTIONAL_NORMALS", normal, "#endif", decl, helper],
            [decl, helper, "#ifdef OPTIONAL_NORMALS", normal, "#endif"],
        ):
            body = source.replace(decl, "DECL").replace("model_mat", "world()")
            shader = body.replace("DECL", "\n".join(block))
            with patch.object(
                Shader,
                "vertex_source",
                new_callable=PropertyMock,
                return_value=shader,
            ):
                self.shader.reload()
                np.testing.assert_array_equal(self.render(2, 1), expected)

    def test_incompatible_reload_and_recovery(self):
        self.mesh.add_instance()
        expected = self.render(1, 1)
        vertex = self.shader.vertex_source + "\nfloat kfn_conflict;\n"
        with patch.object(
            Shader,
            "vertex_source",
            new_callable=PropertyMock,
            return_value=vertex,
        ):
            self.shader.reload()
            self.assertIsInstance(self.mesh.render_error, ValueError)
            self.render(0, 0)
        self.shader.reload()
        self.mesh.retry_render()
        np.testing.assert_array_equal(self.render(1, 1), expected)

    def test_instanced_children_bypass_static_batching(self):
        shader = Shader("depth", THREE_SHADER_PATH / "passes/depth")
        self.addCleanup(shader.destroy)
        self.scene.create_screen_stage("world", shader, tags={"x"})
        self.addCleanup(self.scene.remove_stage, "world")
        batch = StaticBatch3D()
        self.root.add_child(batch)
        batch.add_child(self.mesh)
        for _ in range(2):
            batch.add_child(Cube(material=self.mesh.material, tags={"x"}))
        self.mesh.add_instances(np.zeros((400, 3)))
        self.renderer.flush()
        stats = self.renderer.get_stats("world")
        self.assertEqual(stats, RenderStats(1, 402, 2, 4824))
