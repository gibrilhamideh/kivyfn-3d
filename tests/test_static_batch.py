"""Static batching must preserve source objects and stage behavior."""

import unittest
from unittest.mock import patch

import numpy as np
from kivy.graphics import Callback
from kivy.lang import Builder

from kivyfn.three import Material, Object3D, Shader, StaticBatch3D
from kivyfn.three.assets.geometry import Geometry, MorphTarget
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Cube
from kivyfn.three.render import static_batch
from kivyfn.three.render.renderer import RenderStats


class StaticBatchTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.renderer = self.scene.renderer
        self.shader = Shader("depth", THREE_SHADER_PATH / "passes/depth")
        self.addCleanup(self.shader.destroy)
        self.main = self.stage("main")
        self.material = Material()

    def stage(self, name):
        stage = self.scene.create_screen_stage(name, self.shader, tags={"x"})
        self.addCleanup(self.scene.remove_stage, name)
        return stage

    def batch(self, count=2, **kwargs):
        group = StaticBatch3D(**kwargs)
        for _ in range(count):
            group.add_child(Cube(material=self.material, tags={"x"}))
        self.scene.root.add_child(group)
        return group

    def draws(self, stage=None):
        stage = stage or self.main
        slots = self.renderer._batches.slots[stage]
        return [s.instance for s in slots.values() if s.instance is not None]

    def check(self, sources, calls, name="main"):
        self.renderer.flush()
        stats = self.renderer.get_stats(name)
        self.assertEqual(stats, RenderStats(1, sources, calls, sources * 12))

    def test_400_cubes_and_unbatched_neighbor(self):
        group = self.batch(400)
        self.scene.root.add_child(Cube(material=self.material, tags={"x"}))
        self.check(401, 2)
        (draw,) = self.draws()
        self.assertEqual(draw.geometry.vertex_count, 9600)
        self.assertEqual(draw.geometry.index_count, 14400)
        self.assertEqual(draw.geometry.indices.dtype, np.uint16)
        registry = self.scene.registry
        for obj in group.children:
            self.assertIs(registry.get_by_render_id(obj.render_id), obj)
            self.assertEqual(
                self.renderer.memberships.stages_of(obj), {"main"}
            )

    def test_shared_buffers_pivots_normals_uv_and_mirrored_tangents(self):
        group = self.batch(0)
        g = Cube().geometry
        a = Object3D(g, self.material, origin=Vector3(1, 3, 2), tags={"x"})
        b = Object3D(g, self.material, tags={"x"})
        group.add_child(a)
        group.add_child(b)
        group.set_translation(Vector3(10, 22, 4))
        a.set_scale(Vector3(-2, 3, 0.25))
        a.rotate_by(35, Vector3(1, 1, 1))
        a.set_translation(Vector3(2, 1, 5))
        src = g.vertices.copy().reshape(-1, g.stride)
        indices = g.indices.copy()
        self.check(2, 1)
        merged = self.draws()[0].geometry
        data = merged.vertices.reshape(-1, g.stride)
        matrix = a.local_matrix.values
        linear = matrix[:3, :3]
        pos = src[:, :3] @ linear.T + matrix[:3, 3]
        normal = src[:, 3:6] @ np.linalg.inv(linear)
        tangent = src[:, 8:11] @ linear.T
        for expected in (normal, tangent):
            expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(data[:24, :3], pos, atol=1e-6)
        np.testing.assert_allclose(data[:24, 3:6], normal, atol=1e-6)
        np.testing.assert_array_equal(data[:24, 6:8], src[:, 6:8])
        np.testing.assert_allclose(data[:24, 8:11], tangent, atol=1e-6)
        np.testing.assert_array_equal(data[:24, 11], -src[:, 11])
        np.testing.assert_array_equal(data[24:], src)
        np.testing.assert_array_equal(merged.indices[:36], indices)
        np.testing.assert_array_equal(merged.indices[36:], indices + 24)
        np.testing.assert_array_equal(g.vertices, src.ravel())
        np.testing.assert_array_equal(g.indices, indices)

    def test_parent_motion_and_tint_keep_mesh_and_pick_original(self):
        group = self.batch()
        a, b = group.children
        b.set_translation(Vector3(-4, 0, 0))
        self.check(2, 1)
        draw = self.draws()[0]
        with patch.object(static_batch, "_combine") as combine:
            self.check(2, 1)
            group.translate_by(Vector3(2, 0, 0))
            self.scene.root.translate_by(Vector3(1, 0, 0))
            self.material.base_color[1] = 0.2
            self.check(2, 1)
            combine.assert_not_called()
        self.assertIs(self.draws()[0], draw)
        model = draw.bind_transform.model_mat.changes["model_mat"]
        np.testing.assert_allclose(model.tolist(), group.world_matrix.values.T)
        self.assertEqual(a.world_position.x, 3)
        ray = Vector3(3, 0, 4), Vector3(0, 0, -1)
        self.assertIsNotNone(a.intersects_ray(*ray))
        self.assertIsNone(b.intersects_ray(*ray))

    def test_local_motion_coalesces_and_only_rebuilds_affected_owner(self):
        a = self.batch()
        self.batch()
        self.check(4, 2)
        other = self.draws()[1]
        combine = static_batch._combine
        with patch.object(static_batch, "_combine", wraps=combine) as bake:
            for x in range(5):
                a.children[0].set_translation(Vector3(x, 0, 0))
            self.check(4, 2)
            self.check(4, 2)
            bake.assert_called_once()
        self.assertIs(self.draws()[1], other)
        self.assertEqual(self.draws()[0].geometry.bounds.max.x, 4.5)

    def test_visibility_retag_and_reparent(self):
        group = self.batch(3)
        a, b, c = group.children
        self.check(3, 1)
        b.hide()
        self.check(2, 1)
        group.hide()
        self.check(0, 0)
        b.show()
        group.show()
        a.untag("x")
        self.check(2, 1)
        a.tag("x")
        self.check(3, 1)
        self.scene.root.add_child(c)
        self.check(3, 2)
        group.add_child(c)
        self.check(3, 1)
        self.scene.root.remove_child(group)
        group.clear_children()
        self.check(0, 0)
        self.assertFalse(self.renderer._batches.slots)
        self.assertFalse(self.main.target.render_group.children)

    def test_hidden_owner_between_draws_keeps_its_place_when_shown(self):
        first = self.batch(1)
        second = self.batch(1)
        self.check(2, 2)
        second.hide()
        first.add_child(Cube(material=self.material, tags={"x"}))
        self.check(2, 2)
        second.show()
        self.check(3, 3)
        self.scene.root.remove_child(second)
        self.check(2, 1)

    def test_material_identity_alpha_and_order(self):
        group = self.batch(4)
        a, b, c, d = group.children
        other = Material()
        b.set_material(other)
        self.check(4, 3)
        a.set_material(other)
        self.check(4, 2)
        other.base_color[3] = 0.5
        self.check(4, 3)
        self.material.base_color[3] = 0.25
        self.check(4, 4)
        other.base_color[3] = 1
        c.set_material(other)
        d.set_material(other)
        self.check(4, 1)

    def test_custom_instruction_and_ordinary_descendant_are_barriers(self):
        group = self.batch()
        a, _ = group.children
        child = Cube(material=self.material, tags={"x"})
        a.add_child(child)
        self.check(3, 3)
        a.remove_child(child)
        self.check(2, 1)
        barrier = Callback(lambda _: None)
        self.main.add(barrier)
        group.add_child(Cube(material=self.material, tags={"x"}))
        self.check(3, 2)
        self.assertIs(self.main.target.render_group.children[-2], barrier)

    def test_stage_filter_late_creation_recreation_and_clear(self):
        group = self.batch(stages={"main", "late"})
        self.check(2, 1)
        self.stage("local")
        self.check(2, 2, "local")
        late = self.scene.create_screen_stage("late", self.shader, tags={"x"})
        self.assertEqual(
            self.renderer.get_stats("late").estimated_draw_calls, 1
        )
        old = self.draws(late)[0]
        self.scene.remove_stage("late")
        self.assertFalse(old.group.children)
        self.assertNotIn(late, self.renderer._batches.slots)
        self.stage("late")
        self.check(2, 1, "late")
        self.main.clear()
        group.rebuild()
        self.check(0, 0)
        self.check(2, 1, "late")

    def test_cubemap_faces_and_hidden_stage(self):
        self.batch()
        stage = self.scene.create_texture_cube_stage(
            "cube", self.shader, "cube_map", tags={"x"}, size=16
        )
        self.addCleanup(stage.target.texture.delete)
        self.addCleanup(self.scene.remove_stage, "cube")
        self.check(2, 1)
        self.assertEqual(
            self.renderer.get_stats("cube"), RenderStats(6, 2, 6, 144)
        )
        self.scene.hide_stage("cube")
        self.assertEqual(self.renderer.get_stats(), RenderStats(1, 2, 1, 24))
        self.scene.show_stage("cube")
        self.assertEqual(self.renderer.get_stats(), RenderStats(7, 4, 7, 168))

    def test_explicit_rebuild_refreshes_shared_geometry_bounds_and_ids(self):
        group = self.batch()
        a, _ = group.children
        other = self.batch(1)
        other.add_child(Object3D(a.geometry, self.material, tags={"x"}))
        shader = Shader("id", THREE_SHADER_PATH / "passes/id")
        self.addCleanup(shader.destroy)
        ids = self.scene.create_texture_2d_stage(
            "ids", shader, "id_color", tags={"x"}, size=32, use_render_id=True
        )
        self.addCleanup(ids.target.texture.delete)
        self.addCleanup(self.scene.remove_stage, "ids")
        self.check(4, 2)
        self.check(4, 4, "ids")
        bindings = self.renderer.instances.instances_of(object3d=a)
        old = bindings["ids"].mesh
        ray = Vector3(3, 0, 4), Vector3(0, 0, -1)
        self.assertIsNone(a.intersects_ray(*ray))
        a.geometry.vertices[:: a.geometry.stride] += 3
        group.rebuild()
        self.check(4, 2)
        self.assertIsNot(bindings["ids"].mesh, old)
        self.assertIsNotNone(a.intersects_ray(*ray))
        for draw in self.draws():
            self.assertEqual(draw.geometry.bounds.max.x, 3.5)

    def test_spatial_cells_and_stage_names(self):
        for size in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                StaticBatch3D(cell_size=size)
        group = self.batch(4, cell_size=2, stages="main")
        for obj, x in zip(group.children, (-2, -0.1, 0, 1.9)):
            obj.set_translation(Vector3(x, 0, 0))
        self.check(4, 2)
        group.children[-1].set_translation(Vector3(2, 0, 0))
        self.check(4, 3)

    def test_layout_morph_skin_and_nontriangle_fallback(self):
        group = self.batch()
        self.check(2, 1)
        a, b = group.children
        a.set_morph_weights((0.5,))
        self.check(2, 2)
        a.set_morph_weights(())
        self.check(2, 1)
        for key, value in (
            ("has_skin", True),
            ("morph_targets", (MorphTarget(),)),
            ("has_colors", True),
            ("has_tangents", False),
            ("mode", "lines"),
            ("fmt", [*b.geometry.fmt[:3], (b"custom", 4, "float")]),
        ):
            with self.subTest(key=key):
                old = getattr(b.geometry, key)
                setattr(b.geometry, key, value)
                group.rebuild()
                self.renderer.flush()
                self.assertEqual(len(self.draws()), 2)
                setattr(b.geometry, key, old)
        group.rebuild()
        self.check(2, 1)

    def test_split_before_vertex_or_index_overflow(self):
        def geometry(rows, indices):
            return Geometry(
                fmt=[(b"v_pos", 3, "float")],
                vertices=np.zeros(rows * 3, dtype=np.float32),
                indices=np.resize(
                    np.array([0, 1, rows - 1], np.uint16), indices
                ),
            )

        group = self.batch(0)
        for rows, count in ((65532, 3), (3, 65532)):
            with self.subTest(rows=rows, count=count):
                group.clear_children()
                for g in (
                    geometry(rows, count),
                    geometry(3, 3),
                    geometry(3, 3),
                ):
                    group.add_child(Object3D(g, self.material, tags={"x"}))
                self.renderer.flush()
                first, second = self.draws()
                self.assertEqual(first.geometry.vertex_count, rows + 3)
                self.assertEqual(first.geometry.index_count, count + 3)
                self.assertEqual(first.geometry.indices[-1], rows + 2)
                self.assertEqual(second.geometry.index_count, 3)

    def test_color_and_depth_share_arrays_with_independent_bindings(self):
        depth = self.stage("depth")
        self.batch()
        self.check(2, 1)
        color_draw = self.draws()[0]
        depth_draw = self.draws(depth)[0]
        self.assertIs(color_draw.geometry, depth_draw.geometry)
        self.assertIsNot(color_draw.mesh, depth_draw.mesh)
        self.assertIsNot(color_draw.bind_transform, depth_draw.bind_transform)

    def test_vertex_alpha_blocks_merging_until_rebuild(self):
        group = self.batch(0)
        data = np.ones((3, 7), dtype=np.float32)
        data[:, :3] = np.eye(3)
        data[0, -1] = 0.5
        g = Geometry(
            fmt=[(b"v_pos", 3, "float"), (b"v_color", 4, "float")],
            vertices=data.ravel(),
            indices=np.arange(3, dtype=np.uint16),
            has_colors=True,
        )
        for _ in range(2):
            group.add_child(Object3D(g, self.material, tags={"x"}))
        self.renderer.flush()
        self.assertEqual(len(self.draws()), 2)
        data[0, -1] = 1
        group.rebuild()
        self.renderer.flush()
        self.assertEqual(len(self.draws()), 1)

    def test_morph_update_reaches_separate_stage(self):
        group = self.batch(stages="main")
        self.stage("other")
        self.check(2, 1)
        obj = group.children[0]
        obj.set_morph_weights((0.8,))
        self.check(2, 2)
        bindings = self.renderer.instances.instances_of(object3d=obj)
        for draw in (self.draws()[0], bindings["other"]):
            values = draw.bind_morph.morph_weights.changes
            self.assertEqual(values["morph_weights"], [0.8])
        obj.set_morph_weights(())
        self.check(2, 1)

    def test_bad_index_keeps_last_good_draw_and_can_retry(self):
        group = self.batch()
        self.check(2, 1)
        old = self.draws()[0]
        g = group.children[0].geometry
        g.indices[0] = g.vertex_count
        group.rebuild()
        with self.assertRaisesRegex(ValueError, "Invalid vertex index"):
            self.renderer.flush()
        self.assertIs(self.draws()[0], old)
        g.indices[0] = 0
        group.rebuild()
        self.check(2, 1)
