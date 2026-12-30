"""Whole-model ownership, edits, stage selection and resource lifetimes."""

import unittest
from unittest.mock import patch

import numpy as np
from kivy.clock import Clock
from kivy.graphics import opengl as gl
from kivy.lang import Builder

from kivyfn.three import (
    GraphicsCapabilities,
    GraphicsCapabilityError,
    InstancedModel3D,
    Node3D,
    Shader,
    get_graphics_capabilities,
)
from kivyfn.three.assets import instanced_model
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.controls.interaction import (
    InteractionController,
    RaycastPicker,
)
from kivyfn.three.math.vector import Vector3
from kivyfn.three.parsers.obj import ObjAsset, ObjBlueprint
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Cube
from kivyfn.three.render.renderer import RenderStats


def blueprint():
    g = Cube(2).geometry
    a = ObjAsset("Body", g, tags={"solid"})
    b = ObjAsset("Top", g, tags={"accent"})
    b.transform.set_translation(Vector3(0, 3, 0))
    return ObjBlueprint({"body": a, "top": b})


class ModelTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.root = self.scene.root
        self.flush = self.scene.renderer.flush
        self.addCleanup(self.flush)
        self.addCleanup(self.root.clear_children)

    def make(self):
        with patch.object(instanced_model, "get_graphics_capabilities"):
            group = InstancedModel3D(blueprint(), name="Group", tags={"world"})
        self.root.add_child(group)
        return group

    def test_missing_capability_rejected_before_baking(self):
        caps = GraphicsCapabilities("test", "2.0", reason="no instancing")
        with (
            patch.object(
                instanced_model, "get_graphics_capabilities", return_value=caps
            ),
            self.assertRaises(GraphicsCapabilityError) as error,
        ):
            InstancedModel3D(ObjBlueprint())
        self.assertIs(error.exception.capabilities, caps)

    def test_one_node_per_part_and_one_collection_per_model(self):
        a = self.make()
        b = self.make()
        handles = a.add_instances(np.zeros((10000, 3)))
        other = b.add_instance()
        self.flush()
        self.assertEqual(len(a.children), 2)
        self.assertEqual(a.instance_count, 10000)
        self.assertEqual(a.visible_instance_count, 10000)
        self.assertEqual(b.instance_count, 1)
        with self.assertRaises(ValueError):
            b.remove_instance(handles[0])
        with patch.object(a._data, "commit", wraps=a._data.commit) as commit:
            handles[6].hide()
            handles[-1].rotate_by(30, Vector3(0, 1, 0))
            a.set_translations(np.ones((10000, 3)))
            self.flush()
            self.flush()
            commit.assert_called_once()
        for part in a.parts:
            self.assertIs(part.instance_owner, a)
            self.assertIs(part._data, a._data)
            self.assertIs(part.instances[6], handles[6])
            self.assertEqual(part.visible_instance_count, 9999)
        a.clear_instances()
        self.flush()
        self.assertIsNone(a.get_local_bounds())
        self.assertEqual(a.get_anchor_position("center"), Vector3.zero())
        self.assertEqual(b.instances, (other,))

    def test_bounds_and_rays_follow_ancestry_and_pending_edits(self):
        model = self.make()
        left = model.add_instance(Vector3(-2, 0, 0))
        right = model.add_instance(Vector3(2, 0, 0))
        parent = Node3D()
        parent.set_scale(Vector3(2, 1, 3))
        parent.add_child(model)
        self.root.add_child(parent)
        self.flush()
        bounds = model.get_local_bounds()
        self.assertEqual(bounds.min, Vector3(-3, -1, -1))
        self.assertEqual(bounds.max, Vector3(3, 4, 1))
        ray = Vector3(4, 3, 9), Vector3(0, 0, -1)
        hit = model.raycast_instance(*ray)
        self.assertEqual(hit, (6, Vector3(4, 3, 3), right))
        self.assertEqual(model.intersects_ray(*ray), hit[:2])
        right.hide()
        self.assertEqual(model.raycast_instance(*ray), hit)
        self.flush()
        self.assertIsNone(model.raycast_instance(*ray))
        self.assertEqual(model.get_local_bounds().max.x, -1)
        parent.remove_child(model)
        self.flush()
        left.set_translation(Vector3(4, 3, 0))
        self.root.add_child(model)
        self.flush()
        self.assertIs(model.raycast_instance(*ray)[2], left)

    def test_part_identity_survives_drag_and_release(self):
        group = self.make()
        item = group.add_instance()
        self.flush()
        picker = RaycastPicker("main")
        control = InteractionController(picker)
        control.attach(self.scene)
        self.addCleanup(control.detach)
        events = []

        def record(_, event):
            events.append((event.target, event.part, event.instance))

        group.bind(on_press=record, on_drag=record, on_release=record)
        ray = Vector3(0, 3, 10), Vector3(0, 0, -1)
        with patch.object(picker, "make_ray", return_value=ray):
            self.assertIsNone(picker.pick(None))
            group.pickable = True
            self.assertTrue(control.on_touch_down(None))
            group.pickable = False
            self.assertTrue(control.on_touch_move(None))
            self.assertTrue(control.on_touch_up(None))
            self.assertIsNone(picker.pick(None))
        self.assertEqual(events, [(group, group.parts[1], item)] * 3)

    def test_move_between_scenes_in_either_flush_order(self):
        model = self.make()
        handle = model.add_instance()
        self.flush()
        other = Builder.load_string("Scene:")
        resident = Cube()
        other.root.add_child(resident)
        other.renderer.flush()
        registry = other.registry
        self.assertEqual(resident.render_id, model.parts[0].render_id)
        other.root.add_child(model)
        other.renderer.flush()
        self.flush()
        self.assertFalse(self.scene.registry.by_render_id)
        self.assertIs(registry.get_by_render_id(resident.render_id), resident)
        for part in model.parts:
            self.assertIs(registry.get_by_render_id(part.render_id), part)
        other.root.remove_child(model)
        other.renderer.flush()
        self.root.add_child(model)
        self.flush()
        self.assertEqual(model.instances, (handle,))
        self.assertEqual(len(registry.by_render_id), 1)
        self.assertEqual(len(self.scene.registry.by_render_id), 2)

    def test_explicit_render_ids_are_reserved_and_never_remapped(self):
        registry = self.scene.registry
        resident, duplicate = Cube(), Cube()
        resident.render_id = duplicate.render_id = 1
        duplicate.uid = "other"
        registry.register(resident)
        with self.assertRaisesRegex(ValueError, "Duplicate render_id"):
            registry.register(duplicate)
        self.assertNotIn(id(duplicate), registry.by_id)
        self.assertNotIn(id(duplicate), registry.object_ids)
        self.assertNotIn(duplicate.uid, registry.by_uid)
        self.assertEqual(duplicate.render_id, 1)
        self.assertEqual(registry.generate_render_id(), 2)
        registry._next_render_id = 0xFFFFFF
        self.assertEqual(registry.generate_render_id(), 0xFFFFFF)
        self.assertEqual(registry.generate_render_id(), 2)
        registry.unregister(resident)

    def test_owned_parts_and_ordinary_attachments(self):
        model = self.make()
        extra = Node3D()
        model.add_child(extra)
        model.clear_children()
        self.assertIsNone(extra.parent)
        self.assertEqual(tuple(model.children), model.parts)
        with self.assertRaises(ValueError):
            self.root.add_child(model.parts[0])
        self.assertIs(model.parts[0].parent, model)
        model.untag("world")
        self.assertEqual(model.tags, {"solid", "accent"})
        model.set_tags({"all"})
        self.assertEqual(model.tags, {"all"})
        self.assertTrue(all(p.tags == {"all"} for p in model.parts))


class ModelDrawTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        caps = get_graphics_capabilities()
        if not caps.supports_instancing:
            self.skipTest(caps.reason)
        self.scene = Builder.load_string("Scene:")
        self.renderer = self.scene.renderer
        self.shader = Shader("id", THREE_SHADER_PATH / "passes/id")
        self.addCleanup(self.shader.destroy)
        self.model = InstancedModel3D(blueprint(), tags={"world"})
        self.scene.root.add_child(self.model)
        self.model.add_instances(np.zeros((4, 3)))
        self.renderer.flush()

    def stage(self, name):
        stage = self.scene.create_texture_2d_stage(
            name,
            self.shader,
            "id_color",
            tags={name},
            size=64,
            use_render_id=True,
        )
        self.addCleanup(stage.target.texture.delete)
        self.addCleanup(self.scene.remove_stage, name)
        return stage

    def draw(self):
        self.renderer.flush()
        self.scene.canvas.ask_update()
        self.scene.canvas.draw()
        self.assertEqual(gl.glGetError(), 0)

    def test_late_and_disjoint_passes_share_until_last_release(self):
        group = self.model
        self.assertIsNone(group._instance_buffer)
        solid = self.stage("solid")
        self.draw()
        stream = group._instance_buffer
        self.assertTrue(stream.name)
        main = self.stage("world")
        self.draw()
        self.assertEqual(self.renderer.get_stats(), RenderStats(2, 12, 3, 144))
        self.assertIs(group.parts[0]._draws[solid].transforms, stream)
        self.assertIs(group.parts[1]._draws[main].transforms, stream)
        group.untag("world")
        self.draw()
        self.assertEqual(self.renderer.get_stats(), RenderStats(2, 4, 1, 48))
        self.assertTrue(stream.name)
        group.untag("solid")
        self.draw()
        self.assertIsNone(group._instance_buffer)
        self.assertFalse(stream.name)
        group.instances[0].hide()
        group.tag("world")
        self.draw()
        self.assertIsNone(group.render_error)
        self.assertEqual(self.renderer.get_stats(), RenderStats(2, 6, 2, 72))
        self.assertIsNot(group._instance_buffer, stream)
        self.scene.root.remove_child(group)
        self.draw()
        self.assertIsNone(group._instance_buffer)

    def test_part_failure_is_reported_and_recoverable(self):
        stage = self.stage("world")
        self.draw()
        events = []
        group = self.model
        group.bind(on_render_error=lambda *args: events.append(args))
        first = group.parts[0]._draws[stage]
        failure = RuntimeError("simulated failure")
        with patch.object(first._vao, "draw_elements", side_effect=failure):
            self.draw()
        self.assertIs(group.render_error, failure)
        self.assertEqual(self.renderer.get_stats(), RenderStats(1, 4, 1, 48))
        Clock.tick()
        self.assertEqual(events, [(group, "world", failure)])
        group.retry_render()
        self.draw()
        self.assertIsNone(group.render_error)
        self.assertEqual(self.renderer.get_stats(), RenderStats(1, 8, 2, 96))
