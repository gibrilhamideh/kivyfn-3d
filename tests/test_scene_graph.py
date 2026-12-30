"""Check queued graph updates, including inherited changes and removals."""

import unittest
from unittest.mock import patch

import numpy as np
from kivy.clock import Clock
from kivy.lang import Builder
from kivyfn.ui.layouts.boxlayout import FnBoxLayout

from kivyfn.three import Camera, Node3D, Shader
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.lights import LightTemplate, ShadowTemplate
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Cube


class SceneGraphTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        layout = Builder.load_string("FloatLayout:\n    Scene:\n")
        self.scene = layout.children[0]
        self.renderer = self.scene.renderer
        self.root = self.scene.root
        self.registry = self.scene.registry
        self.parent = Node3D()
        self.child = Cube(tags={"lit"})
        self.parent.add_child(self.child)
        self.root.add_child(self.parent)
        self.renderer.flush()

    def stage(self):
        shader = Shader("unlit", THREE_SHADER_PATH / "helper/unlit")
        camera = Camera(projection="orthographic", ortho_size=8)
        tags = {"lit", "shadow_receiver"}
        return self.scene.create_screen_stage(
            "main", shader, camera=camera, tags=tags
        )

    def test_sparse_nested_and_removed_ids_are_in_tree_order(self):
        branch = Node3D()
        leaves = [Node3D() for _ in range(100)]
        for leaf in leaves:
            branch.add_child(leaf)
        self.root.add_child(branch)
        self.renderer.flush()
        affected = self.registry.affected_by
        self.assertEqual(affected(set()), [])
        self.assertEqual(affected({id(leaves[40])}), [leaves[40]])
        dirty = {id(self.child), id(self.parent), id(leaves[70])}
        self.assertEqual(
            affected(dirty), [self.parent, self.child, leaves[70]]
        )
        self.assertEqual(
            affected(dirty | {id(self.root)}), list(self.root.walk())
        )
        self.root.remove_child(self.parent)
        self.renderer.flush()
        self.assertEqual(affected(dirty), [leaves[70]])
        self.assertEqual(affected({id(self.child)}), [])

    def test_repeated_edits_keep_events_and_sync_once_parent_first(self):
        events = []
        self.child.bind(on_transform_dirty=lambda *_: events.append(1))
        other = Cube()
        self.root.add_child(other)
        self.renderer.flush()
        r = self.renderer
        local = self.child.local_matrix.values
        world = self.child.world_matrix.values
        self.child.translate_by(Vector3(1, 0, 0))
        self.child.translate_by(Vector3(2, 0, 0))
        self.parent.set_scale(Vector3(-2, 3, 1))
        self.assertEqual(events, [1, 1])
        with patch.object(r, "sync_matrix", wraps=r.sync_matrix) as sync:
            r.flush()
            r.flush()
        nodes = [call.args[0] for call in sync.call_args_list]
        self.assertEqual(nodes, [self.parent, self.child])
        self.assertEqual(events, [1, 1])
        self.assertIs(local, self.child.local_matrix.values)
        self.assertIs(world, self.child.world_matrix.values)
        np.testing.assert_array_equal(
            world, self.parent.world_matrix.values @ local
        )
        self.assertEqual(self.child.world_position.x, -6)

    def test_edit_during_submission_survives_until_next_flush(self):
        instances = self.renderer.instances
        original = instances.sync_transform

        def submit(node):
            original(node)
            self.parent.translate_by(Vector3(2, 0, 0))

        self.child.translate_by(Vector3(1, 0, 0))
        with patch.object(instances, "sync_transform", submit):
            self.renderer.flush()
        self.assertEqual(self.child.world_position.x, 1)
        self.renderer.flush()
        self.assertEqual(self.child.world_position.x, 3)

    def test_attachment_submits_current_matrix_once(self):
        self.stage()
        group = Node3D()
        leaf = Cube(tags={"lit"})
        group.add_child(leaf)
        group.translate_by(Vector3(4, 0, 0))
        self.parent.add_child(group)
        calls = []
        instances = self.renderer.instances
        original = instances.sync_transform

        def submit(node):
            calls.append((node, node.world_position.x))
            original(node)

        with patch.object(instances, "sync_transform", submit):
            self.renderer.flush()
        self.assertEqual(calls, [(leaf, 4)])

    def test_detached_tree_can_change_before_removal_is_flushed(self):
        self.stage()
        self.child.translate_by(Vector3(2, 1, 0))
        self.root.remove_child(self.parent)
        self.parent.remove_child(self.child)
        self.renderer.flush()
        self.assertEqual(len(self.registry), 0)
        self.assertEqual(len(self.renderer.objects), 0)
        instances = self.renderer.instances
        self.assertFalse(instances.instances_of(stage_name="main"))
        self.assertFalse(instances._normal_cache)

    def test_pending_add_does_not_register_later_detached_children(self):
        parent = Node3D()
        self.root.add_child(parent)
        self.root.remove_child(parent)
        detached = Cube()
        parent.add_child(detached)
        self.renderer.flush()
        self.assertIsNone(self.registry.get_by_id(id(detached)))
        self.assertIsNone(self.renderer.objects.get(id(detached)))

    def test_retag_only_visits_the_object_that_changed(self):
        self.stage()
        leaf = Cube(tags={"lit"})
        self.child.add_child(leaf)
        self.renderer.flush()
        instances = self.renderer.instances
        with patch.object(instances, "sync_transform") as sync:
            self.child.untag("lit")
            self.renderer.flush()
            sync.assert_not_called()
            self.child.tag("lit")
            self.renderer.flush()
            sync.assert_called_once_with(self.child)
        self.assertIn("main", instances.instances_of(object3d=leaf))

    def test_retag_before_transient_removal_and_reattachment(self):
        self.stage()
        parent = Node3D()
        child = Cube()
        parent.add_child(child)
        self.root.add_child(parent)
        child.tag("lit")
        self.root.remove_child(parent)
        self.root.add_child(child)
        self.renderer.flush()
        instances = self.renderer.instances
        self.assertIn("main", instances.instances_of(object3d=child))
        self.assertEqual(self.renderer.objects.tags_of(child), {"lit"})
        self.assertIsNone(self.registry.get_by_id(id(parent)))

    def test_parent_motion_and_visibility_refresh_overlay(self):
        self.stage()
        marker = FnBoxLayout(size_hint=(None, None), size=(10, 10))
        self.child.attach_overlay(marker, name="pin", stage="main")
        self.scene.overlays.flush()
        x = marker.center_x
        self.parent.translate_by(Vector3(1, 0, 0))
        self.renderer.flush()
        self.scene.overlays.flush()
        self.assertGreater(marker.center_x, x)
        for visible in (False, True):
            self.parent.visible = visible
            self.renderer.flush()
            self.scene.overlays.flush()
            self.assertEqual(bool(marker.opacity), visible)
        self.child.detach_overlay("pin")

    def test_direct_and_inherited_light_updates_follow_world_matrix(self):
        main = self.stage()
        depth = Shader("depth-cube", THREE_SHADER_PATH / "passes/depth-cube")
        shadow = ShadowTemplate(shader=depth, resolution=32)
        lamp = LightTemplate(shadow_template=shadow).point(base_name="lamp")
        self.parent.add_child(lamp)
        Clock.tick_draw()
        cube = self.scene.stages.registry.require(lamp.name)
        for target in (lamp, self.parent):
            target.translate_by(Vector3(1, 0, 0))
            Clock.tick_draw()
            x = lamp.world_position.x
            self.assertEqual(cube.view.position.x, x)
            self.assertEqual(main.uniforms["point_light_positions"][0][0], x)
        for visible in (False, True):
            self.parent.visible = visible
            Clock.tick_draw()
            self.assertEqual(lamp.name not in self.renderer.hidden, visible)
            self.assertEqual(main.uniforms["point_light_count"], int(visible))
        self.parent.remove_child(lamp)
        Clock.tick_draw()
        self.assertFalse(self.scene.stages.dependencies_of("main"))
        self.assertIsNone(self.scene.stages.registry.get(lamp.name))
        self.assertEqual(main.uniforms["point_light_count"], 0)
