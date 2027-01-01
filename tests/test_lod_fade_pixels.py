"""Read the complementary LOD masks back from an actual screen stage."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo
from kivy.graphics.opengl import glGetError
from kivy.lang import Builder

from kivyfn.three import (
    LOD,
    Camera,
    LODGroup3D,
    Material,
    Shader,
    get_graphics_capabilities,
)
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.controls.interaction import RaycastPicker
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Plane


class LodFadePixelTests(TestCase):
    def setUp(self):
        bootstrap()
        caps = get_graphics_capabilities()
        if not caps.supports_instancing:
            self.skipTest(caps.reason)
        self.scene = Builder.load_string("Scene:")
        self.scene.size = 128, 128
        self.camera = Camera(projection="orthographic", ortho_size=4)
        shader = Shader("unlit", THREE_SHADER_PATH / "helper/unlit")
        self.stage = self.scene.create_screen_stage(
            "main", shader, camera=self.camera, tags={"x"}
        )
        self.addCleanup(self.camera.detach, self.stage.view)
        self.addCleanup(shader.destroy)
        self.addCleanup(self.scene.remove_stage, "main")
        self.addCleanup(self.scene.renderer.flush)
        self.addCleanup(self.scene.root.clear_children)
        self.fbo = Fbo(size=(128, 128), with_depthbuffer=True)
        with self.fbo:
            ClearColor(0, 0, 1, 1)
            ClearBuffers(clear_depth=True)
        self.fbo.add(self.scene.canvas)
        self.addCleanup(self.fbo.remove, self.scene.canvas)

        # Both levels cover exactly the same pixels. A blue dot in the
        # interior would indicate a gap between the two masks.
        mesh = Plane(1.5, 2, "xy").geometry
        fine = LOD.from_mesh(0.5, mesh, Material(base_color=[1, 0, 0, 1]))
        coarse = LOD.from_mesh(0, mesh, Material(base_color=[0, 1, 0, 1]))
        self.group = LODGroup3D([fine, coarse], fade_width=0.15, tags={"x"})
        self.scene.root.add_child(self.group)

    def draw(self, *, active=True):
        self.scene.renderer.flush()
        self.fbo.ask_update()
        self.fbo.draw()
        self.assertIsNone(self.group.render_error)
        self.assertEqual(glGetError(), 0)
        self.assertEqual(self.stage.lod_fade_active, active)
        return np.frombuffer(self.fbo.pixels, np.uint8).reshape(128, 128, 4)

    def fine_pixels(self, image, x=64):
        patch = image[48:80, x - 16:x + 16, :3]
        fine = np.all(patch == [255, 0, 0], axis=2)
        coarse = np.all(patch == [0, 255, 0], axis=2)
        self.assertTrue(np.all(fine | coarse))
        return fine

    def test_zoom_replaces_pixels_progressively_and_reversibly(self):
        self.group.add_instance()
        masks = []
        for width in (5, 4.3, 4, 3.7, 3.2):
            self.camera.ortho_size = width
            masks.append(self.fine_pixels(self.draw()))
            stats = self.scene.renderer.get_stats("main")
            overlap = int(3.2 < width < 5)
            self.assertEqual(stats.lod_transitions, overlap)
            self.assertEqual(stats.estimated_draw_calls, 1 + overlap)
            self.assertEqual(stats.triangles, 2 * (1 + overlap))
            self.assertEqual(sum(stats.lod_instances), 1)
        self.assertFalse(masks[0].any())
        self.assertTrue(masks[-1].all())
        self.assertAlmostEqual(masks[2].mean(), 0.5, delta=0.05)
        for before, after in zip(masks, masks[1:]):
            self.assertLess(before.sum(), after.sum())
            self.assertTrue(np.all(before <= after))
        self.camera.ortho_size = 4
        np.testing.assert_array_equal(self.fine_pixels(self.draw()), masks[2])
        self.stage.shader.reload()
        np.testing.assert_array_equal(self.fine_pixels(self.draw()), masks[2])

    def test_two_instances_in_one_draw_have_independent_coverage(self):
        for x, y in ((-1, 0.92), (1, 1.08)):
            self.group.add_instance(Vector3(x, 0, 0), scale=Vector3(1, y, 1))
        image = self.draw()
        self.assertTrue(0 < self.fine_pixels(image, 32).mean() < 0.4)
        self.assertTrue(0.6 < self.fine_pixels(image, 96).mean() < 1)
        np.testing.assert_array_equal(self.draw(), image)

    def test_missing_level_draws_the_remaining_mesh_solid(self):
        self.group.add_instance()
        self.group.parts[0].hide()
        self.assertFalse(self.fine_pixels(self.draw()).any())
        self.assertEqual(self.scene.renderer.get_stats().lod_transitions, 0)
        self.group.parts[0].show()
        self.assertAlmostEqual(self.fine_pixels(self.draw()).mean(), 0.5, 2)

    def test_incompatible_shader_keeps_plain_instances_until_reload(self):
        self.group.add_instance()
        self.draw()
        target = "kivyfn.three.render.instance_shader.fade_source"
        with patch(target, side_effect=ValueError("Unsupported shader")):
            self.stage.shader.reload()
            self.assertTrue(self.fine_pixels(self.draw(active=False)).all())
            stats = self.scene.renderer.get_stats()
            self.assertEqual(stats.lod_transitions, 0)
        self.stage.shader.reload()
        self.assertAlmostEqual(self.fine_pixels(self.draw()).mean(), 0.5, 2)

    def test_plain_neighbour_keeps_its_transform_after_detach(self):
        other = LODGroup3D(self.group.levels, tags={"x"})
        self.scene.root.add_child(other)
        other.add_instance(Vector3(1, 0, 0))
        self.group.add_instance(Vector3(-1, 0, 0))
        image = self.draw()
        self.assertTrue(self.fine_pixels(image, 96).all())
        self.assertFalse(self.fine_pixels(image, 32).all())
        self.scene.root.remove_child(self.group)
        image = self.draw(active=False)
        self.assertTrue(self.fine_pixels(image, 96).all())
        self.assertNotIn("kfn_fade", self.stage.program.vs)
        self.assertNotIn("kfn_cut", self.stage.program.fs)

    def test_screen_pick_follows_dominant_level_and_keeps_handle(self):
        picker = RaycastPicker("main")
        picker.attach(self.scene)
        self.group.pickable = True
        handle = self.group.add_instance()
        for size, level in ((4.3, 1), (4, 0), (3.7, 0)):
            self.camera.ortho_size = size
            self.draw()
            hit = picker.pick(SimpleNamespace(x=64, y=64))
            self.assertIs(hit.instance, handle)
            self.assertIs(hit.part, self.group.parts[level])
