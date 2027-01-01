"""Verify level selection against actual color and shadow map pixels."""

import unittest

import numpy as np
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
from kivyfn.three.math.vector import Vector3
from kivyfn.three.parsers.obj import ObjAsset, ObjBlueprint
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Cube
from kivyfn.three.render.renderer import RenderStats


def levels():
    def box(name, size, rgb):
        material = Material(base_color=[*rgb, 1.0])
        return ObjAsset(name, Cube(size).geometry, material)

    # The two halves together span two units. Smaller substitutes must
    # still use that full height for selection, including in shadow passes.
    left = box("left", 1, (1.0, 0.0, 0.0))
    right = box("right", 1, (1.0, 1.0, 0.0))
    for part, x in ((left, -0.5), (right, 0.5)):
        part.transform.set_scale(Vector3(1, 2, 2))
        part.transform.set_translation(Vector3(x, 0, 0))
    high = ObjBlueprint({"left": left, "right": right})
    mid = ObjBlueprint({"mid": box("mid", 1, (0.0, 1.0, 0.0))})
    far = ObjBlueprint({"far": box("far", 0.6, (0.0, 0.0, 1.0))})
    return [LOD(0.3, high), LOD(0.1, mid), LOD(0.0, far)]


def pixels(stage, face=None):
    target = stage.target
    raw = target.read_face_pixels(face) if face else target.read_pixels()
    return np.frombuffer(raw, np.uint8).reshape(128, 128, 4)


class LodRenderingTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        caps = get_graphics_capabilities()
        if not caps.supports_instancing:
            self.skipTest(caps.reason)
        self.scene = Builder.load_string("Scene:")
        self.renderer = self.scene.renderer
        self.camera = Camera(projection="orthographic", ortho_size=5)
        self.main = self.stage("main", self.camera)
        self.group = LODGroup3D(
            levels=levels(),
            tags={"x"},
            frustum_culling=True,
            cell_size=4,
            hysteresis=0.08,
            stage_lod_bias={"shadow": 0.5},
        )
        self.scene.root.add_child(self.group)
        self.addCleanup(self.renderer.flush)
        self.addCleanup(self.scene.root.clear_children)

    def stage(self, name, camera=None):
        depth = "depth" if camera else "depth-cube"
        path = "helper/unlit" if name == "main" else f"passes/{depth}"
        directory = THREE_SHADER_PATH / path
        shader = Shader(directory.name, directory)
        self.addCleanup(shader.destroy)
        if camera:
            stage = self.scene.create_texture_2d_stage(
                name,
                shader,
                "color",
                size=128,
                tags={"x"},
                camera=camera,
                use_material=name == "main",
            )
            self.addCleanup(camera.detach, stage.view)
        else:
            stage = self.scene.create_texture_cube_stage(
                name, shader, "shadow_map", size=128, tags={"x"}
            )
            stage.view.position = Vector3.zero()
            stage.view.far = 20
            stage.apply_uniform("shadow_far", 20.0)
        self.addCleanup(stage.target.texture.delete)
        self.addCleanup(self.remove_stage, stage)
        return stage

    def remove_stage(self, stage):
        if self.scene.stages.registry.stages.get(stage.name) is stage:
            self.scene.remove_stage(stage.name)

    def draw(self):
        self.renderer.flush()
        self.scene.canvas.ask_update()
        self.scene.canvas.draw()
        self.assertIsNone(self.group.render_error)
        self.assertEqual(glGetError(), 0)
        return self.renderer.get_stats("main")

    def test_live_bias_with_stationary_camera(self):
        self.group.add_instance()
        self.assertEqual(self.draw().lod_instances, (1, 0, 0))
        self.group.lod_bias = 0.5
        self.assertEqual(self.draw().lod_instances, (0, 1, 0))
        for invalid in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                self.group.lod_bias = invalid
        self.assertEqual(self.group.lod_bias, 0.5)
        self.group.lod_bias = 1.0
        self.assertEqual(self.draw().lod_instances, (1, 0, 0))

    def test_multipart_hysteresis_and_independent_shadow_bias(self):
        light = Camera(projection="orthographic", ortho_size=5)
        shadow = self.stage("shadow", light)
        self.group.add_instance()
        high = RenderStats(1, 2, 2, 24, 0, (1, 0, 0), (24, 0, 0))
        mid = RenderStats(1, 1, 1, 12, 0, (0, 1, 0), (0, 12, 0))
        far = RenderStats(1, 1, 1, 12, 0, (0, 0, 1), (0, 0, 12))
        self.assertEqual(self.draw(), high)
        color = pixels(self.main)
        self.assertEqual(color[64, 52].tolist(), [255, 0, 0, 255])
        self.assertEqual(color[64, 76].tolist(), [255, 255, 0, 255])
        self.assertEqual(self.renderer.get_stats("shadow"), mid)
        depth = pixels(shadow)
        self.assertTrue(depth[64, 74, 3])
        self.assertFalse(depth[64, 84, 3])
        # Remain at the previous level inside the 0.276 to 0.324 band.
        for width, expected in ((7, high), (8, mid), (6.5, mid), (5, high)):
            with self.subTest(width=width):
                self.camera.ortho_size = width
                self.assertEqual(self.draw(), expected)
        self.camera.ortho_size = 30
        self.assertEqual(self.draw(), far)
        self.assertEqual(pixels(self.main)[64, 64].tolist(), [0, 0, 255, 255])
        np.testing.assert_array_equal(pixels(shadow), depth)
        self.assertEqual(self.renderer.get_stats().lod_instances, (0, 1, 1))

    def test_pan_changes_selected_rows_without_changing_counts(self):
        self.camera.projection = "perspective"
        self.camera.fov = 90
        copies = [[-1, 0, -2.5], [3, 0, -6], [21, 0, -2.5], [17, 0, -6]]
        self.group.add_instances(copies)
        expected = RenderStats(1, 3, 3, 36, 4, (1, 1, 0), (24, 12, 0))

        def pan(x):
            self.camera.set_look_at(Vector3(x, 0, 0), Vector3(x, 0, -1))
            self.assertEqual(self.draw(), expected)
            return pixels(self.main)

        left = pan(0)
        right = pan(20)
        self.assertEqual(left[64, 96].tolist(), [0, 255, 0, 255])
        self.assertEqual(right[64, 32].tolist(), [0, 255, 0, 255])
        self.assertTrue(left[64, 32, 0])
        self.assertTrue(right[64, 96, 0])
        self.main.shader.reload()
        np.testing.assert_array_equal(pan(20), right)
        self.scene.remove_stage("main")
        self.assertEqual(self.renderer.get_stats().passes, 0)
        self.main = self.stage("main", self.camera)
        np.testing.assert_array_equal(pan(0), left)

    def test_hidden_and_untagged_levels_use_the_nearest_available(self):
        self.camera.ortho_size = 10
        self.group.add_instance()
        (middle,) = self.group.level_parts(1)
        self.assertEqual(self.draw().lod_instances, (0, 1, 0))
        original = pixels(self.main)
        middle.hide()
        # Both substitutes are one level away. Prefer the finer one.
        self.assertEqual(self.draw().lod_instances, (1, 0, 0))
        self.assertTrue(pixels(self.main)[64, 60, 0])
        for part in self.group.level_parts(0):
            part.untag("x")
        self.assertEqual(self.draw().lod_instances, (0, 0, 1))
        self.assertTrue(pixels(self.main)[64, 64, 2])
        middle.show()
        self.assertEqual(self.draw().lod_instances, (0, 1, 0))
        np.testing.assert_array_equal(pixels(self.main), original)

    def test_cube_seam_counts_one_copy_but_submits_both_faces(self):
        shadow = self.stage("shadow")
        copies = [[2.5, 0, 0], [-8, 0, 0], [3, 0, 3], [0, 0, 50]]
        self.group.add_instances(copies)
        self.draw()
        expected = RenderStats(6, 3, 3, 48, 2, (0, 2, 1), (0, 36, 12))
        self.assertEqual(self.renderer.get_stats("shadow"), expected)
        for face in shadow.target.faces:
            drawn = pixels(shadow, face)[:, :, 3].any()
            self.assertEqual(drawn, face in {"px", "nx", "pz"}, face)
        shadow.view.position = Vector3(0, 0, 42)
        self.draw()
        moved = RenderStats(6, 1, 1, 12, 6, (0, 0, 1), (0, 0, 12))
        self.assertEqual(self.renderer.get_stats("shadow"), moved)
        self.assertFalse(pixels(shadow, "px").any())
        self.assertTrue(pixels(shadow, "pz")[64, 64, 3])

    def test_unculled_cube_reuses_one_stream_and_counts_every_face(self):
        self.scene.root.clear_children()
        self.group = LODGroup3D(levels(), tags={"x"})
        self.scene.root.add_child(self.group)
        shadow = self.stage("shadow")
        self.group.add_instance(Vector3(6, 0, 0))
        self.draw()
        expected = RenderStats(6, 1, 6, 72, 0, (0, 1, 0), (0, 72, 0))
        self.assertEqual(self.renderer.get_stats("shadow"), expected)
        self.assertTrue(pixels(shadow, "px").any())
        self.assertFalse(pixels(shadow, "nx").any())
        selection = self.group._culling._stages[shadow]
        self.assertEqual(len(selection.views[1]), 1)
