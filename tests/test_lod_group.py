"""Authoring, stable world queries and picking through a detail change."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from kivy.graphics.opengl import glGetError
from kivy.lang import Builder

from kivyfn.three import (
    LOD,
    Camera,
    GraphicsCapabilities,
    GraphicsCapabilityError,
    LODGroup3D,
    Material,
    Shader,
    get_graphics_capabilities,
)
from kivyfn.three.assets import lod
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.controls.interaction import RaycastPicker, RenderIdPicker
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Cube


def meshes():
    material = Material()
    return [
        LOD.from_mesh(0.3, Cube(2).geometry, material),
        LOD.from_mesh(0.0, Cube(1).geometry, material),
    ]


class AuthoringTests(TestCase):
    def setUp(self):
        bootstrap()
        self.levels = meshes()

    def test_invalid_levels(self):
        high, low = self.levels
        for value in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                LOD(value, low.blueprint)
        for value in ("0.2", False, None):
            with self.assertRaises(TypeError):
                LOD(value, low.blueprint)
        for levels in ([], [low], [low, high, low], [high, high, low]):
            with self.assertRaises(ValueError):
                LODGroup3D(levels)
        with self.assertRaises(ValueError):
            LODGroup3D([high, LOD(0.1, low.blueprint)])
        with self.assertRaises(TypeError):
            LODGroup3D([high, low.blueprint])

    def test_invalid_bias_and_hysteresis(self):
        for value in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                LODGroup3D(self.levels, stage_lod_bias={"x": value})
        with self.assertRaises(ValueError):
            LODGroup3D(self.levels, stage_lod_bias={"": 1})
        with self.assertRaises(TypeError):
            LODGroup3D(self.levels, stage_lod_bias={"x": True})
        with self.assertRaises(TypeError):
            LODGroup3D(self.levels, stage_lod_bias=[])
        for value in (-0.2, 1, float("nan")):
            with self.assertRaises(ValueError):
                LODGroup3D(self.levels, hysteresis=value)

    def test_fade_width_is_an_opt_in_fraction(self):
        for width in (True, "0.1", None):
            with self.assertRaises(TypeError):
                LODGroup3D(self.levels, fade_width=width)
        for width in (-1, 1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                LODGroup3D(self.levels, fade_width=width)
        with patch.object(lod, "get_graphics_capabilities"):
            self.assertEqual(LODGroup3D(self.levels).fade_width, 0)
            group = LODGroup3D(self.levels, fade_width=0.13)
            self.assertEqual(group.fade_width, 0.13)

    def test_missing_capability_uses_existing_error(self):
        caps = GraphicsCapabilities("test", "2.0", reason="unavailable")
        with (
            patch.object(lod, "get_graphics_capabilities", return_value=caps),
            self.assertRaises(GraphicsCapabilityError) as caught,
        ):
            LODGroup3D(self.levels)
        self.assertIs(caught.exception.capabilities, caps)
        self.assertEqual(caught.exception.feature, "instancing")

    def test_settings_are_snapshots_and_parts_share_handles(self):
        bias = {"shadow": 0.25}
        with patch.object(lod, "get_graphics_capabilities"):
            group = LODGroup3D(iter(self.levels), stage_lod_bias=bias)
            with self.assertRaises(ValueError):
                LODGroup3D(self.levels, cell_size=1)
        self.assertEqual(group.levels, tuple(self.levels))
        self.levels.clear()
        bias.clear()
        self.assertEqual(group.level_count, 2)
        self.assertEqual(group.stage_lod_bias, {"shadow": 0.25})
        with self.assertRaises(TypeError):
            group.stage_lod_bias["shadow"] = 1
        with self.assertRaises(IndexError):
            group.level_parts(2)
        handle = group.add_instance()
        for i, part in enumerate(group.parts):
            self.assertIs(part.instance_owner, group)
            self.assertEqual(part.lod_level, i)
            self.assertEqual(group.level_parts(i), (part,))
            self.assertFalse(part.frustum_culling)
            self.assertIs(part.instances[0], handle)


class GroupPickingTests(TestCase):
    def setUp(self):
        bootstrap()
        caps = get_graphics_capabilities()
        if not caps.supports_instancing:
            self.skipTest(caps.reason)
        self.scene = Builder.load_string("Scene:")
        self.scene.size = (128, 128)
        self.camera = Camera(projection="orthographic", ortho_size=8)
        shader = Shader("id", THREE_SHADER_PATH / "passes/id")
        self.addCleanup(shader.destroy)
        self.stage = self.scene.create_texture_2d_stage(
            "id",
            shader,
            "id_color",
            size=128,
            camera=self.camera,
            tags={"pick"},
            use_render_id=True,
            use_material=False,
            use_textures=False,
        )
        self.addCleanup(self.stage.target.texture.delete)
        self.addCleanup(self.scene.remove_stage, "id")
        self.addCleanup(self.camera.detach, self.stage.view)
        self.addCleanup(self.scene.renderer.flush)
        self.addCleanup(self.scene.root.clear_children)
        self.group = LODGroup3D(meshes(), pickable=True, tags={"pick"})
        self.scene.root.add_child(self.group)
        self.pickers = (RaycastPicker("id"), RenderIdPicker("id"))
        for picker in self.pickers:
            picker.attach(self.scene)

    def draw(self):
        self.scene.renderer.flush()
        self.scene.canvas.ask_update()
        self.scene.canvas.draw()
        self.assertIsNone(self.group.render_error)
        self.assertEqual(glGetError(), 0)
        return self.scene.renderer.get_stats("id")

    def check_hit(self, handle, level, distance):
        for picker in self.pickers:
            hit = picker.pick(SimpleNamespace(x=64, y=64))
            self.assertIs(hit.instance, handle)
            self.assertIs(hit.target, self.group)
            self.assertIs(hit.part, self.group.parts[level])
            self.assertAlmostEqual(hit.distance, distance)

    def test_compact_rows_map_back_to_the_same_handle(self):
        first = self.group.add_instance(
            Vector3(-3, 0, 0), scale=Vector3(2, 2, 2)
        )
        target = self.group.add_instance()
        self.assertEqual(self.draw().lod_instances, (1, 1))
        self.check_hit(target, 1, 9.5)
        # The ray crosses the fine mesh alone. Both pickers see empty space.
        for picker in self.pickers:
            self.assertIsNone(picker.pick(SimpleNamespace(x=76, y=64)))
        ray = Vector3(0.75, 0, 10), Vector3(0, 0, -1)
        self.assertIs(self.group.raycast_instance(*ray)[2], target)
        first.remove()
        self.camera.ortho_size = 5
        self.assertEqual(self.draw().lod_instances, (1, 0))
        self.check_hit(target, 0, 9.0)
        target.hide()
        self.assertEqual(self.draw().lod_instances, (0, 0))
        for picker in self.pickers:
            self.assertIsNone(picker.pick(SimpleNamespace(x=64, y=64)))
        target.show()
        self.camera.ortho_size = 8
        self.draw()
        self.check_hit(target, 1, 9.5)

    def test_culling_remains_opt_in_and_counts_add_across_groups(self):
        self.group.add_instance(Vector3(50, 0, 0))
        other = LODGroup3D(meshes(), tags={"pick"}, frustum_culling=True)
        other.add_instances([[50, 0, 0], [0, 0, 0]])
        self.scene.root.add_child(other)
        stats = self.draw()
        self.assertEqual(stats.lod_instances, (0, 2))
        self.assertEqual(stats.lod_triangles, (0, 24))
        self.assertEqual(stats.culled_instances, 1)
        self.assertEqual(stats.estimated_draw_calls, 2)
        self.assertFalse(self.group.frustum_culling)
        self.group.hide()
        other.set_translation(Vector3(50, 0, 0))
        stats = self.draw()
        self.assertEqual(stats.lod_instances, (0, 0))
        self.assertEqual(stats.lod_triangles, (0, 0))
        self.assertEqual(stats.culled_instances, 2)
        self.assertEqual(stats.estimated_draw_calls, 0)
