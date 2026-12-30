"""Exercise material, stage output and shadow samplers on an 8-unit device."""

import unittest
from unittest.mock import patch

from kivy.graphics import Fbo
from kivy.graphics import opengl as gl
from kivy.lang import Builder

from kivyfn.three import (
    DirectionalShadowMap,
    GraphicsCapabilityError,
    Material,
    PBRShader,
    Shader,
)
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Cube
from kivyfn.three.render.config import TEXTURE_SLOTS


class TextureSlotTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.scene.size = 48, 48
        self.shader = PBRShader()
        self.addCleanup(self.shader.destroy)
        self.texture = Texture2D.empty(4)
        self.addCleanup(self.texture.delete)
        self.get_int = GL.get_int
        self.limit = 8
        mock = patch.object(GL, "get_int", side_effect=self.get_limit)
        mock.start()
        self.addCleanup(mock.stop)

    def get_limit(self, name):
        if name == gl.GL_MAX_TEXTURE_IMAGE_UNITS:
            return self.limit
        return self.get_int(name)

    def screen(self, name="main", **kwargs):
        stage = self.scene.create_screen_stage(
            name, self.shader, tags={"mesh"}, **kwargs
        )
        self.addCleanup(self.scene.remove_stage, name)
        return stage

    def mesh(self):
        cube = Cube(tags={"mesh", "shadow_caster"})
        textures = dict.fromkeys(TEXTURE_SLOTS, self.texture)
        cube.set_material(Material(**textures))
        self.scene.root.add_child(cube)
        self.scene.renderer.flush()
        self.addCleanup(self.scene.renderer.flush)
        self.addCleanup(self.scene.root.clear_children)
        return self.scene.renderer.instances.instances_of(object3d=cube)

    def enable(self, stage):
        return DirectionalShadowMap(
            self.scene, stage, direction=Vector3(0, 0, -1), resolution=32
        )

    def test_material_with_extra_maps_and_shadow_on_eight_units(self):
        stage = self.screen()
        self.enable(stage)
        self.assertEqual(stage.target.shadow_slot, 7)
        instance = self.mesh()["main"]
        binders = instance.texture_binders
        slots = {key: binder.slot for key, binder in binders.items()}
        self.assertEqual(slots, self.shader.texture_slots)
        self.assertEqual(set(slots.values()), {1, 2, 3, 4, 5})
        outer = Fbo(size=(48, 48), with_depthbuffer=True)
        outer.add(self.scene.canvas)
        self.addCleanup(outer.remove, self.scene.canvas)
        outer.draw()
        self.assertEqual(gl.glGetError(), 0)

    def test_sharing_material_with_untextured_pass_preserves_flags(self):
        self.screen()
        self.screen("plain", use_textures=False)
        instances = self.mesh()
        lit, plain = instances["main"], instances["plain"]
        self.assertFalse(plain.texture_binders)
        flag = "use_base_color_texture"
        self.assertEqual(plain.bind_material.uniforms[flag].changes[flag], 0)
        self.assertEqual(lit.bind_material.uniforms[flag].changes[flag], 1)
        self.assertEqual(plain.material.uniforms[flag], 1)
        lit.material.base_color_texture = None
        self.scene.renderer.flush()
        self.assertNotIn("base_color_texture", lit.texture_binders)
        self.assertEqual(lit.bind_material.uniforms[flag].changes[flag], 0)

    def test_stage_outputs_respect_material_and_shadow_slots(self):
        depth = Shader("depth", THREE_SHADER_PATH / "passes/depth")
        self.addCleanup(depth.destroy)
        output = self.scene.create_texture_2d_stage(
            "depth", depth, "depth_texture", size=32
        )
        self.addCleanup(output.target.texture.delete)
        self.addCleanup(self.scene.remove_stage, "depth")
        stage = self.screen()
        self.enable(stage)
        attach = self.scene.attach_output
        for slot in (1, 5, 7):
            with self.assertRaises(ValueError):
                attach(name="depth", target_name="main", index=slot)
        record = attach(name="depth", target_name="main")
        self.assertEqual(record.index, 6)
        self.assertEqual(stage.used_texture_slots(), set(range(1, 8)))

    def test_exhaustion_and_invalid_bindings_leave_stage_intact(self):
        stage = self.screen()

        def bind(slot):
            return stage.bind_texture(
                uniform="other", texture=self.texture, slot=slot
            )

        with self.assertRaises(GraphicsCapabilityError):
            bind(8)
        bind(7)
        binding = bind(6)
        with self.assertRaises(GraphicsCapabilityError):
            self.enable(stage)
        self.assertIsNone(stage.shadow_map)
        self.assertFalse(self.scene.stages.dependencies_of("main"))
        stage.unbind_texture(binding)
        self.enable(stage)
        self.assertEqual(stage.target.shadow_slot, 6)

    def test_layout_is_fixed_per_stage_and_legacy_shader_keeps_slots(self):
        self.shader.texture_slots = {"normal_texture": 3}
        stage = self.screen()
        self.shader.texture_slots["normal_texture"] = 2
        self.assertEqual(stage.texture_slots, {"normal_texture": 3})
        self.shader.texture_slots = None
        with self.assertRaises(ValueError):
            stage.bind_texture(uniform="other", texture=self.texture, slot=3)
        depth = Shader("depth", THREE_SHADER_PATH / "passes/depth")
        self.addCleanup(depth.destroy)
        legacy = self.scene.create_screen_stage("legacy", depth)
        self.addCleanup(self.scene.remove_stage, "legacy")
        self.assertEqual(legacy.texture_slots, TEXTURE_SLOTS)
        self.assertEqual(legacy.disabled_texture_flags, ())

    def test_invalid_layout_is_rejected_before_registration(self):
        for slots in (
            {"unknown": 1},
            {"normal_texture": 0},
            {"base_color_texture": 2, "normal_texture": 2},
        ):
            self.shader.texture_slots = slots
            with self.assertRaises(ValueError):
                self.screen()
        self.shader.texture_slots = {"normal_texture": 8}
        with self.assertRaises(GraphicsCapabilityError):
            self.screen()
        self.assertEqual(len(self.scene.stages), 0)
