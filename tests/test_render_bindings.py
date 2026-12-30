"""Check renderer work counts and state without wall-clock thresholds."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from kivy.lang import Builder

from kivyfn.three import Material, Shader
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl import Texture2D, context
from kivyfn.three.graphics.gl.context import (
    BindMaterial,
    BindSkin,
    BindUniform,
)
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Cube
from kivyfn.three.render.renderer import RenderStats


class PaletteTests(unittest.TestCase):
    def test_empty_palette_has_no_callback_and_only_flips_flag_once(self):
        skin = BindSkin()
        matrices = skin.joint_matrices
        self.assertIsNone(matrices._callback)
        self.assertEqual(matrices.children, [])
        with patch.object(
            BindUniform, "sync", autospec=True, side_effect=BindUniform.sync
        ) as sync:
            for count in (1, 2, 2, 0, 0, 1):
                data = bytes(64 * count)
                skin.sync(data=data, count=count)
                callback = matrices.bind_callback
                self.assertEqual(
                    matrices.children, [callback] if count else []
                )
                self.assertEqual(callback.data, data)
                self.assertEqual(callback.count, count)
            self.assertEqual(
                sync.call_args_list,
                [call(skin.use_skinning, flag) for flag in (1, 0, 1)],
            )

    def test_shared_locations_still_upload_each_palette_on_held_frames(self):
        shader = SimpleNamespace(vs="vertex", fs="fragment")
        cache = context.UniformLocations(shader)
        self.addCleanup(cache.close)
        palettes = [b"a" * 64, b"b" * 64]
        skins = [BindSkin(data=p, count=1, locations=cache) for p in palettes]
        with (
            patch.object(context.GL, "get_int", return_value=12),
            patch.object(
                context, "glGetUniformLocation", return_value=0
            ) as loc,
            patch.object(context, "glUniformMatrix4fv") as upload,
        ):
            for skin in skins * 2:
                skin.joint_matrices.bind_callback.apply()
            loc.assert_called_once_with(12, b"joint_matrices")
            self.assertEqual(
                upload.call_args_list,
                [call(0, 1, context.GL_FALSE, p) for p in palettes * 2],
            )

    def test_program_change_missing_uniform_and_context_recreation(self):
        shader = SimpleNamespace(vs="vertex", fs="fragment")
        owner = Mock()
        with patch.object(context, "get_context", return_value=owner):
            cache = context.UniformLocations(shader)
        owner.add_reload_observer.assert_called_once_with(
            cache.clear, before=True
        )
        skin = BindSkin(data=bytes(64), count=1, locations=cache)
        draw = skin.joint_matrices.bind_callback.apply
        with (
            patch.object(context.GL, "get_int", return_value=0) as active,
            patch.object(context, "glGetUniformLocation") as lookup,
            patch.object(context, "glUniformMatrix4fv") as upload,
        ):
            lookup.side_effect = [-1, 7, 8, 4]
            draw()
            lookup.assert_not_called()
            active.return_value = 12
            draw()
            draw()
            lookup.assert_called_once_with(12, b"joint_matrices")
            upload.assert_not_called()
            active.return_value = 15
            draw()
            shader.fs = "changed"
            draw()
            observer = owner.add_reload_observer.call_args.args[0]
            observer(owner)
            draw()
            self.assertEqual(
                [c.args[0] for c in upload.call_args_list], [7, 8, 4]
            )
        cache.close()
        owner.remove_reload_observer.assert_called_once_with(
            cache.clear, before=True
        )


class RenderBindingTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.renderer = self.scene.renderer
        self.shader = Shader("depth", THREE_SHADER_PATH / "passes/depth")
        self.addCleanup(self.shader.destroy)
        self.addCleanup(self.remove_stages)

    def remove_stages(self):
        for stage in self.renderer.stages.registry.stages.values():
            self.scene.remove_stage(stage.name)
            if not stage.is_screen:
                stage.target.texture.delete()

    def stage(self, name="main", **options):
        return self.scene.create_screen_stage(
            name, self.shader, tags={"draw"}, **options
        )

    def cube(self):
        cube = Cube(tags={"draw"})
        self.scene.root.add_child(cube)
        return cube

    def instance(self, cube, name="main"):
        return self.renderer.instances.instances_of(object3d=cube)[name]

    def test_stage_caches_are_independent_and_reload_invalidates_both(self):
        first, second = self.stage(), self.stage("second")
        with patch.object(context, "glGetUniformLocation") as lookup:
            lookup.side_effect = [1, 3, 5, 7]
            for expected in ((1, 3), (5, 7)):
                for stage, value in zip((first, second), expected):
                    locations = stage._uniform_locations
                    self.assertEqual(locations.get(1, "joint_matrices"), value)
                    self.assertEqual(locations.get(1, "joint_matrices"), value)
                self.shader.reload()

    def test_rigid_flags_and_normal_reuse_without_transform_aliasing(self):
        self.stage()
        a, b = self.cube(), self.cube()
        self.renderer.flush()
        first, second = self.instance(a), self.instance(b)
        self.assertIsNone(first.bind_skin.joint_matrices._callback)
        flag = first.bind_geometry.use_skinning
        self.assertIs(flag, first.bind_skin.use_skinning)
        self.assertEqual(flag.changes["use_skinning"], 0)
        first.bind_skin.sync(data=bytes(64), count=1)
        self.assertEqual(flag.changes["use_skinning"], 1)
        self.assertEqual(
            second.bind_skin.use_skinning.changes["use_skinning"], 0
        )

        def normal(instance):
            return instance.bind_transform.normal_mat.changes["normal_mat"]

        original = normal(first)
        self.assertIs(original, normal(second))
        b.translate_by(Vector3(1, 2, 3))
        self.renderer.flush()
        self.assertIs(normal(second), original)
        b.set_scale(Vector3(-1, 2, 3))
        self.renderer.flush()
        self.assertIsNot(normal(second), original)
        self.assertIs(normal(first), original)

    def test_only_enabled_material_binds_once_per_change(self):
        self.stage(use_material=False, use_textures=False)
        self.stage("lit", use_material=True, use_textures=False)
        with patch.object(
            BindMaterial, "sync", autospec=True, side_effect=BindMaterial.sync
        ) as writes:
            cube = self.cube()
            self.renderer.flush()
            self.assertEqual(writes.call_count, 1)
            self.assertIsNone(self.instance(cube)._bind_material)
            material = Material(custom={"tint": 2.0})
            cube.set_material(material)
            material.set_custom("tint", 3.0)
            self.renderer.flush()
            self.assertEqual(writes.call_count, 2)
            binding = self.instance(cube, "lit").bind_material
            self.assertEqual(binding.uniforms["tint"].changes["tint"], 3.0)
            material.remove_custom("tint")
            self.renderer.flush()
            self.assertNotIn("tint", binding.uniforms)
            self.assertEqual(writes.call_count, 3)
            self.assertIs(self.instance(cube).bind_material.material, material)

    def test_texture_only_stage_tracks_replacement_and_removal(self):
        self.stage(use_material=False, use_textures=True)
        cube = self.cube()
        self.renderer.flush()
        instance = self.instance(cube)
        for _ in range(2):
            texture = Texture2D.empty(4)
            self.addCleanup(texture.delete)
            cube.set_material(Material(base_color_texture=texture))
            self.renderer.flush()
            binding = instance.texture_binders["base_color_texture"]
            self.assertIs(binding.texture, texture)
            self.assertEqual(binding.slot, 1)
        cube.material.base_color_texture = None
        self.renderer.flush()
        self.assertFalse(instance.texture_binders)
        self.assertIsNone(instance._bind_material)

    def test_stats_exclude_detached_groups_and_nontriangle_primitives(self):
        stage = self.stage()
        cube = self.cube()
        cube.geometry.mode = "lines"
        self.renderer.flush()
        stats = self.renderer.get_stats
        self.assertEqual(stats(), RenderStats(1, 1, 1, 0))
        stage.clear()
        self.assertEqual(stats(), RenderStats(1, 0, 0, 0))

    def test_stats_count_faces_visibility_and_each_stage_membership(self):
        self.stage()
        self.scene.create_texture_cube_stage(
            "shadow", self.shader, "shadow_map", tags={"draw"}, size=16
        )
        a, b = self.cube(), self.cube()
        stats = self.renderer.get_stats
        self.assertEqual(stats(), RenderStats(7, 0, 0, 0))
        self.renderer.flush()
        self.assertEqual(stats(), RenderStats(7, 4, 14, 168))
        self.assertEqual(stats("shadow"), RenderStats(6, 2, 12, 144))
        self.scene.hide_stage("main")
        a.hide()
        self.renderer.flush()
        self.assertEqual(stats("main"), RenderStats(0, 0, 0, 0))
        self.assertEqual(stats(), RenderStats(6, 1, 6, 72))
        self.scene.show_stage("main")
        b.untag("draw")
        self.renderer.flush()
        self.assertEqual(stats(), RenderStats(7, 0, 0, 0))
        with self.assertRaises(KeyError):
            stats("missing")
