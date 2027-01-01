"""Capture a real projected reflection under Kivy's offscreen backend."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo
from kivy.graphics import opengl as gl
from kivy.lang import Builder

from kivyfn.three import (
    Camera,
    DirectionalShadowMap,
    EnvironmentMap,
    GraphicsCapabilityError,
    Material,
    PBRShader,
    WindZone,
)
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.math.vector import Vector3
from kivyfn.three.primitives import Cube
from kivyfn.three.render.reflections import PlanarReflection


class _Receiver(PBRShader):
    @property
    def fragment_source(self):
        return (
            self.fragment_library
            + """
        uniform sampler2D kfn_reflection;
        uniform mat4 kfn_reflection_matrix;
        uniform int kfn_reflection_enabled;
        void main() {
            vec3 color = vec3(0.0);
            if (kfn_reflection_enabled != 0) {
                vec4 p = kfn_reflection_matrix * vec4(world, 1.0);
                color = texture2D(kfn_reflection, 0.5 + 0.5 * p.xy / p.w).rgb;
            }
            gl_FragColor = vec4(color, 1.0);
        }
        """
        )


class ReflectionTests(TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.scene.size = 96, 96
        self.camera = Camera(Vector3(0, 3, 6), Vector3.zero(), near=0.1)
        self.shader = _Receiver(wind=True)
        self.screen = self.scene.create_screen_stage(
            "main", self.shader, camera=self.camera, tags={"floor"}
        )
        self.screen.apply_uniform("ambient_color", [1, 1, 1])
        self.screen.apply_uniform("light_intensity", 0)
        self.addCleanup(self.camera.detach, self.screen.view)
        self.addCleanup(self.shader.destroy)
        self.addCleanup(self.remove_screen)
        floor = Cube(8, tags={"floor"})
        floor.set_translation(Vector3(0, -4, 0))
        red = Material(base_color=[1, 0, 0, 1])
        self.tree = Cube(1, material=red, tags={"reflection"})
        self.tree.set_translation(Vector3(0, 1, -2))
        self.scene.root.add_child(floor)
        self.scene.root.add_child(self.tree)
        self.scene.renderer.flush()
        self.addCleanup(self.scene.renderer.flush)
        self.addCleanup(self.scene.root.clear_children)
        self.frame = Fbo(size=(96, 96), with_depthbuffer=True)
        with self.frame:
            ClearColor(0, 0, 1, 1)
            ClearBuffers(clear_depth=True)
        self.frame.add(self.scene.canvas)
        self.addCleanup(self.frame.remove, self.scene.canvas)

    def remove_screen(self):
        if self.scene.stages.registry.get("main") is not None:
            self.scene.remove_stage("main")

    def enable(self):
        return PlanarReflection(self.scene, self.screen, resolution=64)

    def draw(self):
        self.scene.renderer.flush()
        self.frame.ask_update()
        self.frame.draw()
        self.assertEqual(gl.glGetError(), 0)
        return np.frombuffer(self.frame.pixels, np.uint8).reshape(96, 96, 4)

    def test_live_color_mask_height_and_tag(self):
        self.assertEqual(self.draw()[48, 48, 0], 0)
        mirror = self.enable()
        first = self.draw()
        self.assertEqual(first[48, 48, 0], 255)
        self.tree.set_translation(Vector3(1, 1, -2))
        moved = self.draw()
        self.assertEqual(moved[48, 48, 0], 0)
        self.assertTrue(np.any(moved[:, 49:, 0] == 255))
        self.tree.material.alpha_mode = "mask"
        self.tree.material.base_color = [1, 0, 0, 0]
        self.assertFalse(np.any(self.draw()[:, :, 0]))
        self.tree.material.base_color = [1, 0, 0, 1]
        np.testing.assert_array_equal(self.draw(), moved)
        mirror.update(2)
        self.draw()
        self.assertFalse(any(mirror.stage.target.read_pixels()))
        mirror.update(0)
        np.testing.assert_array_equal(self.draw(), moved)
        self.tree.untag("reflection")
        self.assertFalse(np.any(self.draw()[:, :, 0]))

    def test_camera_wind_light_resize_and_teardown(self):
        mirror = self.enable()
        view = mirror.stage.view
        self.assertEqual(view.position, Vector3(0, -3, 6))
        self.camera.projection = "orthographic"
        self.scene.size = (48, 96)
        WindZone().apply(self.screen, 2)
        self.screen.apply_uniform("light_intensity", 3)
        mirror.update(1)
        self.assertEqual(view.position, Vector3(0, -1, 6))
        self.assertEqual(view.target, Vector3(0, 2, 0))
        self.assertEqual(view.projection, "orthographic")
        self.assertGreater(view.ortho_size, self.camera.ortho_size)
        self.assertEqual(self.screen.uniforms["kfn_reflection_height"], 1)
        for name in ("wind_flow", "light_intensity"):
            self.assertEqual(
                mirror.stage.uniforms[name], self.screen.uniforms[name]
            )
        self.scene.hide_stage("main")
        self.assertIn(mirror.stage.name, self.scene.renderer.hidden)
        self.scene.show_stage("main")
        self.assertNotIn(mirror.stage.name, self.scene.renderer.hidden)
        target = mirror.stage.target
        self.scene.remove_stage(mirror.stage.name)
        mirror.close()
        self.assertEqual(target.texture.id, 0)
        self.assertIsNone(self.screen.reflection)
        self.assertFalse(self.scene.stages.dependencies_of("main"))
        other = self.enable()
        self.remove_screen()
        self.assertIsNone(other.stage)
        self.assertEqual(len(self.scene.stages), 0)

    def test_eight_units_with_lighting_keeps_the_sky_fallback(self):
        get_int = GL.get_int

        def limit(name):
            return (
                8 if name == gl.GL_MAX_TEXTURE_IMAGE_UNITS else get_int(name)
            )

        with patch.object(GL, "get_int", side_effect=limit):
            stage = self.screen
            light = np.full((16, 32, 3), 0.5, np.float32)
            stage.set_environment(EnvironmentMap(light, resolution=32))
            shadow = DirectionalShadowMap(
                self.scene, stage, direction=Vector3(0, -1, 0), resolution=32
            )
            self.assertEqual(stage.used_texture_slots(), set(range(1, 8)))
            with self.assertRaises(GraphicsCapabilityError):
                self.enable()
            self.assertIsNone(stage.reflection)
            self.assertIs(stage.shadow_map, shadow)
            self.assertIsNotNone(stage.environment)
            shadow.close()
            self.enable()
            self.assertEqual(stage.target.reflection_slot, 7)
            self.assertEqual(self.draw()[48, 48, 0], 255)

    def test_restores_mask_and_receiver_texture_units(self):
        mirror = self.enable()
        slot = self.screen.target.reflection_slot
        image = Texture2D.from_pixels(size=1, pixels=bytes((255, 255, 255, 0)))
        self.addCleanup(image.delete)
        sentinel = Texture2D.empty(4)
        self.addCleanup(sentinel.delete)
        self.tree.material.alpha_mode = "mask"
        self.tree.material.base_color_texture = image
        active = GL.get_int(gl.GL_ACTIVE_TEXTURE)
        self.addCleanup(gl.glActiveTexture, active)
        for index in (mirror.stage.target.mask_slot, slot):
            GL.active_texture(index)
            old = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
            self.addCleanup(gl.glBindTexture, gl.GL_TEXTURE_2D, old)
            self.addCleanup(GL.active_texture, index)
            sentinel.bind_to(index)
        self.assertEqual(self.draw()[48, 48, 0], 0)
        for index in (mirror.stage.target.mask_slot, slot):
            GL.active_texture(index)
            self.assertEqual(GL.get_int(gl.GL_TEXTURE_BINDING_2D), sentinel.id)

    def test_bad_buffer_or_binding_preserves_shadow(self):
        shadows = DirectionalShadowMap(
            self.scene, self.screen, direction=Vector3(1, -1, 0), resolution=32
        )
        before = self.draw()
        slots = self.screen.used_texture_slots()
        with self.assertRaises(GraphicsCapabilityError):
            PlanarReflection(self.scene, self.screen, resolution=2**30)
        texture = Texture2D.empty(64)
        with (
            patch.object(Texture2D, "empty", return_value=texture),
            patch.object(
                self.screen, "bind_texture", side_effect=RuntimeError
            ),
            self.assertRaises(GraphicsCapabilityError),
        ):
            self.enable()
        self.assertEqual(texture.id, 0)
        self.assertIs(self.screen.shadow_map, shadows)
        self.assertIsNone(self.screen.reflection)
        self.assertEqual(self.screen.used_texture_slots(), slots)
        np.testing.assert_array_equal(self.draw(), before)
        mirror = self.enable()
        self.assertNotIn(self.screen.target.reflection_slot, slots)
        self.assertEqual(self.draw()[48, 48, 0], 255)
        shadows.close()
        self.assertEqual(self.draw()[48, 48, 0], 255)
        mirror.close()
        self.assertEqual(self.draw()[48, 48, 0], 0)

    def test_reload_or_failure_is_atomic(self):
        mirror = self.enable()
        before = self.draw()
        target = mirror.stage.target
        target.delete_resources()
        target.texture.delete()
        mirror._reload()
        self.assertTrue(target.texture.id)
        np.testing.assert_array_equal(self.draw(), before)
        target.delete_resources()
        target.texture.delete()
        with patch.object(mirror, "_allocate", side_effect=RuntimeError):
            mirror._reload()
        self.assertIsNone(mirror.stage)
        self.assertEqual(self.screen.uniforms["kfn_reflection_enabled"], 0)
        self.assertFalse(self.scene.stages.dependencies_of("main"))
        self.assertEqual(self.draw()[48, 48, 0], 0)
