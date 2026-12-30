"""Read the receiver pixels after the real caster and screen stages run."""

import unittest
from unittest.mock import patch

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo
from kivy.graphics.opengl import glGetError
from kivy.lang import Builder

from kivyfn.three import (
    FXAA,
    Camera,
    DirectionalShadowMap,
    GraphicsCapabilityError,
    Shader,
)
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.math.vector import Vector3
from kivyfn.three.primitives import Cube


class Receiver(Shader):
    @property
    def vertex_source(self):
        return """
        #ifdef GL_ES
        precision highp float;
        #endif
        attribute vec3 v_pos;
        uniform mat4 model_mat;
        uniform mat4 projection_mat;
        uniform mat4 view_mat;
        varying vec3 world;
        void main() {
            vec4 point = model_mat * vec4(v_pos, 1.0);
            world = point.xyz;
            gl_Position = projection_mat * view_mat * point;
        }
        """

    @property
    def fragment_source(self):
        return """
        #ifdef GL_ES
        precision highp float;
        #endif
        varying vec3 world;
        #pragma kivyfn directional_shadow
        void main() {
            float light = 1.0;
            #ifdef KIVYFN_DIRECTIONAL_SHADOW
            vec2 coverage = directionalShadow(world);
            light -= coverage.x * coverage.y;
            #endif
            gl_FragColor = vec4(vec3(light), 1.0);
        }
        """


class DirectionalShadowTests(unittest.TestCase):
    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.scene.size = (96, 96)
        camera = Camera(projection="orthographic", ortho_size=6)
        self.shader = Receiver("receiver")
        self.screen = self.scene.create_screen_stage(
            "main", self.shader, camera=camera, tags={"ground"}
        )
        self.addCleanup(camera.detach, self.screen.view)
        self.addCleanup(self.shader.destroy)
        self.addCleanup(self.remove_screen)
        ground = Cube(6, tags={"ground"})
        ground.set_translation(Vector3(0, 0, -3))
        self.caster = Cube(1, tags={"shadow_caster"})
        self.caster.set_translation(Vector3(-1, 0, 2))
        self.scene.root.add_child(ground)
        self.scene.root.add_child(self.caster)
        self.scene.renderer.flush()
        self.addCleanup(self.scene.renderer.flush)
        self.addCleanup(self.scene.root.clear_children)
        self.outer = Fbo(size=(96, 96), with_depthbuffer=True)
        with self.outer:
            ClearColor(1, 0, 1, 1)
            ClearBuffers(clear_depth=True)
        self.outer.add(self.scene.canvas)
        self.addCleanup(self.outer.remove, self.scene.canvas)

    def remove_screen(self):
        if self.scene.stages.registry.get("main") is not None:
            self.scene.remove_stage("main")

    def enable(self, **kwargs):
        kwargs.setdefault("direction", Vector3(0, 0, -1))
        kwargs.setdefault("distance", 4.0)
        kwargs.setdefault("resolution", 64)
        return DirectionalShadowMap(self.scene, self.screen, **kwargs)

    def draw(self):
        self.scene.renderer.flush()
        self.outer.ask_update()
        self.outer.draw()
        self.assertEqual(glGetError(), 0)
        image = np.frombuffer(self.outer.pixels, np.uint8).reshape(96, 96, 4)
        np.testing.assert_array_equal(image[:, :, 0], image[:, :, 1])
        return image[:, :, 0]

    def test_first_frame_motion_visibility_and_filter(self):
        direct = self.draw()
        self.assertTrue(np.all(direct == 255))
        self.enable()
        first = self.draw()
        self.assertEqual(first[48, 32], 0)
        self.assertEqual(first[48, 64], 255)
        self.assertTrue(np.any((first > 0) & (first < 255)))
        self.caster.set_translation(Vector3(1, 0, 2))
        moved = self.draw()
        self.assertEqual(moved[48, 32], 255)
        self.assertEqual(moved[48, 64], 0)
        self.caster.visible = False
        np.testing.assert_array_equal(self.draw(), direct)
        self.caster.visible = True
        self.caster.untag("shadow_caster")
        np.testing.assert_array_equal(self.draw(), direct)

    def test_angled_light_and_caster_behind_receiver(self):
        self.enable(direction=Vector3(0.5, 0, -1))
        self.assertEqual(self.draw()[48, 48], 0)
        self.caster.set_translation(Vector3(0, 0, -1))
        self.assertTrue(np.all(self.draw() == 255))

    def test_rotate_without_reallocating_or_losing_center(self):
        shadows = self.enable()
        shadows.set_center(Vector3(0.5, 0.0, 0.0))
        before = self.draw()
        target = shadows.stage.target
        texture = target.texture.id
        with self.assertRaises(ValueError):
            shadows.set_direction(Vector3.zero())
        np.testing.assert_array_equal(before, self.draw())
        shadows.set_direction(Vector3(0.5, 0, -1))
        self.assertEqual(self.draw()[48, 48], 0)
        self.assertEqual(target.texture.id, texture)
        self.assertIs(shadows.stage.target, target)
        shadows.set_direction(Vector3(0, 0, -1))
        np.testing.assert_array_equal(before, self.draw())
        shadows.close()
        with self.assertRaises(RuntimeError):
            shadows.set_direction(Vector3(0, 1, 0))

    def test_snap_and_distance_fade(self):
        shadows = self.enable()
        before = self.draw()
        view = shadows.stage.uniforms["view_mat"]
        shadows.set_center(Vector3(0.01, 0, 0))
        self.assertIs(view, shadows.stage.uniforms["view_mat"])
        shadows.set_center(Vector3(0.25, 0, 0))
        np.testing.assert_array_equal(before, self.draw())
        shadows.set_center(Vector3(2.625, 0, 0))
        value = self.draw()[48, 32]
        self.assertGreater(value, 0)
        self.assertLess(value, 255)
        shadows.set_center(Vector3(4, 0, 0))
        self.assertTrue(np.all(self.draw() == 255))

    def test_fxaa_reload_hide_show_and_toggle(self):
        self.screen.set_post_processing(FXAA())
        direct = self.draw()
        for _ in range(2):
            shadows = self.enable()
            stage = shadows.stage
            self.scene.hide_stage("main")
            self.assertIn(stage.name, self.scene.renderer.hidden)
            self.scene.show_stage("main")
            active = self.draw()
            self.assertEqual(active[48, 32], 0)
            self.shader.reload()
            np.testing.assert_array_equal(self.draw(), active)
            self.caster.set_translation(Vector3(1, 0, 2))
            self.assertEqual(self.draw()[48, 64], 0)
            shadows.close()
            shadows.close()
            self.assertIsNone(self.screen.shadow_map)
            self.assertEqual(stage.target.texture.id, 0)
            self.assertFalse(self.scene.stages.dependencies_of("main"))
            np.testing.assert_array_equal(self.draw(), direct)
            self.caster.set_translation(Vector3(-1, 0, 2))

    def test_remove_either_stage_releases_the_map(self):
        shadows = self.enable()
        self.scene.remove_stage(shadows.stage.name)
        self.assertIsNone(shadows.stage)
        self.assertTrue(np.all(self.draw() == 255))
        other = self.enable()
        self.scene.remove_stage("main")
        self.assertIsNone(other.stage)
        self.assertEqual(len(self.scene.stages), 0)

    def test_validation_and_resource_failure_keep_direct_rendering(self):
        for args in (
            dict(distance=0),
            dict(direction=Vector3.zero()),
            dict(resolution=2),
            dict(bias=-1),
            dict(name="main"),
            dict(caster_tags=set()),
        ):
            with self.assertRaises(ValueError):
                self.enable(**args)
        with self.assertRaises(GraphicsCapabilityError):
            self.enable(resolution=2**30)
        texture = Texture2D.empty(64)
        failure = RuntimeError("simulated bind failure")
        with (
            patch.object(Texture2D, "empty", return_value=texture),
            patch.object(self.screen, "bind_texture", side_effect=failure),
            self.assertRaisesRegex(GraphicsCapabilityError, "bind failure"),
        ):
            self.enable()
        self.assertEqual(texture.id, 0)
        self.assertIsNone(self.screen.shadow_map)
        self.assertEqual(len(self.scene.stages), 1)
        self.assertTrue(np.all(self.draw() == 255))

    def test_overhead_sun_is_valid_and_cannot_replace_active_map(self):
        shadows = self.enable(direction=Vector3(0, -1, 0))
        view = shadows.stage.view.get_view_matrix().values
        self.assertAlmostEqual(np.linalg.det(view), 1.0)
        with self.assertRaises(ValueError):
            self.enable(name="another")
        self.assertIs(self.screen.shadow_map, shadows)
