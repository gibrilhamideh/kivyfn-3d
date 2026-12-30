"""Check depth map rendering under the inherited state of a Kivy canvas."""

import unittest

from kivy.graphics import Callback, Fbo
from kivy.graphics import opengl as gl
from kivy.lang import Builder

from kivyfn.three import FXAA, DirectionalShadowMap, Shader
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Cube
from test_directional_shadows import Receiver


FLAGS = (
    gl.GL_SCISSOR_TEST,
    gl.GL_STENCIL_TEST,
    gl.GL_CULL_FACE,
    gl.GL_POLYGON_OFFSET_FILL,
    gl.GL_BLEND,
    gl.GL_DITHER,
    gl.GL_SAMPLE_ALPHA_TO_COVERAGE,
    gl.GL_SAMPLE_COVERAGE,
)


def toggle(cap, enabled):
    if enabled:
        gl.glEnable(cap)
    else:
        gl.glDisable(cap)


def state():
    return (
        tuple(gl.glIsEnabled(cap) for cap in FLAGS),
        gl.glIsEnabled(gl.GL_DEPTH_TEST),
        gl.glGetIntegerv(gl.GL_DEPTH_FUNC)[0],
        gl.glGetBooleanv(gl.GL_DEPTH_WRITEMASK)[0],
        gl.glGetBooleanv(gl.GL_COLOR_WRITEMASK),
        gl.glGetFloatv(gl.GL_COLOR_CLEAR_VALUE),
    )


class ShadowStateTests(unittest.TestCase):
    def test_receiver_restores_the_borrowed_texture_unit(self):
        bootstrap()
        scene = Builder.load_string("Scene:")
        scene.size = 32, 32
        shader = Receiver("receiver")
        self.addCleanup(shader.destroy)
        screen = scene.create_screen_stage(
            "main", shader, tags={"ground"}, use_textures=False
        )
        self.addCleanup(scene.remove_stage, "main")
        scene.root.add_child(Cube(tags={"ground", "shadow_caster"}))
        scene.renderer.flush()
        self.addCleanup(scene.renderer.flush)
        self.addCleanup(scene.root.clear_children)
        outer = Fbo(size=(32, 32), with_depthbuffer=True)
        outer.add(scene.canvas)
        self.addCleanup(outer.remove, scene.canvas)

        active = GL.get_int(gl.GL_ACTIVE_TEXTURE)
        unpack = GL.get_int(gl.GL_UNPACK_ALIGNMENT)
        self.addCleanup(gl.glActiveTexture, active)
        self.addCleanup(gl.glPixelStorei, gl.GL_UNPACK_ALIGNMENT, unpack)
        slot = GL.get_int(gl.GL_MAX_TEXTURE_IMAGE_UNITS) - 1
        GL.active_texture(slot)
        previous = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
        self.addCleanup(gl.glBindTexture, gl.GL_TEXTURE_2D, previous)
        self.addCleanup(GL.active_texture, slot)
        sentinel = Texture2D.empty(8)
        self.addCleanup(sentinel.delete)
        sentinel.bind_to(slot)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)

        def check():
            unit = GL.get_int(gl.GL_ACTIVE_TEXTURE)
            self.assertEqual(unit, gl.GL_TEXTURE0 + slot)
            self.assertEqual(GL.get_int(gl.GL_TEXTURE_BINDING_2D), sentinel.id)
            self.assertEqual(GL.get_int(gl.GL_UNPACK_ALIGNMENT), 1)
            self.assertEqual(gl.glGetError(), 0)

        shadow = DirectionalShadowMap(
            scene, screen, direction=Vector3(0, 0, -1), resolution=32
        )
        self.assertEqual(screen.target.shadow_slot, slot)
        check()
        for effects in ((), (FXAA(),)):
            screen.set_post_processing(*effects)
            outer.ask_update()
            outer.draw()
            check()
        shadow.close()
        self.assertIsNone(screen.target.shadow_slot)
        check()

    def test_clipped_canvas_preserves_masks_and_clears_the_whole_map(self):
        bootstrap()
        scene = Builder.load_string("Scene:")
        path = THREE_SHADER_PATH / "passes/depth"
        shader = Shader("depth", path)
        self.addCleanup(shader.destroy)
        stage = scene.create_texture_2d_stage(
            "light", shader, "shadow_map", size=16
        )
        target = stage.target
        self.addCleanup(target.texture.delete)
        self.addCleanup(scene.remove_stage, "light")
        self.assertFalse(target.shadow_pass)
        target.shadow_pass = True
        snapshots = []

        def capture(_):
            snapshots.append(state())

        def draw(instruction):
            capture(instruction)
            # An instruction can also change a previously disabled flag.
            gl.glEnable(gl.GL_BLEND)
            gl.glDisable(gl.GL_DEPTH_TEST)

        outer = Fbo(size=(32, 32), with_depthbuffer=True)
        outer.add(Callback(capture))
        outer.add(scene.canvas)
        self.addCleanup(outer.remove, scene.canvas)
        stage.add(Callback(draw))
        outer.add(Callback(capture))

        flags, depth, func, write, mask, color = state()
        self.addCleanup(gl.glClearColor, *color)
        self.addCleanup(gl.glColorMask, *mask)
        self.addCleanup(gl.glDepthMask, write)
        self.addCleanup(gl.glDepthFunc, func)
        self.addCleanup(toggle, gl.GL_DEPTH_TEST, depth)
        for cap, enabled in zip(FLAGS, flags):
            self.addCleanup(toggle, cap, enabled)
        box = gl.glGetIntegerv(gl.GL_SCISSOR_BOX)
        self.addCleanup(gl.glScissor, *box)
        gl.glScissor(0, 0, 1, 1)
        gl.glDepthFunc(gl.GL_GREATER)
        gl.glDepthMask(False)
        gl.glColorMask(False, True, False, False)
        gl.glClearColor(0.25, 0.5, 0.75, 0.0)

        for enabled in (True, False):
            for cap in FLAGS:
                toggle(cap, enabled)
            toggle(gl.GL_DEPTH_TEST, not enabled)
            target.clear_color = (1.0, float(enabled), 1.0, 1.0)
            snapshots.clear()
            outer.ask_update()
            outer.draw()
            before, inside, after = snapshots
            self.assertEqual(before, after)
            self.assertEqual(inside[0], (False,) * len(FLAGS))
            self.assertEqual(inside[1:4], (True, gl.GL_LESS, True))
            self.assertEqual(inside[4], [1, 1, 1, 1])
            self.assertEqual(inside[5], list(target.clear_color))
            pixel = bytes((255, 255 if enabled else 0, 255, 255))
            self.assertEqual(target.read_pixels(), pixel * 16 * 16)
            self.assertEqual(gl.glGetError(), 0)
