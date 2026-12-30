"""Capture one screen stage and run ordered, full-resolution Kivy passes."""

from __future__ import annotations

from kivy.graphics import Fbo, Rectangle, RenderContext
from kivy.graphics import opengl as gl
from kivy.graphics.opengl_utils import gl_get_version

from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.render.post_processing import PostProcessEffect
from kivyfn.three.views.viewport import Viewport

from .core import GL
from .setup import graphics_setup

_BLEND = (
    gl.GL_BLEND_SRC_RGB,
    gl.GL_BLEND_DST_RGB,
    gl.GL_BLEND_SRC_ALPHA,
    gl.GL_BLEND_DST_ALPHA,
)
_CLIP = (gl.GL_SCISSOR_TEST, gl.GL_STENCIL_TEST)


class PostProcessChain:
    """Keep the stage's original shader and object bindings intact."""

    def __init__(
        self, effects: tuple[PostProcessEffect, ...], size: tuple[int, int]
    ) -> None:
        self.effects = effects
        path = THREE_SHADER_PATH / "post/screen.vert"
        vertex = path.read_text(encoding="utf-8")
        self.passes = []
        with graphics_setup("post-processing"):
            for effect in effects:
                ctx = RenderContext(
                    vs=vertex, fs=effect.fragment_source, noadd=True
                )
                if not ctx.shader.success:
                    raise RuntimeError("Cannot link the post-process shader.")
                quad = Rectangle(pos=(-1, -1), size=(2, 2), noadd=True)
                ctx.add(quad)
                self.passes.append((ctx, quad))
        self.resize(size)

    def resize(self, size: tuple[int, int]) -> None:
        # One depth-backed scene buffer. Longer chains alternate between
        # two textures, with the last filter writing straight to the screen.
        limit = min(
            GL.get_int(gl.GL_MAX_TEXTURE_SIZE),
            GL.get_int(gl.GL_MAX_RENDERBUFFER_SIZE),
        )
        with graphics_setup("post-processing"):
            if min(size) < 1 or max(size) > limit:
                raise ValueError(f"Invalid target {size}, max {limit}.")
            # Kivy uses 16-bit depth alone. Request packed 24/8 where
            # core support avoids losing precision on distant surfaces.
            packed = gl_get_version() >= (3, 0)
            scene = Fbo(
                size=size,
                with_depthbuffer=True,
                with_stencilbuffer=packed,
                noadd=True,
            )
            targets = [scene]
            if len(self.passes) > 1:
                targets.append(Fbo(size=size, noadd=True))

            for index, (ctx, quad) in enumerate(self.passes):
                quad.texture = targets[index % 2].texture
                ctx["texel_size"] = (1.0 / size[0], 1.0 / size[1])
        self.targets = targets
        self.size = size

    def capture(self) -> None:
        # Window clipping belongs on the final composite. A screen-space
        # scissor here would also clip the clear in the local framebuffer.
        self.clip = [cap for cap in _CLIP if gl.glIsEnabled(cap)]
        for cap in self.clip:
            gl.glDisable(cap)
        self.blend = bool(gl.glIsEnabled(gl.GL_BLEND))
        self.factors = tuple(map(GL.get_int, _BLEND))
        if self.blend:
            gl.glBlendFuncSeparate(
                gl.GL_SRC_ALPHA,
                gl.GL_ONE_MINUS_SRC_ALPHA,
                gl.GL_ONE,
                gl.GL_ONE_MINUS_SRC_ALPHA,
            )
        target = self.targets[0]
        target.bind()
        color = gl.glGetFloatv(gl.GL_COLOR_CLEAR_VALUE)
        target.clear_buffer()
        gl.glClearColor(*color)

    def present(self, viewport: Viewport) -> None:
        self.targets[0].release()
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_BLEND)
        active = GL.get_int(gl.GL_ACTIVE_TEXTURE)
        if active != gl.GL_TEXTURE0:
            gl.glActiveTexture(gl.GL_TEXTURE0)
        texture = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
        cull = gl.glIsEnabled(gl.GL_CULL_FACE)
        if cull:
            gl.glDisable(gl.GL_CULL_FACE)
        try:
            for index in range(len(self.passes) - 1):
                target = self.targets[(index + 1) % 2]
                target.bind()
                try:
                    self.passes[index][0].draw()
                finally:
                    target.release()

            for cap in self.clip:
                gl.glEnable(cap)
            # Keep the previous background wherever the stage drew nothing.
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA)
            viewport.apply()
            try:
                self.passes[-1][0].draw()
            finally:
                viewport.restore()
        finally:
            gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
            if active != gl.GL_TEXTURE0:
                gl.glActiveTexture(active)
            if cull:
                gl.glEnable(gl.GL_CULL_FACE)
            gl.glBlendFuncSeparate(*self.factors)
            if self.blend:
                gl.glEnable(gl.GL_BLEND)
            else:
                gl.glDisable(gl.GL_BLEND)
            for cap in self.clip:
                gl.glEnable(cap)
