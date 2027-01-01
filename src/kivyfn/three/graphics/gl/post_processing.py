"""Capture one screen stage and run ordered Kivy color filters."""

from __future__ import annotations

from kivy.graphics import Fbo
from kivy.graphics import opengl as gl
from kivy.graphics.opengl_utils import gl_get_version

from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.render.post_processing import (
    DEPTH_EFFECTS,
    SSAO,
    TAA,
    TEMPORAL_EFFECTS,
    Bloom,
    DepthOfField,
    MotionBlur,
    PostProcessEffect,
    WaterSurface,
)
from kivyfn.three.views.viewport import Viewport

from . import ssao
from .bloom import BloomPyramid
from .core import GL
from .screen_pass import AUX, draw_pair, screen_pass
from .setup import graphics_setup
from .temporal import TemporalFrames
from .water import WaterPass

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
        self.ao = isinstance(effects[0], SSAO)
        self.bloom = None
        self.bloom_index = None
        self.sample_depth = any(isinstance(e, DEPTH_EFFECTS) for e in effects)
        self.temporal = None
        self.focus = None
        self.dof = None
        self.water = None
        self.depth = None
        self.estimate = None
        self.mask = None
        path = THREE_SHADER_PATH / "post/screen.vert"
        vertex = path.read_text(encoding="utf-8")
        self.passes = []
        with graphics_setup("post-processing"):
            if self.sample_depth and gl_get_version() < (3, 0):
                name = "SSAO" if self.ao else "Sampled depth"
                raise RuntimeError(f"{name} requires OpenGL 3 or GLES 3.")
            units = GL.get_int(gl.GL_MAX_TEXTURE_IMAGE_UNITS)
            if self.sample_depth and units < 2:
                raise RuntimeError("Sampled depth needs two texture units.")
            for index, effect in enumerate(effects):
                ctx, quad = screen_pass(vertex, effect.fragment_source)
                if isinstance(effect, SSAO):
                    ssao.configure(ctx, effect)
                    if effect.passes == 2:
                        # Raw depth bypasses the FBO texture assignment.
                        # Match its bottom-left origin on this quad too.
                        quad.tex_coords = (0, 0, 1, 0, 1, 1, 0, 1)
                        self.estimate = ctx
                        fragment = ssao.resolve_source()
                        ctx, quad = screen_pass(vertex, fragment)
                        ctx["ao_mask"] = AUX
                elif isinstance(effect, WaterSurface):
                    self.water = WaterPass(ctx, effect)
                elif isinstance(effect, DepthOfField):
                    ctx["scene_depth"] = AUX
                    self.dof = ctx, effect
                elif isinstance(effect, Bloom):
                    self.bloom_index = index
                    self.bloom = BloomPyramid(vertex, effect, ctx)
                self.passes.append((ctx, quad))
        if any(isinstance(e, TEMPORAL_EFFECTS) for e in effects):
            with graphics_setup("Temporal effects"):
                self.temporal = TemporalFrames(vertex, effects, self.passes)
        self.resize(size)

    def resize(self, size: tuple[int, int]) -> None:
        # Never sample a depth texture attached to the draw framebuffer.
        # A TAA resolve writes into its own history instead of a scratch FBO.
        limit = min(
            GL.get_int(gl.GL_MAX_TEXTURE_SIZE),
            GL.get_int(gl.GL_MAX_RENDERBUFFER_SIZE),
        )
        with graphics_setup("post-processing"):
            if min(size) < 1 or max(size) > limit:
                raise ValueError(f"Invalid target {size}, max {limit}.")
            # Kivy uses 16-bit depth alone. Request packed 24/8 where
            # core support avoids losing precision on distant surfaces.
            packed = not self.sample_depth and gl_get_version() >= (3, 0)
            scene = Fbo(
                size=size,
                with_depthbuffer=not self.sample_depth,
                with_stencilbuffer=packed,
                noadd=True,
            )
            targets = [scene]
            outputs = []
            source = scene
            for i, effect in enumerate(self.effects):
                self.passes[i][1].texture = source.texture
                if i == len(self.effects) - 1 or isinstance(effect, TAA):
                    outputs.append(None)
                    continue
                # Keep scene depth separate while DoF may still sample it.
                start = 1 if self.dof or self.water else 0
                slot = start
                if len(targets) > start and source is targets[start]:
                    slot += 1
                if slot == len(targets):
                    targets.append(Fbo(size=size, noadd=True))
                source = targets[slot]
                outputs.append(source)

            texel = (1.0 / size[0], 1.0 / size[1])
            mask = None
            if self.estimate is not None:
                mask = Fbo(size=size, noadd=True)
                mask.texture.mag_filter = "nearest"
                mask.texture.min_filter = "nearest"
                self.estimate["texel_size"] = texel
            for ctx, _ in self.passes:
                ctx["texel_size"] = texel
        if self.temporal:
            with graphics_setup("Temporal effects"):
                self.temporal.resize(scene, texel)
        if self.bloom is not None:
            with graphics_setup("Bloom"):
                i = self.bloom_index
                source = outputs[i - 1] if i else None
                self.bloom.resize(source or scene)
        if self.sample_depth:
            with graphics_setup("SSAO" if self.ao else "Scene depth"):
                depth = ssao.SceneDepth(scene, size)
        else:
            depth = None
        if self.depth is not None:
            self.depth.close()
        self.mask = mask
        self.depth = depth
        self.outputs = outputs
        self.targets = targets
        self.size = size

    def close(self):
        self.water = None
        self.mask = None
        self.temporal = None
        self.bloom = None
        if self.depth is not None:
            self.depth.close()
            self.depth = None

    def needs_resize(self, size):
        return size != self.size or (self.sample_depth and not self.depth.id)

    def _prepare(self, view, aspect):
        if self.ao:
            ctx = self.estimate or self.passes[0][0]
            ssao.projection(ctx, view, aspect)
        perspective = float(view.projection == "perspective")
        params = float(view.near), float(view.far), perspective
        if self.dof:
            ctx, effect = self.dof
            distance = self.focus or float(effect.focus_distance)
            ctx["depth_params"] = params
            width = float(effect.focus_range)
            ctx["dof_settings"] = (distance, width, float(effect.radius))
        if self.water:
            self.water.prepare(view, aspect)
        if self.temporal:
            return self.temporal.prepare(view, aspect, params)
        return None

    def capture(self, view, aspect):
        jittered = None
        if self.sample_depth:
            # Changing uniforms can bind another shader inside a Kivy draw.
            program = GL.get_int(gl.GL_CURRENT_PROGRAM)
            try:
                jittered = self._prepare(view, aspect)
            finally:
                gl.glUseProgram(program)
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
        if self.sample_depth:
            # Kivy owns a color-only FBO here. Its clear omits our depth.
            self.depth_mask = gl.glGetBooleanv(gl.GL_DEPTH_WRITEMASK)[0]
            gl.glDepthMask(True)
            gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
        target.clear_buffer()
        gl.glClearColor(*color)
        return jittered

    def _draw(self, index):
        ctx = self.passes[index][0]
        if self.ao and index == 0:
            source = self.mask.texture if self.mask is not None else self.depth
            draw_pair(ctx, source.id)
        elif index == self.bloom_index:
            draw_pair(ctx, self.bloom.texture.id)
        elif isinstance(self.effects[index], WaterSurface):
            self.water.draw(self.depth.id)
        elif isinstance(self.effects[index], DepthOfField):
            draw_pair(ctx, self.depth.id)
        elif isinstance(self.effects[index], MotionBlur):
            draw_pair(ctx, self.temporal.flows[0].texture.id)
        elif isinstance(self.effects[index], TAA):
            self.temporal.copy[0].draw()
        else:
            ctx.draw()

    def present(self, viewport: Viewport) -> None:
        self.targets[0].release()
        if self.sample_depth:
            gl.glDepthMask(self.depth_mask)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_BLEND)
        active = GL.get_int(gl.GL_ACTIVE_TEXTURE)
        if active != gl.GL_TEXTURE0:
            gl.glActiveTexture(gl.GL_TEXTURE0)
        saved_texture = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
        cull = gl.glIsEnabled(gl.GL_CULL_FACE)
        if cull:
            gl.glDisable(gl.GL_CULL_FACE)
        try:
            if self.temporal:
                self.temporal.motion(self.depth)
            # Write only occlusion and depth edges into the temporary
            # mask. The resolve needs the original, unfiltered scene RGB.
            if self.mask is not None:
                self.mask.bind()
                try:
                    draw_pair(self.estimate, self.depth.id)
                finally:
                    self.mask.release()

            for index in range(len(self.passes)):
                # Run the pyramid after preceding filters and before the
                # final viewport, blending and canvas clip are restored.
                if isinstance(self.effects[index], TAA):
                    texture = self.temporal.resolve()
                    if self.temporal.copy:
                        self.temporal.copy[1].texture = texture
                        break
                    self.passes[index + 1][1].texture = texture
                    if index + 1 == self.bloom_index:
                        self.bloom.filters[0][1].texture = texture
                    continue
                if index == self.bloom_index:
                    self.bloom.draw()
                target = self.outputs[index]
                if target is None:
                    break
                target.bind()
                try:
                    self._draw(index)
                finally:
                    target.release()

            for cap in self.clip:
                gl.glEnable(cap)
            # Keep the previous background wherever the stage drew nothing.
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA)
            viewport.apply()
            try:
                self._draw(len(self.passes) - 1)
                if self.temporal:
                    self.temporal.commit()
            finally:
                viewport.restore()
        finally:
            gl.glBindTexture(gl.GL_TEXTURE_2D, saved_texture)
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
