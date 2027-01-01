"""Depth-tested billboards drawn after opaque geometry in the same target."""

from __future__ import annotations

from array import array
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
from kivy.graphics import Callback, Mesh, RenderContext
from kivy.graphics import opengl as gl
from kivy.graphics.context import get_context
from kivy.logger import Logger

from kivyfn.three.assets.bake import BATCH_LIMIT
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.instancing import get_instancing
from kivyfn.three.graphics.gl.setup import graphics_setup
from kivyfn.three.render.instanced import _upload

if TYPE_CHECKING:
    from kivyfn.three.assets.particles import ParticleEmitter3D
    from kivyfn.three.render.stage import RenderStage

_VERTEX = """
#ifdef GL_ES
precision mediump float;
#endif
varying vec2 coords;
varying vec4 tint;
#ifdef GL_ES
precision highp float;
#endif
attribute vec2 corner;
attribute vec4 center_size;
attribute float angle;
attribute vec4 particle_color;
uniform mat4 p_view;
uniform mat4 p_clip;
uniform vec3 p_streak;

vec3 streakOffset(vec3 center) {
    vec3 axis = (p_view * vec4(p_streak, 0.0)).xyz;
    vec3 eye = vec3(0.0, 0.0, 1.0);
    if (p_clip[3][3] == 0.0 && dot(center, center) > 0.0) {
        eye = normalize(-center);
    }
    vec3 side = cross(axis, eye);
    // An end-on streak has no preferred transverse direction.
    if (dot(side, side) <= 1e-8 * dot(axis, axis)) {
        return vec3(corner * center_size.w, 0.0);
    }
    side = normalize(side);
    vec3 cap = cross(eye, side);
    vec3 quad = side * corner.x + cap * corner.y;
    return axis * corner.y + center_size.w * quad;
}

void main() {
    vec4 center = p_view * vec4(center_size.xyz, 1.0);
    if (any(notEqual(p_streak, vec3(0.0)))) {
        center.xyz += 0.5 * streakOffset(center.xyz);
    } else {
        float c = cos(angle);
        float s = sin(angle);
        center.xy += mat2(c, s, -s, c) * corner * (0.5 * center_size.w);
    }
    gl_Position = p_clip * center;
    coords = 0.5 * corner + 0.5;
    tint = particle_color;
}
"""

_FRAGMENT = """
#ifdef GL_ES
precision mediump float;
#endif
uniform sampler2D p_texture;
uniform int p_textured;
varying vec2 coords;
varying vec4 tint;

void main() {
    if (p_textured != 0) {
        gl_FragColor = texture2D(p_texture, coords) * tint;
    } else {
        vec2 p = 2.0 * coords - 1.0;
        float a = 1.0 - smoothstep(0.0, 1.0, dot(p, p));
        gl_FragColor = vec4(tint.rgb, tint.a * a);
    }
}
"""

_CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)
_FORMAT = [
    (b"corner", 2, "float"),
    (b"center_size", 4, "float"),
    (b"angle", 1, "float"),
    (b"particle_color", 4, "float"),
]
_BATCH = BATCH_LIMIT // 6
_FACTORS = (
    gl.GL_BLEND_SRC_RGB,
    gl.GL_BLEND_DST_RGB,
    gl.GL_BLEND_SRC_ALPHA,
    gl.GL_BLEND_DST_ALPHA,
)
_FLAGS = (gl.GL_BLEND, gl.GL_CULL_FACE, gl.GL_DEPTH_TEST)


@contextmanager
def _state(texture, additive):
    program = GL.get_int(gl.GL_CURRENT_PROGRAM)
    flags = tuple(map(gl.glIsEnabled, _FLAGS))
    mask = gl.glGetBooleanv(gl.GL_DEPTH_WRITEMASK)[0]
    factors = tuple(map(GL.get_int, _FACTORS))
    rgb = GL.get_int(gl.GL_BLEND_EQUATION_RGB)
    alpha = GL.get_int(gl.GL_BLEND_EQUATION_ALPHA)
    active = GL.get_int(gl.GL_ACTIVE_TEXTURE)
    gl.glActiveTexture(gl.GL_TEXTURE0)
    default = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
    # Kivy Mesh owns unit zero. Borrow a separate unit for both paths.
    gl.glActiveTexture(gl.GL_TEXTURE1)
    previous = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
    try:
        if texture is not None:
            texture.bind()
        else:
            gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDepthMask(False)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendEquation(gl.GL_FUNC_ADD)
        if additive:
            gl.glBlendFuncSeparate(gl.GL_SRC_ALPHA, gl.GL_ONE, 0, gl.GL_ONE)
        else:
            inv = gl.GL_ONE_MINUS_SRC_ALPHA
            gl.glBlendFuncSeparate(gl.GL_SRC_ALPHA, inv, gl.GL_ONE, inv)
        yield
    finally:
        gl.glUseProgram(program)
        gl.glActiveTexture(gl.GL_TEXTURE1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, previous)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, default)
        gl.glActiveTexture(active)
        gl.glBlendEquationSeparate(rgb, alpha)
        gl.glBlendFuncSeparate(*factors)
        gl.glDepthMask(mask)
        for cap, enabled in zip(_FLAGS, flags):
            (gl.glEnable if enabled else gl.glDisable)(cap)


def _context(instruction):
    with graphics_setup("particle billboards"):
        ctx = RenderContext(vs=_VERTEX, fs=_FRAGMENT, noadd=True)
        if not ctx.shader.success:
            raise RuntimeError("Particle shader failed to link.")
        ctx["p_texture"] = 1
        ctx.add(instruction)
        return ctx


def _uniforms(ctx, uniforms, effect):
    ctx["p_view"] = uniforms["view_mat"]
    ctx["p_clip"] = uniforms["projection_mat"]
    ctx["p_textured"] = int(effect.texture is not None)
    ctx["p_streak"] = effect.streak


class _Stream:
    """One reusable VAO, unit quad and interleaved particle buffer."""

    def __init__(self):
        self.api = get_instancing()
        if self.api.capabilities.max_vertex_attribs < len(_FORMAT):
            raise RuntimeError("Not enough particle attributes.")
        self.ctx = _context(Callback(self._issue, noadd=True))
        self.vao = None
        self.names = ()
        self.capacity = 0
        self.rows = self.error = None

    def _configure(self):
        self.names = tuple(gl.glGenBuffers(2))
        if not all(self.names):
            raise RuntimeError("Could not allocate particle buffers.")
        program = GL.get_int(gl.GL_CURRENT_PROGRAM)
        target = gl.GL_ARRAY_BUFFER
        _upload(self.api, target, self.names[0], _CORNERS)
        offset = 0
        for i, (name, size, _) in enumerate(_FORMAT):
            slot = gl.glGetAttribLocation(program, name)
            if slot < 0:
                raise RuntimeError(f"Missing particle attribute {name!r}.")
            if i == 1:
                gl.glBindBuffer(target, self.names[1])
            gl.glEnableVertexAttribArray(slot)
            stride = 36 if i else 8
            gl.glVertexAttribPointer(
                slot, size, gl.GL_FLOAT, False, stride, offset
            )
            if i:
                self.vao.set_divisor(slot, 1)
                offset += size * 4

    def _issue(self, *_):
        # A Kivy callback must return normally even on allocation failure.
        try:
            configure = self.vao is None
            if configure:
                self.vao = self.api.create_vertex_array()
            with self.vao.bind():
                if configure:
                    self._configure()
                target = gl.GL_ARRAY_BUFFER
                data = self.rows
                if data.nbytes > self.capacity:
                    # Avoid allocating new GPU storage for every particle
                    # during a gradual ramp up to a steady emission count.
                    upload = data
                    if data.nbytes < 2 * self.capacity:
                        n = 2 * self.capacity // data.strides[0]
                        upload = np.zeros((n, 9), np.float32)
                        upload[: len(data)] = data
                    _upload(
                        self.api,
                        target,
                        self.names[1],
                        upload,
                        gl.GL_STREAM_DRAW,
                    )
                    self.capacity = upload.nbytes
                else:
                    gl.glBindBuffer(target, self.names[1])
                    gl.glBufferSubData(target, 0, data.nbytes, data.tobytes())
                self.vao.draw_arrays(gl.GL_TRIANGLE_FAN, 0, 4, len(data))
        except Exception as error:
            self.error = error

    def draw(self, rows, uniforms, effect):
        _uniforms(self.ctx, uniforms, effect)
        self.rows = rows
        try:
            self.ctx.draw()
        finally:
            self.rows = None
        if self.error is not None:
            raise self.error

    def close(self):
        self.ctx.clear()
        if self.vao is not None:
            self.vao.close()
        if self.names and self.api.is_current():
            gl.glDeleteBuffers(2, array("I", self.names).tobytes())


class _Batches:
    """Portable path using a bounded workspace and Kivy-owned buffers."""

    def __init__(self):
        self.mesh = Mesh(fmt=_FORMAT, mode="triangles", noadd=True)
        self.ctx = _context(self.mesh)
        self.points = np.empty((0, 4, 11), np.float32)
        self.indices = np.empty(0, np.uint16)

    def draw(self, rows, uniforms, effect):
        _uniforms(self.ctx, uniforms, effect)
        if len(self.points) < min(_BATCH, len(rows)):
            n = min(_BATCH, max(len(rows), 2 * len(self.points)))
            self.points = np.empty((n, 4, 11), np.float32)
            self.points[:, :, :2] = _CORNERS
            starts = np.arange(n, dtype=np.uint16)[:, None] * 4
            pattern = np.array([0, 1, 2, 0, 2, 3], np.uint16)
            self.indices = (starts + pattern).ravel()

        array_id = GL.get_int(gl.GL_ARRAY_BUFFER_BINDING)
        index_id = GL.get_int(gl.GL_ELEMENT_ARRAY_BUFFER_BINDING)
        try:
            for start in range(0, len(rows), _BATCH):
                batch = rows[start : start + _BATCH]
                vertices = self.points[: len(batch)]
                vertices[:, :, 2:] = batch[:, None, :]
                self.mesh.vertices = vertices.ravel()
                self.mesh.indices = self.indices[: 6 * len(batch)]
                self.ctx.draw()
        finally:
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, array_id)
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, index_id)
        return (len(rows) + _BATCH - 1) // _BATCH


class ParticleDraw:
    """Per-stage scratch storage and GL resources shared by all emitters."""

    def __init__(self, stage: RenderStage):
        self.stage = stage
        self.instanced = False
        self.error = None
        self._stream = self._batches = None
        self._fallback = False
        self._sorted = np.empty((0, 9), np.float32)
        self._context = get_context()
        self._context.add_reload_observer(self._reload, before=True)

    def _reload(self, *_):
        # Numeric names from the old context must never be deleted in a
        # replacement context. Kivy manages its own Mesh and RenderContext.
        if self._stream is not None:
            self._stream.ctx.clear()
            self._stream = None
        self._fallback = False
        self.error = None

    @property
    def buffer_bytes(self) -> int:
        size = self._sorted.nbytes
        if self._batches is not None:
            size += self._batches.points.nbytes + self._batches.indices.nbytes
        return size

    @property
    def gpu_bytes(self) -> int:
        if self._stream is None:
            return 0
        return _CORNERS.nbytes + self._stream.capacity

    def _order(self, rows, view):
        if len(rows) > len(self._sorted):
            n = max(len(rows), 2 * len(self._sorted))
            self._sorted = np.empty((n, 9), np.float32)
        # In view space the camera looks down -Z. The translation is
        # common to all rows, so only the third matrix row is needed.
        axis = np.array([view[2], view[6], view[10]], np.float32)
        depth = np.einsum("ij,j->i", rows[:, :3], axis)
        indices = np.argsort(depth, kind="stable")
        ordered = self._sorted[: len(rows)]
        np.take(rows, indices, axis=0, out=ordered, mode="clip")
        return ordered

    def draw(self, emitter: ParticleEmitter3D) -> int:
        """Return submitted draws. A failed emitter cannot abort the stage."""
        self.instanced = False
        try:
            rows = emitter.render_data()
            if not len(rows):
                self.error = None
                return 0
            uniforms = self.stage.uniforms
            effect = emitter.effect
            additive = effect.blend_mode == "additive"
            if not additive and len(rows) > 1:
                rows = self._order(rows, uniforms["view_mat"])
            with _state(effect.texture, additive):
                if emitter.instancing and not self._fallback:
                    try:
                        if self._stream is None:
                            self._stream = _Stream()
                        self._stream.draw(rows, uniforms, effect)
                        self.instanced = True
                    except Exception as error:
                        self._fallback = True
                        if self._stream is not None:
                            self._stream.close()
                            self._stream = None
                        Logger.warning(f"Particles: Using batches. {error}")
                if self.instanced:
                    calls = 1
                else:
                    if self._batches is None:
                        self._batches = _Batches()
                    calls = self._batches.draw(rows, uniforms, effect)
            self.error = None
            return calls
        except Exception as error:
            if self.error is None or str(self.error) != str(error):
                Logger.warning(f"Particles: Cannot draw emitter. {error}")
            self.error = error
            return 0

    def close(self) -> None:
        if self.stage is None:
            return
        self._context.remove_reload_observer(self._reload, before=True)
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        self._batches = None
        self._sorted = np.empty((0, 9), np.float32)
        self.stage = self.error = None
