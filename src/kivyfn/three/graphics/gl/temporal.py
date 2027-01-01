"""Stage-local reprojection, motion estimation and temporal color history."""

from __future__ import annotations

import numpy as np
from kivy.graphics import Fbo
from kivy.graphics import opengl as gl

from kivyfn.three.math.matrix import Matrix4
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.render.post_processing import TEMPORAL_EFFECTS, TAA

from .core import GL
from .screen_pass import draw_triple, screen_pass


def _radical(index, base):
    value, fraction = 0.0, 1.0
    while index:
        index, digit = divmod(index, base)
        fraction /= base
        value += fraction * digit
    return value


def _offsets(count):
    # Center the finite Halton cycle to avoid a persistent subpixel bias.
    xy = [(_radical(i, 2), _radical(i, 3)) for i in range(1, count + 1)]
    mx, my = np.mean(xy, axis=0).tolist()
    return [(x - mx, y - my) for x, y in xy]


def _pair(size, mode):
    buffers = [Fbo(size=size, noadd=True) for _ in range(2)]
    for fbo in buffers:
        fbo.texture.wrap = "clamp_to_edge"
        fbo.texture.min_filter = fbo.texture.mag_filter = mode
    return buffers


class TemporalFrames:
    """Keep two velocity maps, optionally two resolved TAA colors.

    History advances only after successful presentation. Buffers are never
    sampled by the pass that is writing to them.
    """

    def __init__(self, vertex, effects, passes):
        if GL.get_int(gl.GL_MAX_TEXTURE_IMAGE_UNITS) < 3:
            raise RuntimeError("Motion estimation needs three texture units.")
        self.taa = None
        self.copy = None
        self.shifts = ()
        self.blend = 0.0
        steps = 1
        for index, effect in enumerate(effects):
            if not isinstance(effect, TEMPORAL_EFFECTS):
                continue
            if effect.quality in ("high", "ultra"):
                steps = 2
            ctx = passes[index][0]
            ctx["motion_map"] = 1
            if isinstance(effect, TAA):
                self.blend = float(effect.blend)
                if self.blend:
                    self.shifts = _offsets(effect.phases)
                self.taa = ctx
                ctx["history_color"] = 2
                if index == len(effects) - 1:
                    path = THREE_SHADER_PATH / "post/present.frag"
                    source = path.read_text(encoding="utf-8")
                    self.copy = screen_pass(vertex, source)
            else:
                strength = float(effect.strength)
                ctx["blur_settings"] = (strength, float(effect.max_radius))
        path = THREE_SHADER_PATH / "post/velocity.frag"
        source = f"#define FLOW_STEPS {steps}\n" + path.read_text("utf-8")
        self.velocity, self.quad = screen_pass(vertex, source)
        self.velocity["scene_depth"] = 1
        self.velocity["previous_flow"] = 2

    def resize(self, scene, texel):
        self.flows = _pair(scene.size, "nearest")
        self.colors = _pair(scene.size, "linear") if self.taa else None
        self.quad.texture = scene.texture
        self.velocity["texel_size"] = texel
        self.texel = texel
        self.reset()

    def reset(self):
        self.previous = None
        self.pending = None
        self.frame = 0
        self.shift = (0.0, 0.0)

    def prepare(self, view, aspect, params):
        projection = view.get_projection_matrix(aspect=aspect)
        camera = view.get_view_matrix().values
        vp = projection.values.astype(np.float64) @ camera
        position = view.get_camera_position()
        spec = params, aspect
        if self.previous is not None:
            old_vp, old_camera, old_pos, old_spec = self.previous
            delta = sum((a - b) ** 2 for a, b in zip(position, old_pos))
            if (
                spec != old_spec
                or delta > 100.0
                or old_camera[2, :3] @ camera[2, :3] < 0.5
                or old_camera[1, :3] @ camera[1, :3] < 0.5
            ):
                self.reset()

        shift = (0.0, 0.0)
        transform = Matrix4.identity()
        if self.previous is not None:
            # Compute the product in double precision on the CPU. The
            # shader only needs one clip-to-clip matrix per screen pixel.
            try:
                transform = Matrix4(old_vp @ np.linalg.inv(vp))
            except np.linalg.LinAlgError:
                self.reset()
            if self.shifts and self.frame:
                shift = self.shifts[(self.frame - 1) % len(self.shifts)]

        self.pending = (vp, camera, position, spec), shift
        self.velocity["reprojection"] = transform.to_uniform()
        self.velocity["depth_params"] = params
        self.velocity["jitter"] = (*shift, *self.shift)
        self.velocity["ready"] = float(bool(self.frame))
        if self.taa is not None:
            weight = min(self.blend, self.frame / (self.frame + 1.0))
            self.taa["retention"] = weight
        if shift != (0.0, 0.0):
            p = projection.values
            for axis, offset in enumerate(shift):
                p[axis] += 2.0 * offset * self.texel[axis] * p[3]
            return projection.to_uniform()
        return None

    def motion(self, depth):
        target, prior = self.flows
        target.bind()
        try:
            draw_triple(self.velocity, depth.id, prior.texture.id)
        finally:
            target.release()

    def resolve(self):
        target, prior = self.colors
        target.bind()
        try:
            draw_triple(self.taa, self.flows[0].texture.id, prior.texture.id)
        finally:
            target.release()
        return target.texture

    def commit(self):
        if self.pending is None:
            return
        self.previous, self.shift = self.pending
        self.pending = None
        self.frame += 1
        self.flows.reverse()
        if self.colors:
            self.colors.reverse()
