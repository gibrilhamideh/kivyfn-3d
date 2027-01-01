"""Depth-resolved surface pass. Field and camera data stay stage-local."""

import numpy as np
from kivy.graphics import opengl as gl
from kivy.graphics.texture import Texture

from kivyfn.three.math.matrix import Matrix4

from .core import GL
from .screen_pass import draw_triple


class WaterPass:
    def __init__(self, ctx, effect):
        units = GL.get_int(gl.GL_MAX_TEXTURE_IMAGE_UNITS)
        if units < 4:
            raise RuntimeError("Water needs four texture units.")
        self.effect = effect
        self.ctx = ctx
        self.mirror = None
        body = effect.body
        size = body.columns, body.rows
        if max(size) > GL.get_int(gl.GL_MAX_TEXTURE_SIZE):
            raise RuntimeError("The water grid exceeds the texture limit.")
        self.field = Texture.create(size=size, colorfmt="rgba")
        self.field.wrap = "clamp_to_edge"
        self.field.mag_filter = self.field.min_filter = "linear"
        self._upload(self.field)
        self.field.add_reload_observer(self._upload)
        ctx["scene_depth"] = 1
        ctx["water_field"] = 2
        ctx["mirror_map"] = 3
        self.rain = None
        if units >= 5:
            side = effect.state.rain.size
            self.rain = Texture.create(size=(side, side), colorfmt="rgba")
            self.rain.mag_filter = self.rain.min_filter = "nearest"
        ctx["rain_cells"] = 2
        ctx["mirror_matrix"] = Matrix4.identity().to_uniform()
        spacing = body.spacing
        x, z = body.origin
        ctx["field_rect"] = (
            x - 0.5 * spacing, z - 0.5 * spacing,
            1 / (size[0] * spacing), 1 / (size[1] * spacing),
        )
        ctx["water_params"] = (
            float(body.level), float(body.speed_scale),
            float(effect.waves), float(effect.absorption),
        )
        ctx["foam_scale"] = float(effect.foam)
        refract = effect.refraction and effect.quality != "low"
        ctx["refraction"] = float(refract)

    def _upload(self, texture):
        data = self.effect.body.texture_pixels().tobytes()
        texture.blit_buffer(data, colorfmt="rgba", bufferfmt="ubyte")

    def prepare(self, view, aspect):
        ctx, state = self.ctx, self.effect.state
        vp = view.get_projection_matrix(aspect=aspect) @ view.get_view_matrix()
        inverse = np.linalg.inv(vp.values.astype(np.float64))
        ctx["clip_world"] = Matrix4(inverse).to_uniform()
        eye = view.get_camera_position()
        ctx["eye_pos"] = list(map(float, eye))
        ctx["perspective"] = float(view.projection == "perspective")
        ctx["water_time"] = float(state.time)
        ctx["sun_dir"] = list(map(float, state.sun))
        ctx["overcast"] = float(state.overcast)
        ctx["rings"] = state.ripples.uniforms()
        rain = state.rain
        self.wet = bool(self.rain is not None and rain.active_count)
        ctx["rain_cells"] = 4 if self.wet else 2
        if self.wet:
            x, z = rain.origin
            ctx["rain_rect"] = (float(x), float(z), 1.0 / rain.size)
        else:
            ctx["rain_rect"] = (0.0, 0.0, 0.0)
        sample = self.effect.body.sample(eye[0], eye[2])
        ctx["in_basin"] = float(sample is not None)
        mirror = state.reflection
        self.mirror = None
        if mirror is not None and mirror.stage is not None:
            values = mirror.receiver.uniforms
            ctx["mirror_matrix"] = values["kfn_reflection_matrix"]
            self.mirror = mirror.stage.target.texture
        ctx["has_mirror"] = float(self.mirror is not None)

    def draw(self, depth):
        GL.active_texture(3)
        previous = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
        try:
            mirror = self.mirror or self.field
            GL.bind_texture(GL.TEXTURE_2D, mirror.id)
            if self.wet:
                self._draw_rain(depth)
            else:
                draw_triple(self.ctx, depth, self.field.id)
        finally:
            GL.active_texture(3)
            GL.bind_texture(GL.TEXTURE_2D, previous)
            GL.active_texture(0)

    def _draw_rain(self, depth):
        GL.active_texture(4)
        previous = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
        try:
            data = self.effect.state.rain.texture_pixels().tobytes()
            self.rain.blit_buffer(data, colorfmt="rgba", bufferfmt="ubyte")
            GL.bind_texture(GL.TEXTURE_2D, self.rain.id)
            draw_triple(self.ctx, depth, self.field.id)
        finally:
            GL.active_texture(4)
            GL.bind_texture(GL.TEXTURE_2D, previous)
