"""Stage-local highlight pyramid. Only the composite runs at full size."""

from kivy.graphics import Fbo
from kivy.graphics import opengl as gl

from .core import GL
from .screen_pass import AUX, draw_pair, screen_pass


def _target(size):
    target = Fbo(size=size, noadd=True)
    target.texture.wrap = "clamp_to_edge"
    target.texture.min_filter = target.texture.mag_filter = "linear"
    return target


class BloomPyramid:
    """Downsample highlights and combine adjacent scales without feedback."""

    def __init__(self, vertex, effect, composite):
        if GL.get_int(gl.GL_MAX_TEXTURE_IMAGE_UNITS) <= AUX:
            raise RuntimeError("Bloom needs two fragment texture units.")
        self.effect = effect
        self.composite = composite
        composite["glow"] = AUX
        composite["intensity"] = float(effect.intensity)
        self.filters = []
        self.steps = []
        for index in range(effect.passes - 1):
            if index == 0:
                mode = "EXTRACT"
            elif index < effect.levels:
                mode = "DOWN"
            else:
                mode = "UP"
            source = f"#define BLOOM_{mode}\n" + effect.fragment_source
            ctx, quad = screen_pass(vertex, source)
            if index == 0:
                ctx["threshold"] = float(effect.threshold)
            elif index >= effect.levels:
                ctx["finer"] = AUX
                ctx["spread"] = 0.68 ** (1.0 / float(effect.radius))
            self.filters.append((ctx, quad))

    def resize(self, scene):
        source = scene
        levels = []
        steps = []
        for index, (ctx, quad) in enumerate(self.filters):
            w, h = source.size
            ctx["texel_size"] = (1.0 / w, 1.0 / h)
            quad.texture = source.texture
            if index < self.effect.levels:
                finer = None
                size = ((w + 1) // 2, (h + 1) // 2)
                target = _target(size)
                if index + 1 < self.effect.levels:
                    levels.append(target)
            else:
                finer = levels.pop()
                target = _target(finer.size)
            steps.append((ctx, target, finer))
            source = target

        w, h = source.size
        step = 0.5 * float(self.effect.radius)
        self.composite["bloom_step"] = (step / w, step / h)
        self.texture = source.texture
        self.steps = steps

    def draw(self):
        for ctx, target, finer in self.steps:
            target.bind()
            try:
                if finer is None:
                    ctx.draw()
                else:
                    draw_pair(ctx, finer.texture.id)
            finally:
                target.release()
