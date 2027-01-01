"""Sampleable scene depth for a screen stage. Own only the GL texture."""

from kivy.graphics import opengl as gl
from kivy.graphics.context import get_context

from kivyfn.three.paths import THREE_SHADER_PATH

from .core import GL
from .screen_pass import AUX

_DEPTH_COMPONENT24 = 0x81A6


def resolve_source():
    path = THREE_SHADER_PATH / "post/ssao_resolve.frag"
    return path.read_text(encoding="utf-8")


def configure(ctx, effect):
    ctx["scene_depth"] = AUX
    settings = effect.radius, effect.intensity, effect.bias
    ctx["ao_settings"] = tuple(map(float, settings))


def projection(ctx, view, aspect):
    """Mirror View's symmetric projection in view-space scene units."""
    aspect = aspect if aspect > 0 else 1.0
    perspective = view.projection == "perspective"
    if perspective:
        y = view.tan_half_fov()
        x = y * aspect
    else:
        x = view.ortho_size / 2.0
        y = x / aspect
    ctx["ao_view"] = (float(view.near), float(view.far), x, y)
    ctx["ao_perspective"] = float(perspective)


class SceneDepth:
    """Attach a nearest-sampled depth buffer to the Kivy color FBO."""

    def __init__(self, scene, size):
        self.context = get_context()
        self.id = GL.gen_texture()
        if not self.id:
            raise RuntimeError("Cannot allocate scene depth.")
        try:
            GL.bind_texture(GL.TEXTURE_2D, self.id)
            nearest = GL.NEAREST
            GL.configure_texture_2d(min_filter=nearest, mag_filter=nearest)
            GL.tex_image_2d(
                target=GL.TEXTURE_2D,
                width=size[0],
                height=size[1],
                pixels=bytes(4 * size[0] * size[1]),
                internal_format=_DEPTH_COMPONENT24,
                format=gl.GL_DEPTH_COMPONENT,
                type=gl.GL_UNSIGNED_INT,
            )
            scene.bind()
            try:
                GL.attach_texture_2d(
                    attachment=GL.DEPTH_ATTACHMENT,
                    texture_target=GL.TEXTURE_2D,
                    id=self.id,
                )
                GL.require_framebuffer_complete()
                error = gl.glGetError()
                if error:
                    raise RuntimeError(f"Scene depth failed ({error:#x}).")
            finally:
                scene.release()
            self.context.add_reload_observer(self._lost, before=True)
        except Exception:
            GL.delete_texture(self.id)
            raise

    def _lost(self, *_):
        # The previous GL name may be reused in the new context.
        self.id = 0

    def close(self):
        self.context.remove_reload_observer(self._lost, before=True)
        if self.id:
            GL.delete_texture(self.id)
            self.id = 0
