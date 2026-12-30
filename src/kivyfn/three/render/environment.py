"""A single screen stage's environment texture and context lifecycle."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kivy.graphics import opengl as gl
from kivy.graphics.context import get_context
from kivy.logger import Logger
from kivyfn.three.assets.environment import EnvironmentMap
from kivyfn.three.graphics.capabilities import GraphicsCapabilityError
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.setup import graphics_setup
from kivyfn.three.graphics.gl.texture import Texture2D

if TYPE_CHECKING:
    from .stage import RenderStage


_FEATURE = "environment lighting"


def _upload(environment: EnvironmentMap) -> Texture2D:
    if max(environment._atlas_size) > GL.get_int(gl.GL_MAX_TEXTURE_SIZE):
        raise RuntimeError("The environment atlas exceeds the texture limit.")
    texture = Texture2D.from_pixels(
        pixels=environment._pixels, size=environment._atlas_size
    )
    error = gl.glGetError()
    if error or not texture.id:
        texture.delete()
        raise RuntimeError(f"Lighting texture upload failed (GL {error:#x}).")
    return texture


class EnvironmentBinding:
    def __init__(self, stage: RenderStage, environment: EnvironmentMap):
        self.stage = stage
        self.environment = environment
        self.context = get_context()
        with graphics_setup(_FEATURE):
            limit = GL.get_int(gl.GL_MAX_TEXTURE_IMAGE_UNITS)
            used = stage.used_texture_slots()
            slot = next((i for i in range(1, limit) if i not in used), None)
            if slot is None:
                raise RuntimeError("No texture unit available for lighting.")
            texture = _upload(environment)
            try:
                self.binding = stage.bind_texture(
                    uniform="kfn_environment", texture=texture, slot=slot
                )
            except Exception:
                texture.delete()
                raise
            stage.target.environment_slot = slot
            try:
                self.sync()
                stage._set_fragment_source(stage._fragment_source)
                self.context.add_reload_observer(self._reload)
            except Exception:
                self._release()
                stage._set_fragment_source(stage._fragment_source)
                raise

    def replace(self, environment: EnvironmentMap):
        with graphics_setup(_FEATURE):
            texture = _upload(environment)
            previous = self.binding.texture
            self.binding.texture = texture
            self.environment = environment
            self.sync()
            previous.delete()

    def sync(self):
        width = float(self.environment.resolution)
        w, h = self.environment._atlas_size
        layout = [width, width / 2, 1.0 / w, 1.0 / h]
        self.stage.apply_uniform("kfn_env_size", layout)
        self.sync_lighting()

    def sync_lighting(self):
        rotation = (self.stage.environment_rotation % 360) / 360
        scale = self.stage.environment_intensity * self.environment._peak
        self.stage.apply_uniform("kfn_env_params", [rotation, scale])

    def _reload(self, *_):
        # Never delete the lost texture's name in the replacement context.
        self.binding.texture._id = 0
        try:
            with graphics_setup(_FEATURE):
                limit = GL.get_int(gl.GL_MAX_TEXTURE_IMAGE_UNITS)
                if self.binding.slot >= limit:
                    raise RuntimeError("The lighting slot is unavailable.")
                self.binding.texture = _upload(self.environment)
                self.sync()
        except GraphicsCapabilityError as error:
            self.stage.set_environment(None)
            Logger.warning(f"KivyFN: {error} Reverted to ambient lighting.")

    def _release(self):
        self.stage.target.environment_slot = None
        self.stage.unbind_texture(self.binding)
        self.binding.texture.delete()

    def close(self, *, deleting=False):
        self.context.remove_reload_observer(self._reload)
        self._release()
        if not deleting:
            stage = self.stage
            with graphics_setup(_FEATURE):
                stage._set_fragment_source(stage._fragment_source)
