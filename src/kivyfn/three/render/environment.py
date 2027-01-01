"""Stage-local bindings for the sky and baked diffuse lighting."""

from __future__ import annotations

from typing import TYPE_CHECKING, Generic, TypeVar

from kivy.graphics import opengl as gl
from kivy.graphics.context import get_context
from kivy.logger import Logger
from kivyfn.three.assets.environment import EnvironmentMap
from kivyfn.three.assets.irradiance import IrradianceVolume
from kivyfn.three.graphics.capabilities import GraphicsCapabilityError
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.setup import graphics_setup
from kivyfn.three.graphics.gl.texture import Texture2D

if TYPE_CHECKING:
    from .stage import RenderStage


_Atlas = TypeVar("_Atlas", EnvironmentMap, IrradianceVolume)


def _upload(asset: _Atlas) -> Texture2D:
    if max(asset._atlas_size) > GL.get_int(gl.GL_MAX_TEXTURE_SIZE):
        raise RuntimeError("The lighting atlas exceeds the texture limit.")
    texture = Texture2D.from_pixels(
        pixels=asset._pixels, size=asset._atlas_size
    )
    error = gl.glGetError()
    if error or not texture.id:
        texture.delete()
        raise RuntimeError(f"Lighting texture upload failed (GL {error:#x}).")
    return texture


class _AtlasBinding(Generic[_Atlas]):
    feature: str
    sampler: str

    def __init__(self, stage: RenderStage, asset: _Atlas):
        self.stage = stage
        self.asset = asset
        self.context = get_context()
        with graphics_setup(self.feature):
            limit = GL.get_int(gl.GL_MAX_TEXTURE_IMAGE_UNITS)
            used = stage.used_texture_slots()
            slot = next((i for i in range(1, limit) if i not in used), None)
            if slot is None:
                raise RuntimeError("No texture unit available for lighting.")
            texture = _upload(asset)
            try:
                self.binding = stage.bind_texture(
                    uniform=self.sampler, texture=texture, slot=slot
                )
            except Exception:
                texture.delete()
                raise
            self._set_slot(slot)
            try:
                self.sync()
                stage._set_fragment_source(stage._fragment_source)
                self.context.add_reload_observer(self._reload)
            except Exception:
                self._release()
                stage._set_fragment_source(stage._fragment_source)
                raise

    def replace(self, asset: _Atlas):
        with graphics_setup(self.feature):
            texture = _upload(asset)
            previous = self.binding.texture
            self.binding.texture = texture
            self.asset = asset
            self.sync()
            previous.delete()

    def _set_slot(self, slot: int | None):
        raise NotImplementedError

    def sync(self):
        raise NotImplementedError

    def _disable(self):
        raise NotImplementedError

    def _reload(self, *_):
        # Never delete the lost texture's name in the replacement context.
        self.binding.texture._id = 0
        try:
            with graphics_setup(self.feature):
                limit = GL.get_int(gl.GL_MAX_TEXTURE_IMAGE_UNITS)
                if self.binding.slot >= limit:
                    raise RuntimeError("The lighting slot is unavailable.")
                self.binding.texture = _upload(self.asset)
                self.sync()
        except GraphicsCapabilityError as error:
            self._disable()
            Logger.warning(f"KivyFN: {error} Disabled {self.feature}.")

    def _release(self):
        self._set_slot(None)
        self.stage.unbind_texture(self.binding)
        self.binding.texture.delete()

    def close(self, *, deleting=False):
        self.context.remove_reload_observer(self._reload)
        self._release()
        if not deleting:
            stage = self.stage
            with graphics_setup(self.feature):
                stage._set_fragment_source(stage._fragment_source)


class EnvironmentBinding(_AtlasBinding[EnvironmentMap]):
    feature = "environment lighting"
    sampler = "kfn_environment"

    def _set_slot(self, slot):
        self.stage.target.environment_slot = slot

    def _disable(self):
        self.stage.set_environment(None)

    def sync(self):
        width = float(self.asset.resolution)
        w, h = self.asset._atlas_size
        layout = [width, width / 2, 1.0 / w, 1.0 / h]
        self.stage.apply_uniform("kfn_env_size", layout)
        self.sync_lighting()

    def sync_lighting(self):
        rotation = (self.stage.environment_rotation % 360) / 360
        scale = self.stage.environment_intensity * self.asset._peak
        self.stage.apply_uniform("kfn_env_params", [rotation, scale])


class IrradianceBinding(_AtlasBinding[IrradianceVolume]):
    feature = "diffuse light probes"
    sampler = "kfn_probes"

    def _set_slot(self, slot):
        self.stage.target.irradiance_slot = slot

    def _disable(self):
        self.stage.set_irradiance(None)

    def sync(self):
        grid = self.asset
        axes = zip(grid.resolution, grid.minimum, grid.maximum)
        scale = [(count - 1) / (hi - lo) for count, lo, hi in axes]
        self.stage.apply_uniform("kfn_probe_min", list(grid.minimum))
        self.stage.apply_uniform("kfn_probe_scale", scale)
        self.sync_lighting()

    def sync_lighting(self):
        power = self.stage.irradiance_intensity * self.asset._peak
        layout = [*map(float, self.asset.resolution), power]
        self.stage.apply_uniform("kfn_probe_grid", layout)
