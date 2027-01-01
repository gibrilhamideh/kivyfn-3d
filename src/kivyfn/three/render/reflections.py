"""A bounded mirrored view for horizontal water and other glossy planes."""

from __future__ import annotations

from math import atan, degrees
from typing import TYPE_CHECKING, ClassVar

from kivy.graphics import opengl as gl
from kivy.graphics.context import get_context
from kivy.logger import Logger

from kivyfn.three.graphics.capabilities import GraphicsCapabilityError
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.setup import graphics_setup
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.math._validation import number
from kivyfn.three.math.vector import Vector3

from .config import TEXTURE_SLOTS
from .pbr import PBRShader
from .wind import copy_wind

if TYPE_CHECKING:
    from kivyfn.three.scene.scene import Scene

    from .stage import RenderStage

_FEATURE = "planar reflections"
_LIGHTING = (
    "light_direction",
    "light_color",
    "light_intensity",
    "ambient_color",
)


class _ReflectionShader(PBRShader):
    texture_slots: ClassVar = {
        "base_color_texture": TEXTURE_SLOTS["base_color_texture"]
    }

    @property
    def fragment_source(self):
        main = self.paths[1].with_name("reflection.frag")
        return self.fragment_library + main.read_text(encoding="utf-8")


def _mirror(point, height):
    return Vector3(point.x, 2 * height - point.y, point.z)


class PlanarReflection:
    """Reflect selected geometry above world Y = height into a screen stage.

    Call update(height) after moving the camera and changing light or wind.
    Project world coordinates with kfn_reflection_matrix and remap clip XY/W
    to [0, 1] to sample kfn_reflection. The texture contains linear RGB
    over transparent black. kfn_reflection_enabled is an integer flag.
    """

    def __init__(
        self,
        scene: Scene,
        receiver: RenderStage,
        *,
        resolution: int = 512,
        height: float = 0.0,
        tags: set[str] | None = None,
        name: str = "planar_reflection",
    ):
        registry = scene.stages.registry
        if registry.get_screen_stage(receiver.name) is not receiver:
            raise ValueError("Expected a screen stage in this scene.")
        if receiver.reflection is not None:
            raise ValueError("This stage already has a planar reflection.")
        if not name or registry.get(name) is not None:
            raise ValueError("Expected an unused reflection stage name.")
        if type(resolution) is not int or resolution < 16:
            raise ValueError("Reflection resolution must be an integer >= 16.")
        tags = {"reflection"} if tags is None else set(tags)
        if not tags:
            raise ValueError("Expected at least one reflection tag.")
        height = number(height)
        self.scene = scene
        self.receiver = receiver
        self.resolution = resolution
        self.stage: RenderStage | None = None
        self._binding = self._context = self._key = None

        with graphics_setup(_FEATURE):
            slot = self._texture_slot()
            texture = self._allocate()
            try:
                lit = receiver.shader
                shader = _ReflectionShader(
                    vertex_colors=True,
                    wind=isinstance(lit, PBRShader) and lit.wind,
                    max_joints=lit.max_joints
                    if isinstance(lit, PBRShader)
                    else 0,
                )
                stage = scene.create_texture_2d_stage(
                    name,
                    shader,
                    "kfn_reflection",
                    tags=tags,
                    size=resolution,
                    texture=texture,
                    use_material=True,
                    use_textures=receiver.use_textures,
                )
                self.stage = stage
                if not stage.program.success:
                    raise RuntimeError("Cannot link the reflection shader.")
                stage.target.reflection_pass = True
                if stage.use_textures:
                    stage.target.mask_slot = stage.texture_slots[
                        "base_color_texture"
                    ]
                stage.reflection = self
                scene.hide_stage(name)
                if receiver.name not in scene.renderer.hidden:
                    scene.show_stage(name)
                self._binding = scene.attach_output(
                    name=name, target_name=receiver.name, index=slot
                )
                receiver.target.reflection_slot = slot
                receiver.reflection = self
                self.update(height)
                receiver.apply_uniform("kfn_reflection_enabled", 1)
                self._context = get_context()
                self._context.add_reload_observer(self._reload)
            except Exception:
                self.stage = registry.get(name)
                if self.stage is None:
                    texture.delete()
                else:
                    self.close()
                raise

    def _texture_slot(self):
        used = self.receiver.used_texture_slots()
        limit = GL.get_int(gl.GL_MAX_TEXTURE_IMAGE_UNITS)
        for slot in range(limit - 1, 0, -1):
            if slot not in used:
                return slot
        raise RuntimeError("No texture unit available for the reflection.")

    def _allocate(self):
        limit = min(
            GL.get_int(gl.GL_MAX_TEXTURE_SIZE),
            GL.get_int(gl.GL_MAX_RENDERBUFFER_SIZE),
        )
        if self.resolution > limit:
            raise RuntimeError(f"Reflection exceeds GL size limit {limit}.")
        return Texture2D.empty(self.resolution, resizable=False)

    def update(self, height: float) -> None:
        """Refresh lighting and mirror the receiver camera about a plane."""
        stage = self.stage
        if stage is None:
            raise RuntimeError("This reflection is closed.")
        height = number(height)
        source = self.receiver
        if stage.shader.wind:
            copy_wind(source, stage)
        for name in _LIGHTING:
            value = source.uniforms.get(name)
            if value is not None and stage.uniforms.get(name) != value:
                stage.apply_uniform(name, value)

        camera = source.view
        aspect = source.viewport.aspect or 1.0
        key = (
            height,
            aspect,
            camera.projection,
            camera.near,
            camera.far,
            camera.fov,
            camera.ortho_size,
            *camera.position,
            *camera.target,
            *camera.up,
        )
        if key == self._key:
            return
        # Fit both dimensions of the receiver inside the square texture.
        # A small border gives distorted normals room at the screen edge.
        view = stage.view
        view.projection = camera.projection
        view.near, view.far = camera.near, camera.far
        slope = camera.tan_half_fov() * max(1.0, aspect) * 1.04
        view.fov = 2 * degrees(atan(slope))
        view.ortho_size = camera.ortho_size * max(1.0, 1 / aspect) * 1.04
        view.set_look_at(
            _mirror(camera.position, height),
            _mirror(camera.target, height),
            _mirror(camera.up, 0.0),
        )
        clip = view.get_projection_matrix(aspect=1.0) @ view.get_view_matrix()
        stage.apply_uniform("reflection_height", height)
        source.apply_uniform("kfn_reflection_height", height)
        source.apply_uniform("kfn_reflection_matrix", clip.to_uniform())
        self._key = key

    def _reload(self, *_):
        if self.stage is None:
            return
        target = self.stage.target
        # Old GL names may designate unrelated objects in the new context.
        target.framebuffer_id = target.depthbuffer_id = 0
        target.texture._id = 0
        try:
            with graphics_setup(_FEATURE):
                if self._binding.index >= GL.get_int(
                    gl.GL_MAX_TEXTURE_IMAGE_UNITS
                ):
                    raise RuntimeError("Reflection texture slot unavailable.")
                texture = self._allocate()
                target.texture._id = texture.id
                texture._id = 0
                target.create_framebuffer()
                self.stage.ask_update()
        except GraphicsCapabilityError as error:
            self.close()
            Logger.warning(f"KivyFN: {error} Disabled local reflections.")

    def close(self) -> None:
        """Release the pass without changing the receiver's other effects."""
        stage = self.stage
        if stage is None:
            return
        if self._context is not None:
            self._context.remove_reload_observer(self._reload)
        stages = self.scene.stages
        if self._binding is not None:
            stages.binder_manager.detach(self._binding)
            stages.bindings.remove(self._binding)
        self.stage = None
        stage.reflection = None
        self.scene.remove_stage(stage.name)
        stage.target.texture.delete()
        stage.shader.destroy()
        if self.receiver.reflection is self:
            self.receiver.reflection = None
            self.receiver.target.reflection_slot = None
            self.receiver.apply_uniform("kfn_reflection_enabled", 0)
