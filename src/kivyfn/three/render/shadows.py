"""Directional shadows for one screen stage and its tagged casters."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

from kivy.graphics import opengl as gl
from kivy.graphics.context import get_context
from kivy.logger import Logger

from kivyfn.three.graphics.capabilities import GraphicsCapabilityError
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.setup import graphics_setup
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH

from .config import TEXTURE_SLOTS
from .pbr import PBRShader
from .skinning import SkinShader
from .wind import copy_wind

if TYPE_CHECKING:
    from kivyfn.three.scene.scene import Scene

    from .stage import RenderStage


_PATH = THREE_SHADER_PATH / "passes/directional-shadow"
_MARKER = "#pragma kivyfn directional_shadow"
_FEATURE = "directional shadows"


class _CasterShader(SkinShader):
    mask_only = True

    def __init__(self, max_joints: int, wind: bool = False):
        name = "base_color_texture"
        self.texture_slots = {name: TEXTURE_SLOTS[name]}
        super().__init__("caster", _PATH, max_joints=max_joints, wind=wind)


class DirectionalShadowMap:
    """Own an orthographic pass. Direction points from light to ground.

    Use directionalShadow(worldPosition) in the receiver fragment shader.
    distance is the local shadow radius, bias is a depth offset in texels.
    Use set_center() and set_direction() to move the light. Call close()
    to restore the original shader.
    """

    def __init__(
        self,
        scene: Scene,
        receiver: RenderStage,
        *,
        direction: Vector3,
        center: Vector3 | None = None,
        resolution: int = 1024,
        distance: float = 20.0,
        bias: float = 1.5,
        caster_tags: set[str] | None = None,
        name: str = "directional_shadow",
    ) -> None:
        if not isinstance(resolution, int) or resolution < 16:
            raise ValueError("Shadow resolution must be an integer >= 16.")
        if not isfinite(distance) or distance <= 0:
            raise ValueError("Shadow distance must be finite and positive.")
        if not isfinite(bias) or bias < 0:
            raise ValueError("Shadow bias must be finite and nonnegative.")
        stages = scene.stages
        if stages.registry.get_screen_stage(receiver.name) is not receiver:
            raise ValueError("Expected a screen stage in this scene.")
        if receiver.shadow_map is not None:
            raise ValueError("This stage already has directional shadows.")
        if not name or stages.registry.get(name) is not None:
            raise ValueError("Expected an unused shadow stage name.")
        tags = {"shadow_caster"} if caster_tags is None else set(caster_tags)
        if not tags:
            raise ValueError("Expected at least one caster tag.")

        self.scene = scene
        self.receiver = receiver
        self.resolution = resolution
        self.distance = float(distance)
        self._orient(direction)
        self._binding = None
        self._context = None
        self.stage: RenderStage | None = None

        center = center or Vector3.zero()
        if not all(map(isfinite, center)):
            raise ValueError("Shadow center must be finite.")
        source = receiver.program.fs
        if (
            receiver.environment is not None
            or receiver.irradiance is not None
            or receiver.lod_fade_active
        ):
            source = receiver._fragment_source
        fragment = self.receiver_source(source)
        with graphics_setup(_FEATURE):
            slot = self._texture_slot()
            texture = self._allocate()
            try:
                lit = receiver.shader
                joints = lit.max_joints if isinstance(lit, PBRShader) else 0
                wind = isinstance(lit, PBRShader) and lit.wind
                shader = _CasterShader(joints, wind)
                textures = (
                    receiver.use_material
                    and receiver.use_textures
                    and "base_color_texture" in receiver.texture_slots
                )
                stage = scene.create_texture_2d_stage(
                    name,
                    shader,
                    "kfn_shadow_texture",
                    tags=tags,
                    use_material=receiver.use_material,
                    use_textures=textures,
                    size=resolution,
                    texture=texture,
                    clear_color=(1.0, 1.0, 1.0, 1.0),
                )
                self.stage = stage
                if not stage.program.success:
                    raise RuntimeError("Cannot link the shadow shader.")
                stage.target.shadow_pass = True
                if wind:
                    copy_wind(receiver, stage)
                if textures:
                    stage.target.mask_slot = stage.texture_slots[
                        "base_color_texture"
                    ]
                stage.view.projection = "orthographic"
                stage.view.ortho_size = 2 * distance
                stage.view.near = distance * 0.01
                stage.view.far = stage.view.near + 4 * distance
                stage.shadow_map = self
                # A late-created map must precede its receiver on frame one.
                scene.hide_stage(name)
                if receiver.name not in scene.renderer.hidden:
                    scene.show_stage(name)
                self._binding = scene.attach_output(
                    name=name, target_name=receiver.name, index=slot
                )
                receiver.target.shadow_slot = slot
                receiver.shadow_map = self
                receiver._set_fragment_source(fragment)
                params = [1.0 / resolution, bias / (2 * resolution)]
                receiver.apply_uniform("kfn_shadow_params", params)
                self.set_center(center)
                self._context = get_context()
                self._context.add_reload_observer(self._reload)
            except Exception:
                self.stage = stages.registry.get(name)
                if self.stage is not None:
                    self.close()
                else:
                    texture.delete()
                raise

    def receiver_source(self, source: str) -> str:
        if source.count(_MARKER) != 1:
            raise ValueError(f"Expected one {_MARKER} in the fragment shader.")
        self._direct = source
        library = (_PATH / "receiver.frag").read_text(encoding="utf-8")
        return source.replace(_MARKER, library)

    def _texture_slot(self) -> int:
        stage = self.receiver
        incoming = self.scene.stages.bindings.incoming(stage.name) or ()
        used = {record.index for record in incoming}
        used.update(stage.used_texture_slots())
        limit = GL.get_int(gl.GL_MAX_TEXTURE_IMAGE_UNITS)
        for slot in range(limit - 1, 0, -1):
            if slot not in used:
                return slot
        raise RuntimeError("No texture unit available for the shadow map.")

    def _allocate(self) -> Texture2D:
        limit = min(
            GL.get_int(gl.GL_MAX_TEXTURE_SIZE),
            GL.get_int(gl.GL_MAX_RENDERBUFFER_SIZE),
        )
        if self.resolution > limit:
            raise RuntimeError(f"Shadow resolution exceeds GL limit {limit}.")
        return Texture2D.empty(
            self.resolution,
            resizable=False,
            min_filter="nearest",
            mag_filter="nearest",
        )

    def _orient(self, direction: Vector3) -> None:
        if not isfinite(direction.length) or direction.length < 1e-6:
            raise ValueError("Light direction must be finite and nonzero.")
        self._direction = direction.normalize()
        overhead = abs(self._direction.y) >= 0.99
        up = Vector3(0, 0, 1) if overhead else Vector3(0, 1, 0)
        self._right = self._direction.cross(up).normalize()
        self._up = self._right.cross(self._direction)
        self._key = None

    def set_direction(self, direction: Vector3) -> None:
        """Rotate the light without reallocating or relinking either pass."""
        if self.stage is None:
            raise RuntimeError("This shadow map is closed.")
        self._orient(direction)
        self.set_center(self._center)

    def set_center(self, center: Vector3) -> None:
        """Snap the light view to its own texel grid to avoid shimmering."""
        if self.stage is None:
            raise RuntimeError("This shadow map is closed.")
        if not all(map(isfinite, center)):
            raise ValueError("Shadow center must be finite.")
        self._center = center.copy()
        texel = 2 * self.distance / self.resolution
        axes = self._right, self._up, self._direction
        key = tuple(round(axis.dot(center) / texel) for axis in axes)
        if key == self._key:
            return
        x, y, z = key
        origin = (self._right * x + self._up * y + self._direction * z) * texel
        view = self.stage.view
        eye = origin - self._direction * (2 * self.distance + view.near)
        view.set_look_at(eye, origin, self._up)
        projection = view.get_projection_matrix(aspect=1.0)
        clip = projection @ view.get_view_matrix()
        self.receiver.apply_uniform("kfn_shadow_matrix", clip.to_uniform())
        region = [*map(float, origin), 1.0 / self.distance]
        self.receiver.apply_uniform("kfn_shadow_center", region)
        self._key = key

    def _reload(self, *_):
        # Kivy restores its own shaders. Raw GL names belong to the lost
        # context and must never be deleted in the replacement context.
        if self.stage is None:
            return
        target = self.stage.target
        target.framebuffer_id = target.depthbuffer_id = 0
        target.texture._id = 0
        try:
            with graphics_setup(_FEATURE):
                self._texture_slot_for_reload()
                texture = self._allocate()
                target.texture._id = texture.id
                texture._id = 0
                target.create_framebuffer()
                self.stage.ask_update()
        except GraphicsCapabilityError as error:
            self.close()
            Logger.warning(f"KivyFN: {error} Restored direct lighting.")

    def _texture_slot_for_reload(self):
        if self._binding.index >= GL.get_int(gl.GL_MAX_TEXTURE_IMAGE_UNITS):
            raise RuntimeError("Shadow map texture slot no longer available.")

    def close(self) -> None:
        """Release the pass and restore the receiver on every exit path."""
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
        stage.shadow_map = None
        self.scene.remove_stage(stage.name)
        stage.target.texture.delete()
        stage.shader.destroy()
        if self.receiver.shadow_map is self:
            self.receiver.target.shadow_slot = None
            self.receiver.shadow_map = None
            self.receiver._set_fragment_source(self._direct)
