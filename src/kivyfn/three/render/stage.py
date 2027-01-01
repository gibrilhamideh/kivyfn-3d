# kivyfn/three/render/stage.py

from __future__ import annotations

import weakref
from math import isfinite
from pathlib import Path
from pprint import pformat
from typing import TYPE_CHECKING, Any, Literal, overload

from kivy.event import EventDispatcher
from kivy.graphics import Callback, Instruction
from kivy.properties import (
    BooleanProperty,
    ObjectProperty,
    StringProperty,
)

from kivyfn.three.assets.environment import EnvironmentMap
from kivyfn.three.assets.irradiance import IrradianceVolume
from kivyfn.three.graphics.capabilities import (
    GraphicsCapabilityError,
    get_graphics_capabilities,
)
from kivyfn.three.graphics.gl import (
    BindTexture,
    Texture2D,
    TextureCube,
)
from kivyfn.three.graphics.gl.context import UniformLocations
from kivyfn.three.graphics.gl.targets import (
    ScreenTarget,
    Texture2DTarget,
    TextureCubeTarget,
)
from kivyfn.three.graphics.gl.utils import normalize_size
from kivyfn.three.render.config import (
    TEXTURE_SLOTS,
    RenderInstanceConfig,
    material_slots,
    require_texture_slots,
)
from kivyfn.three.render.environment import (
    EnvironmentBinding,
    IrradianceBinding,
)
from kivyfn.three.render.particles import ParticlePass, ParticleStats
from kivyfn.three.render.pbr import PBRShader
from kivyfn.three.render.post_processing import PostProcessEffect
from kivyfn.three.render.shader import Shader
from kivyfn.three.render.skinning import SkinShader
from kivyfn.three.types import (
    RenderPassTarget,
    ShaderReloadEvent,
    StageTargets,
)
from kivyfn.three.views.view import View
from kivyfn.three.views.viewport import Viewport

if TYPE_CHECKING:
    from kivyfn.three.assets.particles import ParticleEmitter3D

    from .instanced import InstancedDraw
    from .reflections import PlanarReflection
    from .shadows import DirectionalShadowMap


TextureBindable = Texture2D | TextureCube


TargetKind = Literal[
    "screen",
    "texture-2d",
    "texture-cube",
    "render-pass",
]


class RenderStage(EventDispatcher):

    name: str = StringProperty("")
    shader: Shader = ObjectProperty()
    target: StageTargets = ObjectProperty()
    hot_reload: bool = BooleanProperty(False)

    __events__ = (
        "on_view_dirty",
        "on_viewport_dirty",
        "on_size_dirty"
    )

    def __init__(
        self,
        *,
        name: str,
        shader: Shader,
        target: StageTargets,
        hot_reload: bool = False,
        use_material: bool = True,
        use_textures: bool = True,
        use_render_id: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)

        self.name = name
        self.shader = shader
        self.target = target

        self.hot_reload = hot_reload

        self.has_custom_texture_slots = shader.texture_slots is not None
        self.texture_slots = material_slots(shader.texture_slots, use_textures)
        self.disabled_texture_flags = tuple(
            f"use_{name}" for name in TEXTURE_SLOTS
            if name not in self.texture_slots
        )

        self.instance_config = RenderInstanceConfig(
            use_material=use_material,
            use_textures=use_textures,
            use_render_id=use_render_id,
        )

        skinned = isinstance(shader, SkinShader) and shader.max_joints > 0
        self._skinning = skinned
        self._uniform_locations = UniformLocations(
            self.program, skinning=self._skinning
        )
        self._instanced_draws: set[InstancedDraw] = set()
        self._fade_users = 0
        self._fade_active = False
        self._particles: ParticlePass | None = None
        self._attribute_guard = None
        if self._skinning:
            self._guard_attributes()
        self.shader_revision = 0
        self.shadow_map: DirectionalShadowMap | None = None
        self.reflection: PlanarReflection | None = None
        self._environment: EnvironmentBinding | None = None
        self._environment_intensity = 1.0
        self._environment_rotation = 0.0
        self._irradiance: IrradianceBinding | None = None
        self._irradiance_intensity = 1.0
        self._size = self.target.size
        self._size_ref: weakref.ReferenceType[RenderStage] | None = None
        self._bind_events()
        self._defaults = shader.default_uniforms or {}
        for key, value in self._defaults.items():
            self.apply_uniform(key, value)
        self.sync_shader()

    # =================================== #
    # Representation
    # =================================== #

    def __repr__(self) -> str:
        return (
            "RenderStage("
            f"name={self.name!r}, "
            f"shader={self.shader.name!r}, "
            f"target={type(self.target).__name__}, "
            f"uniforms={pformat(self.uniforms)}"
            ")"
        )

    # =================================== #
    # Setup
    # =================================== #

    def _bind_events(self) -> None:
        self.shader.bind(
            on_reload=self.on_shader_reload,
        )

        self.bind(
            hot_reload=self.shader.setter("hot_reload"),
        )

        self.shader.hot_reload = self.hot_reload

        self.view.bind(on_dirty=self.mark_view_dirty)
        self.viewport.bind(on_dirty=self.mark_viewport_dirty)


    def _unbind_events(self) -> None:
        self.shader.unbind(
            on_reload=self.on_shader_reload,
        )

        self.unbind(
            hot_reload=self.shader.setter("hot_reload"),
        )

        self.view.unbind(on_dirty=self.mark_view_dirty)
        self.viewport.unbind(on_dirty=self.mark_viewport_dirty)


    # =================================== #
    # Target Type Helpers
    # =================================== #

    @property
    def is_screen(self) -> bool:
        return type(self.target) is ScreenTarget

    @property
    def is_texture_2d(self) -> bool:
        return type(self.target) is Texture2DTarget

    @property
    def is_texture_cube(self) -> bool:
        return type(self.target) is TextureCubeTarget


    # =================================== #
    # Post-processing
    # =================================== #
    @property
    def post_processing(self) -> tuple[PostProcessEffect, ...]:
        """Active full-screen effects, in execution order."""
        return self.target.post_processing if self.is_screen else ()

    def set_post_processing(self, *effects: PostProcessEffect) -> None:
        """Replace a screen stage's effects. Pass no arguments to disable."""
        if not all(isinstance(e, PostProcessEffect) for e in effects):
            raise TypeError("Expected PostProcessEffect instances.")
        self.require_target("screen").set_post_processing(effects)

    def reset_history(self) -> None:
        """Discard stage-local motion and color history after a camera cut."""
        self.require_target("screen").reset_history()

    def set_focus_distance(self, distance: float | None) -> None:
        """Override live focus in axial scene units. None uses the effect."""
        self.require_target("screen").set_focus_distance(distance)

    # =================================== #
    # Particles
    # =================================== #
    @property
    def particle_stats(self) -> ParticleStats:
        """Work submitted by the last screen draw, before post-processing."""
        if self._particles is None:
            return ParticleStats()
        return self._particles.stats

    def _add_emitter(self, emitter: ParticleEmitter3D) -> None:
        if self._particles is None:
            self._particles = ParticlePass(self)
            self.target.as_screen.before_present = self._particles.draw
        self._particles.emitters[id(emitter)] = emitter
        self.ask_update()

    def _remove_emitter(self, emitter: ParticleEmitter3D) -> None:
        if self._particles is None:
            return
        self._particles.emitters.pop(id(emitter), None)
        if not self._particles.emitters:
            self._close_particles()
        self.ask_update()

    def _close_particles(self) -> None:
        if self._particles is not None:
            self.target.as_screen.before_present = None
            self._particles.close()
            self._particles = None

    # =================================== #
    # Environment lighting
    # =================================== #
    @property
    def irradiance(self) -> IrradianceVolume | None:
        return self._irradiance.asset if self._irradiance else None

    def set_irradiance(self, volume: IrradianceVolume | None) -> None:
        """Add world-space diffuse bounce to a PBR screen stage."""
        if volume is None:
            if self._irradiance:
                self._irradiance.close()
                self._irradiance = None
            return
        if volume is self.irradiance:
            return
        if not isinstance(volume, IrradianceVolume):
            raise TypeError("Expected an IrradianceVolume or None.")
        if not self.is_screen or not isinstance(self.shader, PBRShader):
            raise ValueError("Light probes require a PBR screen stage.")
        if self._irradiance:
            self._irradiance.replace(volume)
        else:
            self._irradiance = IrradianceBinding(self, volume)

    @property
    def irradiance_intensity(self) -> float:
        return self._irradiance_intensity

    @irradiance_intensity.setter
    def irradiance_intensity(self, value: float) -> None:
        value = float(value)
        if not isfinite(value) or value < 0:
            raise ValueError("Intensity must be finite and nonnegative.")
        self._irradiance_intensity = value
        if self._irradiance:
            self._irradiance.sync_lighting()

    @property
    def environment(self) -> EnvironmentMap | None:
        return self._environment.asset if self._environment else None

    def set_environment(self, environment: EnvironmentMap | None) -> None:
        """Attach baked lighting to a PBR screen stage, or restore the sky."""
        if environment is None:
            if self._environment:
                self._environment.close()
                self._environment = None
            return
        if environment is self.environment:
            return
        if not isinstance(environment, EnvironmentMap):
            raise TypeError("Expected an EnvironmentMap or None.")
        if not self.is_screen or not isinstance(self.shader, PBRShader):
            raise ValueError("Environment maps require a PBR screen stage.")
        if self._environment:
            self._environment.replace(environment)
        else:
            self._environment = EnvironmentBinding(self, environment)

    @property
    def environment_intensity(self) -> float:
        return self._environment_intensity

    @environment_intensity.setter
    def environment_intensity(self, value: float) -> None:
        value = float(value)
        if not isfinite(value) or value < 0:
            raise ValueError("Intensity must be finite and nonnegative.")
        self._environment_intensity = value
        if self._environment:
            self._environment.sync_lighting()

    @property
    def environment_rotation(self) -> float:
        return self._environment_rotation

    @environment_rotation.setter
    def environment_rotation(self, degrees: float) -> None:
        degrees = float(degrees)
        if not isfinite(degrees):
            raise ValueError("Rotation must be finite.")
        self._environment_rotation = degrees
        if self._environment:
            self._environment.sync_lighting()

    # =================================== #
    # Uniforms
    # =================================== #
    def apply_uniform(
        self,
        name: str,
        value: Any,
    ) -> None:
        # Kivy chooses integer or float uploads from the Python value.
        default = self._defaults.get(name)
        if isinstance(default, list):
            value = list(map(float, value))
            if len(value) != len(default):
                raise ValueError(f"{name} expects {len(default)} components.")
        elif isinstance(default, float):
            value = float(value)
        self.target.apply_uniform(name, value)

    def sync_uniforms(self) -> None:
        self.target.sync_uniforms()

    @property
    def uniforms(self) -> dict[str, Any]:
        return self.target.uniforms

    # =================================== #
    # Shader
    # =================================== #
    def _set_vertex_source(self, source: str) -> None:
        self._uniform_locations.clear()
        self.shader_revision += 1
        self.program.vs = source

    def _lighting_source(self, source: str) -> str:
        # Rebuild from the base source in any order on toggle or reload.
        self._fragment_source = source
        if self.is_screen and self.target.environment_slot is not None:
            source = self.shader.environment_source(source)
        if self.is_screen and self.target.irradiance_slot is not None:
            source = self.shader.irradiance_source(source)
        return source

    def _set_fragment_source(self, source: str) -> None:
        from .instance_shader import fade_source

        self._uniform_locations.clear()
        self.shader_revision += 1
        fragment = self._lighting_source(source)
        if self._fade_active:
            fragment = fade_source(fragment)
        self.program.fs = fragment
        if not self.program.success:
            raise RuntimeError("Could not link the receiver shader.")
        self.sync_uniforms()

    @property
    def lod_fade_active(self) -> bool:
        """Whether this screen shader can draw complementary LOD masks."""
        return self._fade_active

    def _enable_fade(self) -> None:
        from .instance_shader import fade_source

        if isinstance(self.shader, PBRShader):
            caps = get_graphics_capabilities()
            if self.shader.vertex_attributes + 4 > caps.max_vertex_attribs:
                return
        # Kivy relinks after each assignment. Add the varying to the
        # vertex shader first, and remove it from the fragment first.
        vertex, fragment = self.program.vs, self.program.fs
        try:
            vs = fade_source(vertex, vertex=True)
            fs = fade_source(fragment)
            self._set_vertex_source(vs)
            self.program.fs = fs
            if not self.program.success:
                raise ValueError("Could not link the LOD fade shader.")
        except Exception:
            # A custom shader or a limited device may lack a spare
            # attribute or varying. Keep ordinary instanced selection.
            self.program.fs = fragment
            self._set_vertex_source(vertex)
            if not self.program.success:
                raise
        else:
            self._fade_active = True
        self.sync_uniforms()

    def _disable_fade(self) -> None:
        if self._fade_active:
            self._fade_active = False
            self._set_fragment_source(self._fragment_source)

    def sync_shader(self) -> None:
        self._disable_fade()
        base = self.shader.vertex_source
        fragment = self.shader.fragment_source
        if self.is_screen and self.shadow_map is not None:
            fragment = self.shadow_map.receiver_source(fragment)
        fragment = self._lighting_source(fragment)
        if self._instanced_draws:
            from .instance_shader import instanced_vertex_source

            try:
                self._set_vertex_source(instanced_vertex_source(base))
                self.program.fs = fragment
                if not self.program.success:
                    raise ValueError("The instance shader could not link.")
            except Exception as error:  # noqa: BLE001
                # Keep ordinary objects usable after an incompatible reload.
                for draw in self._instanced_draws:
                    draw.shader_failed(error)
                self._instanced_draws.clear()
                self._fade_users = 0
                self._release_attribute_guard()
        if not self._instanced_draws:
            self._set_vertex_source(base)
            self.program.fs = fragment
        self._vertex_source = base
        if self._fade_users:
            self._enable_fade()
        self.sync_uniforms()

    def acquire_instancing(self, draw: InstancedDraw) -> None:
        if not self._instanced_draws:
            from .instance_shader import instanced_vertex_source

            if isinstance(self.shader, PBRShader) and self.shader.max_joints:
                required = self.shader.vertex_attributes + 3
                caps = get_graphics_capabilities()
                if required > caps.max_vertex_attribs:
                    raise GraphicsCapabilityError(
                        "instancing",
                        caps,
                        f"Skinned PBR needs {required} vertex attributes.",
                    )
            source = instanced_vertex_source(self._vertex_source)
            try:
                self._set_vertex_source(source)
                if not self.program.success:
                    raise ValueError("The instance shader could not link.")
                self.sync_uniforms()
            except Exception:
                self._set_vertex_source(self._vertex_source)
                self.sync_uniforms()
                raise
            self._guard_attributes()
        if draw.fade:
            if not self._fade_users:
                self._enable_fade()
            self._fade_users += 1
        self._instanced_draws.add(draw)

    def _guard_attributes(self) -> None:
        if self._attribute_guard is None:
            disable = self._uniform_locations.disable_optional_arrays
            self._attribute_guard = Callback(disable, noadd=True)
            self.target.texture_group.add(self._attribute_guard)

    def _release_attribute_guard(self) -> None:
        if not self._skinning:
            self.target.remove_texture(self._attribute_guard)
            self._attribute_guard = None

    def release_instancing(self, draw: InstancedDraw) -> None:
        self._instanced_draws.remove(draw)
        if draw.fade:
            self._fade_users -= 1
            if not self._fade_users:
                self._disable_fade()
                if self._instanced_draws:
                    from .instance_shader import instanced_vertex_source

                    source = instanced_vertex_source(self._vertex_source)
                    self._set_vertex_source(source)
                    self.sync_uniforms()
        if not self._instanced_draws:
            self._release_attribute_guard()
            self._set_vertex_source(self._vertex_source)
            self.sync_uniforms()

    def on_shader_reload(
        self,
        shader: Shader,
        event_type: ShaderReloadEvent,
        path: Path | None,
    ) -> None:
        self.sync_shader()


    # =================================== #
    # Texture Binding
    # =================================== #
    def used_texture_slots(self) -> set[int]:
        used = {
            item.slot for item in self.target.texture_group.children
            if hasattr(item, "slot")
        }
        if self.use_textures:
            used.update(self.texture_slots.values())
        return used

    def bind_texture(
        self,
        *,
        uniform: str,
        texture: TextureBindable,
        slot: int,
    ) -> BindTexture:
        if self.has_custom_texture_slots:
            require_texture_slots(slot)
            if slot in self.used_texture_slots():
                raise ValueError(f"Texture slot {slot} is already reserved.")
        return self.target.bind_texture(
            uniform=uniform,
            texture=texture,
            slot=slot
        )

    def unbind_texture(
        self,
        instruction: BindTexture,
    ) -> None:
        self.target.remove_texture(instruction)
        self.ask_update()

    # =================================== #
    # Instructions
    # =================================== #

    def add(
        self,
        instruction: Instruction,
    ) -> None:
        self.target.add(instruction)

    def remove(
        self,
        instruction: Instruction,
    ) -> None:
        self.target.remove(instruction)

    def clear(self) -> None:
        self.target.clear()

    def ask_update(self) -> None:
        self.target.ask_update()

    def delete(self) -> None:
        self._close_particles()
        if self._irradiance:
            self._irradiance.close(deleting=True)
            self._irradiance = None
        if self._environment:
            self._environment.close(deleting=True)
            self._environment = None
        self._uniform_locations.close()
        self._unbind_events()
        self.unlink_size()
        self.view.unbind(on_dirty=self.target.sync_view)
        self.viewport.unbind(on_dirty=self.target.sync_view)
        if not self.viewport.get_property_observers("on_dirty"):
            self.viewport._unbind_sources()
        self.target.delete()

    # =================================== #
    # Sizing
    # =================================== #
    def sync_size(
        self,
    ) -> None:
        size = self.target.size

        if self._size == size:
            return

        self._size = size
        self.dispatch("on_size_dirty", size)


    def resize(
        self,
        size: int | tuple[int, int],
    ) -> None:
        size = normalize_size(size)

        if self._size == size:
            return

        self.target.resize(size)
        self.sync_size()


    def resize_to(
        self,
        stage: RenderStage,
        *,
        bind: bool = True,
    ) -> None:
        if stage is self:
            raise ValueError(
                f"Render stage {self.name!r} cannot resize_to() itself."
            )

        self.unlink_size()
        self.resize(stage.size)

        if not bind:
            return

        self._size_ref = weakref.ref(stage)
        stage.bind(
            on_size_dirty=self._on_size_ref_dirty,
        )

    def unlink_size(
        self,
    ) -> None:
        if self._size_ref is None:
            return

        stage = self._size_ref()
        if stage is not None:
            stage.unbind(
                on_size_dirty=self._on_size_ref_dirty,
            )

        self._size_ref = None

    @property
    def size(
        self,
    ) -> tuple[int, int]:
        return self._size

    def _on_size_ref_dirty(
        self,
        stage: RenderStage,
        size: tuple[int, int],
    ) -> None:
        self.resize(size)

    # =================================== #
    # Depth test
    # =================================== #
    @property
    def depth_test(self) -> bool:
        return self.target.depth_test

    @depth_test.setter
    def depth_test(self, value: bool) -> None:
        self.target.depth_test = value
        self.target.ask_update()

    # =================================== #
    # Dirty Flags
    # =================================== #
    def mark_view_dirty(self, view: View):
        self.dispatch("on_view_dirty", view)

    def mark_viewport_dirty(self, viewport: Viewport):
        self.sync_size()
        self.dispatch("on_viewport_dirty", viewport)


    # =================================== #
    # Events
    # =================================== #
    def on_view_dirty(self, view: View):
        pass

    def on_viewport_dirty(self, viewport: Viewport):
        pass

    def on_size_dirty(self, size: tuple[int, int]):
        pass


    # =================================== #
    # Properties
    # =================================== #
    @property
    def program(self):
        """Kivy RenderContext shader program."""
        return self.target.shader

    @property
    def view(self) -> View:
        return self.target.view

    @property
    def viewport(self) -> Viewport:
        return self.target.viewport

    @property
    def use_material(
        self,
    ) -> bool:
        return self.instance_config.use_material

    @property
    def use_textures(
        self,
    ) -> bool:
        return self.instance_config.use_textures

    @property
    def use_render_id(
        self,
    ) -> bool:
        return self.instance_config.use_render_id

    # =================================== #
    # Reuiqre
    # =================================== #

    @overload
    def require_target(
        self,
        kind: Literal["screen"],
    ) -> ScreenTarget:
        ...


    @overload
    def require_target(
        self,
        kind: Literal["texture-2d"],
    ) -> Texture2DTarget:
        ...


    @overload
    def require_target(
        self,
        kind: Literal["texture-cube"],
    ) -> TextureCubeTarget:
        ...


    @overload
    def require_target(
        self,
        kind: Literal["render-pass"],
    ) -> RenderPassTarget:
        ...


    def require_target(
        self,
        kind: TargetKind,
    ) -> ScreenTarget | Texture2DTarget | TextureCubeTarget | RenderPassTarget:
        if kind == "screen":
            return self.target.as_screen

        if kind == "texture-2d":
            return self.target.as_texture_2d

        if kind == "texture-cube":
            return self.target.as_texture_cube

        if kind == "render-pass":
            if self.is_texture_2d:
                return self.target.as_texture_2d

            if self.is_texture_cube:
                return self.target.as_texture_cube

            raise TypeError(
                f"Render stage {self.name!r} is not a render-pass stage."
            )

        raise ValueError(
            f"Unknown target kind: {kind!r}."
        )



