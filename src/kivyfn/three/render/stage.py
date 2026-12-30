# kivyfn/three/render/stage.py

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, overload
from pathlib import Path
from pprint import pformat
import weakref

from kivy.event import EventDispatcher
from kivy.graphics import Callback, Instruction
from kivy.properties import (
    BooleanProperty,
    ObjectProperty,
    StringProperty,
)

from kivyfn.three.views.view import View
from kivyfn.three.views.viewport import Viewport
from kivyfn.three.render.config import RenderInstanceConfig
from kivyfn.three.render.shader import Shader
from kivyfn.three.render.post_processing import PostProcessEffect
from kivyfn.three.graphics.gl.utils import normalize_size
from kivyfn.three.graphics.gl import (
    BindTexture,
    Texture2D,
    TextureCube,
)

from kivyfn.three.graphics.gl.context import UniformLocations
from kivyfn.three.graphics.gl.targets import (
    ScreenTarget,
    Texture2DTarget,
    TextureCubeTarget
)

from kivyfn.three.types import (
        StageTargets,
        RenderPassTarget,
        ShaderReloadEvent,
)

if TYPE_CHECKING:
    from .instanced import InstancedDraw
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

        self.instance_config = RenderInstanceConfig(
            use_material=use_material,
            use_textures=use_textures,
            use_render_id=use_render_id,
        )

        self._uniform_locations = UniformLocations(self.program)
        self._instanced_draws: set[InstancedDraw] = set()
        self._row_guard = None
        self.shader_revision = 0
        self.shadow_map: DirectionalShadowMap | None = None
        self._size = self.target.size
        self._size_ref: weakref.ReferenceType[RenderStage] | None = None
        self._bind_events()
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

    # =================================== #
    # Uniforms
    # =================================== #
    def apply_uniform(
        self,
        name: str,
        value: Any,
    ) -> None:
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

    def _set_fragment_source(self, source: str) -> None:
        self._uniform_locations.clear()
        self.shader_revision += 1
        self.program.fs = source
        if not self.program.success:
            raise RuntimeError("Could not link the receiver shader.")
        self.sync_uniforms()

    def sync_shader(self) -> None:
        base = self.shader.vertex_source
        fragment = self.shader.fragment_source
        if self.is_screen and self.shadow_map is not None:
            fragment = self.shadow_map.receiver_source(fragment)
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
                self._remove_row_guard()
        if not self._instanced_draws:
            self._set_vertex_source(base)
            self.program.fs = fragment
        self._vertex_source = base
        self.sync_uniforms()

    def acquire_instancing(self, draw: InstancedDraw) -> None:
        if not self._instanced_draws:
            from .instance_shader import instanced_vertex_source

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
            disable = self._uniform_locations.disable_instance_rows
            self._row_guard = Callback(disable, noadd=True)
            self.target.texture_group.add(self._row_guard)
        self._instanced_draws.add(draw)

    def _remove_row_guard(self) -> None:
        self.target.remove_texture(self._row_guard)
        self._row_guard = None

    def release_instancing(self, draw: InstancedDraw) -> None:
        self._instanced_draws.remove(draw)
        if not self._instanced_draws:
            self._remove_row_guard()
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
    def bind_texture(
        self,
        *,
        uniform: str,
        texture: TextureBindable,
        slot: int,
    ) -> BindTexture:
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



