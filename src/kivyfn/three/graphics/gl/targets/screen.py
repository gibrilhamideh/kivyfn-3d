# kivyfn/three/graphics/gl/screen.py

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kivy.graphics import opengl as gl
from kivy.logger import Logger

from kivyfn.three.graphics.capabilities import GraphicsCapabilityError
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.post_processing import PostProcessChain
from kivyfn.three.graphics.gl.targets.base import (
    BaseTargetContext,
    RenderFrame,
)
from kivyfn.three.math._validation import number
from kivyfn.three.render.post_processing import (
    DEPTH_EFFECTS,
    SSAO,
    TAA,
    TEMPORAL_EFFECTS,
    Bloom,
    DepthOfField,
    MotionBlur,
    PostProcessEffect,
    WaterSurface,
)
from kivyfn.three.views.view import View
from kivyfn.three.views.viewport import Viewport


class ScreenTarget(BaseTargetContext):

    def __init__(
        self,
        view: View,
        viewport: Viewport,
        depth_test: bool,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            view=view,
            viewport=viewport,
            **kwargs
        )

        self.depth_test = depth_test
        self.shadow_slot: int | None = None
        self.environment_slot: int | None = None
        self.irradiance_slot: int | None = None
        self.reflection_slot: int | None = None
        self._saved_bindings: list[tuple[int, int]] = []
        self._chain: PostProcessChain | None = None
        self._frame_chain: PostProcessChain | None = None
        self._projection = None
        self.before_present: Callable[[], None] | None = None

        self.build(
            RenderFrame(
                begin=self.begin,
                end=self.end,
            )
        )


    # =================================== #
    # Build Helpers
    # =================================== #

    @property
    def post_processing(self) -> tuple[PostProcessEffect, ...]:
        return self._chain.effects if self._chain else ()

    def set_post_processing(
        self, effects: tuple[PostProcessEffect, ...]
    ) -> None:
        if effects == self.post_processing:
            return
        if any(isinstance(e, SSAO) for e in effects[1:]):
            raise ValueError("SSAO must be the first effect and appear once.")
        if sum(isinstance(e, Bloom) for e in effects) > 1:
            raise ValueError("Bloom can appear only once per screen stage.")
        for kind in (DepthOfField, MotionBlur, TAA, WaterSurface):
            if sum(isinstance(e, kind) for e in effects) > 1:
                raise ValueError(f"Duplicate {kind.__name__} on screen stage.")
        first = int(bool(effects) and isinstance(effects[0], SSAO))
        if any(isinstance(e, TAA) for e in effects[first + 1:]):
            raise ValueError("Place TAA first or immediately after SSAO.")
        needs_depth = any(isinstance(e, DEPTH_EFFECTS) for e in effects)
        if needs_depth and not self.depth_test:
            raise ValueError("These effects need a depth-tested screen stage.")
        previous = self._chain
        self._chain = PostProcessChain(effects, self.size) if effects else None
        if previous and previous is not self._frame_chain:
            previous.close()
        self.ask_update()

    def reset_history(self):
        if self._chain and self._chain.temporal:
            self._chain.temporal.reset()
            self.ask_update()

    def set_focus_distance(self, distance):
        if distance is not None:
            distance = number(distance)
            if distance <= 0:
                raise ValueError("Focus distance must be positive.")
        if self._chain and self._chain.dof and self._chain.focus != distance:
            self._chain.focus = distance
            self.ask_update()

    def begin(self, *_: Any) -> None:
        slots = (
            self.shadow_slot,
            self.environment_slot,
            self.reflection_slot,
            self.irradiance_slot,
        )
        if slots != (None, None, None, None):
            # These slots can belong to the enclosing Kivy canvas.
            self._active_texture = GL.get_int(gl.GL_ACTIVE_TEXTURE)
            for slot in slots:
                if slot is not None:
                    GL.active_texture(slot)
                    texture = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
                    self._saved_bindings.append((slot, texture))
            GL.active_texture(0)
        # Width and height can change separately during a single layout.
        if self._chain and self._chain.needs_resize(self.size):
            try:
                self._chain.resize(self.size)
            except GraphicsCapabilityError as error:
                effects = self._chain.effects
                if error.feature == "Bloom":
                    remove = Bloom
                elif error.feature == "Temporal effects":
                    remove = TEMPORAL_EFFECTS
                elif self._chain.sample_depth:
                    remove = DEPTH_EFFECTS
                else:
                    remove = PostProcessEffect
                fallback = tuple(
                    e for e in effects if not isinstance(e, remove)
                )
                self._chain.close()
                self._chain = None
                Logger.warning(f"KivyFN: {error} Removing failed effects.")
                if fallback:
                    try:
                        self.set_post_processing(fallback)
                    except GraphicsCapabilityError as failure:
                        Logger.warning(f"KivyFN: {failure} Direct rendering.")
        # A custom draw callback may replace the effects for the next draw.
        self._frame_chain = self._chain
        if self._frame_chain:
            proj = self._frame_chain.capture(self.view, self.viewport.aspect)
            if proj is not None:
                # Only this draw is jittered. Never change the shared View.
                self._projection = self._uniforms["projection_mat"]
                self["projection_mat"] = proj
                self._uniforms["projection_mat"] = proj
        else:
            self.viewport.apply()
        self._apply_depth_test()

    def end(self, *_: Any) -> None:
        try:
            try:
                if self.before_present is not None:
                    self.before_present()
            finally:
                if self._frame_chain:
                    self._frame_chain.present(self.viewport)
                else:
                    self.viewport.restore()
        finally:
            if self._projection is not None:
                self._uniforms["projection_mat"] = self._projection
                self["projection_mat"] = self._projection
                self._projection = None
            if self._frame_chain and self._frame_chain is not self._chain:
                self._frame_chain.close()
            self._frame_chain = None
            self._restore_depth_test()
            if self._saved_bindings:
                for slot, texture in self._saved_bindings:
                    GL.active_texture(slot)
                    gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
                gl.glActiveTexture(self._active_texture)
                self._saved_bindings.clear()

    def delete(self):
        if self._chain and self._chain is not self._frame_chain:
            self._chain.close()
        self._chain = None
        self.clear_all()


    # =================================== #
    # Views
    # =================================== #
    def sync_view(
        self,
        *_
    ) -> None:

        view = self.view
        aspect = self.viewport.aspect

        projection = view.get_projection_matrix(mode="planar", aspect=aspect)
        self.apply_uniform("projection_mat", projection.to_uniform())

        view_mat = view.get_view_matrix(mode="planar").to_uniform()
        self.apply_uniform("view_mat", view_mat)

        camera_position = view.get_camera_position()
        self.apply_uniform("camera_position", camera_position)

        self.ask_update()

    # =================================== #
    # Resize
    # =================================== #
    def resize(
        self,
        size: tuple[int, int],
    ) -> None:
        width, height = size

        if width <= 0 or height <= 0:
            return

        if self.viewport.source != "local":
            raise RuntimeError(
                f"Cannot resize {type(self).__name__} because its viewport "
                f"source is {self.viewport.source!r}. Screen targets using "
                "source='scene' are sized by the scene viewport."
            )

        self.viewport.local_viewport.width = width
        self.viewport.local_viewport.height = height

        self.sync_view()
        self.ask_update()

    @property
    def size(self) -> tuple[int, int]:
        return (
            int(self.viewport.width),
            int(self.viewport.height),
        )



