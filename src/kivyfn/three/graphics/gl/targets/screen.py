# kivyfn/three/graphics/gl/screen.py

from __future__ import annotations

from typing import Any

from kivy.graphics import opengl as gl
from kivy.logger import Logger

from kivyfn.three.graphics.capabilities import GraphicsCapabilityError
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.post_processing import PostProcessChain
from kivyfn.three.graphics.gl.targets.base import BaseTargetContext, RenderFrame
from kivyfn.three.render.post_processing import PostProcessEffect
from kivyfn.three.views.viewport import Viewport
from kivyfn.three.views.view import View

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
        self._saved_bindings: list[tuple[int, int]] = []
        self._chain: PostProcessChain | None = None
        self._frame_chain: PostProcessChain | None = None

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
        self._chain = PostProcessChain(effects, self.size) if effects else None
        self.ask_update()

    def begin(self, *_: Any) -> None:
        if self.shadow_slot is not None or self.environment_slot is not None:
            # These slots can belong to the enclosing Kivy canvas.
            self._active_texture = GL.get_int(gl.GL_ACTIVE_TEXTURE)
            for slot in (self.shadow_slot, self.environment_slot):
                if slot is not None:
                    GL.active_texture(slot)
                    texture = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
                    self._saved_bindings.append((slot, texture))
            GL.active_texture(0)
        # Width and height can change separately during a single layout.
        if self._chain and self._chain.size != self.size:
            try:
                self._chain.resize(self.size)
            except GraphicsCapabilityError as error:
                self._chain = None
                Logger.warning(f"KivyFN: {error} Rendering directly.")
        # A custom draw callback may replace the effects for the next draw.
        self._frame_chain = self._chain
        if self._frame_chain:
            self._frame_chain.capture()
        else:
            self.viewport.apply()
        self._apply_depth_test()

    def end(self, *_: Any) -> None:
        try:
            if self._frame_chain:
                self._frame_chain.present(self.viewport)
            else:
                self.viewport.restore()
        finally:
            self._frame_chain = None
            self._restore_depth_test()
            if self._saved_bindings:
                for slot, texture in self._saved_bindings:
                    GL.active_texture(slot)
                    gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
                gl.glActiveTexture(self._active_texture)
                self._saved_bindings.clear()

    def delete(self):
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

        projection_mat = view.get_projection_matrix(mode="planar", aspect=aspect).to_uniform()
        self.apply_uniform("projection_mat", projection_mat)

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
                f"Cannot resize {type(self).__name__} because its viewport source "
                f"is {self.viewport.source!r}. Screen targets using source='scene' "
                "are sized by the scene viewport."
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



