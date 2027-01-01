"""Shared vertex-palette contract for lit objects and shadow casters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from kivy.graphics import opengl as gl

from kivyfn.three.graphics.capabilities import (
    GraphicsCapabilityError,
    get_graphics_capabilities,
)
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.paths import THREE_SHADER_PATH

from .shader import Shader

if TYPE_CHECKING:
    from kivyfn.three.assets.geometry import Geometry


def _vertex_vectors() -> int:
    version = gl.glGetString(gl.GL_VERSION) or b""
    es = version.startswith(b"OpenGL ES")
    # Kivy exposes the ES vector query, but some builds omit its constant.
    # Older desktop contexts only guarantee the component query, which
    # Kivy 2.3 cannot read. Use the GL 2.0 minimum on those contexts.
    if es or version[:3] >= b"4.1":
        try:
            return GL.get_int(0x8DFB)  # GL_MAX_VERTEX_UNIFORM_VECTORS
        except KeyError:
            pass
    return 128 if es else 256


class SkinShader(Shader):
    """Compile the same optional four-influence blend in both passes."""

    def __init__(
        self, *args, max_joints: int = 0, wind: bool = False, **kwargs
    ):
        if not isinstance(wind, bool):
            raise TypeError("wind must be a bool.")
        self._wind = wind
        if type(max_joints) is not int or max_joints < 0:
            raise ValueError("max_joints must be a nonnegative integer.")
        self._max_joints = max_joints
        super().__init__(*args, **kwargs)

    @property
    def wind(self) -> bool:
        return self._wind

    @property
    def max_joints(self) -> int:
        return self._max_joints

    @property
    def vertex_source(self) -> str:
        source = super().vertex_source
        block = ""
        if self.max_joints:
            path = THREE_SHADER_PATH / "lit/pbr/skin.vert"
            block = f"#define KIVYFN_JOINTS {self.max_joints}\n"
            block += path.read_text(encoding="utf-8")
        source = source.replace("#pragma kivyfn skinning", block)
        wind = ""
        if self.wind:
            path = THREE_SHADER_PATH / "lit/pbr/wind.vert"
            wind = path.read_text(encoding="utf-8")
        return source.replace("#pragma kivyfn wind", wind)

    def require_capacity(self) -> None:
        # Reserve four transforms and four flags including instancing.
        # Wind uses three vec4 fields and one material response.
        limit = (_vertex_vectors() - 20) // 4 - int(self.wind)
        if self.max_joints > limit:
            raise GraphicsCapabilityError(
                "GPU skinning",
                get_graphics_capabilities(),
                f"Requested {self.max_joints} joints, limit is {limit}.",
            )

    def validate_skin(self, geometry: Geometry, count: int) -> None:
        """Reject malformed vertex indices before the first GPU fetch."""
        if count > self.max_joints:
            raise ValueError(
                f"Skin has {count} joints, shader max_joints is "
                f"{self.max_joints}."
            )
        data = geometry.vertices.reshape(-1, geometry.stride)
        columns = {}
        start = 0
        for name, size, kind in geometry.fmt:
            if size == 4 and kind == "float":
                columns[name] = data[:, start : start + size]
            start += size
        if not {b"v_joints", b"v_weights"} <= columns.keys():
            raise ValueError("Skinning requires vec4 v_joints and v_weights.")
        ids = columns[b"v_joints"]
        if not np.all((ids >= 0) & (ids < count) & (ids == np.floor(ids))):
            raise ValueError("Skin indices must reference palette joints.")
        weights = columns[b"v_weights"]
        if not np.all(np.isfinite(weights) & (weights >= 0)):
            raise ValueError("Weights must be finite and nonnegative.")
