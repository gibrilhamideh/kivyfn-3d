"""Private hardware instancing bridge. Ordinary draws never enter this path."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from operator import index
from threading import current_thread, main_thread
from typing import TYPE_CHECKING

from kivy.graphics import cgl
from kivy.graphics import opengl as gl
from kivy.graphics.context import get_context

from kivyfn.three.graphics.capabilities import (
    GraphicsCapabilities,
    GraphicsCapabilityError,
)
from kivyfn.three.graphics.gl.core import GL

if TYPE_CHECKING:
    from ._sdl2 import Functions, SDLContext


_VAO_BINDING = 0x85B5
_MAX_INT = (1 << 31) - 1
_MAX_UINT = (1 << 32) - 1
_active: Instancing | None = None
_observed_context = None
_observed_window = None


def _routes(version: str, extensions: set[str]) -> list[tuple[str, str]]:
    """Require advertised support before resolving any GL entry point."""
    match = re.match(r"(OpenGL ES )?(\d+)\.(\d+)(?=[.\s]|$)", version)
    if not match:
        raise OSError(f"Unrecognized OpenGL version {version!r}.")
    es, major, minor = match.groups()
    level = int(major), int(minor)
    if not es:
        if level < (3, 3):
            raise OSError("The desktop bridge requires OpenGL 3.3 or newer.")
        return [("desktop", "")]
    if level >= (3, 0):
        return [("es3", "")]
    if level != (2, 0):
        raise OSError("The bridge requires OpenGL ES 2.0 or newer.")
    if "GL_OES_vertex_array_object" not in extensions:
        raise OSError("ES 2.0 needs GL_OES_vertex_array_object for isolation.")
    routes = [
        (f"es2/{suffix}+OES", suffix)
        for suffix in ("EXT", "ANGLE")
        if f"GL_{suffix}_instanced_arrays" in extensions
    ]
    if not routes:
        raise OSError("ES 2.0 lacks EXT or ANGLE instanced arrays.")
    return routes


def _invalidate(*_) -> None:
    global _active
    # A reload can retain the same numeric native context handle.
    _active = None


def _observe(context, window) -> None:
    global _observed_context, _observed_window
    if _observed_context is not context:
        if _observed_context is not None:
            _observed_context.remove_reload_observer(_invalidate, before=True)
        context.add_reload_observer(_invalidate, before=True)
        _observed_context = context
    if _observed_window is not window:
        if _observed_window is not None:
            _observed_window.unbind(on_close=_invalidate)
        window.bind(on_close=_invalidate)
        _observed_window = window


def _probe() -> tuple[GraphicsCapabilities, Instancing | None]:
    global _active
    if current_thread() is not main_thread():
        reason = "Query instancing on Kivy's main graphics thread."
        return GraphicsCapabilities("unknown", "", reason=reason), None

    window = getattr(sys.modules.get("kivy.core.window"), "Window", None)
    if window is None:
        _invalidate()
        reason = "Create a Kivy window before querying instancing."
        return GraphicsCapabilities("unknown", "", reason=reason), None

    backend = cgl.cgl_get_backend_name() or "unknown"
    if (
        _active is not None
        and _observed_window is window
        and _active.capabilities.backend == backend
        and _active.is_current()
    ):
        return _active.capabilities, _active

    _invalidate()
    version = ""
    try:
        if type(window).__module__ != "kivy.core.window.window_sdl2":
            raise OSError("No instancing resolver for this window provider.")
        if backend not in ("sdl2", "angle_sdl2", "gl", "glew"):
            raise OSError("No instancing resolver for this Kivy GL backend.")
        from ._sdl2 import Functions, SDLContext

        native = SDLContext()
        raw = gl.glGetString(gl.GL_VERSION)
        if not raw:
            raise OSError("OpenGL did not report a version.")
        version = raw.decode("ascii", "replace")
        if backend == "angle_sdl2" and not version.startswith("OpenGL ES "):
            raise OSError("ANGLE requires a current OpenGL ES context.")
        extensions = set()
        if version.startswith("OpenGL ES 2."):
            raw = gl.glGetString(gl.GL_EXTENSIONS) or b""
            extensions = set(raw.decode("ascii", "replace").split())

        failures = []
        for path, suffix in _routes(version, extensions):
            try:
                functions = Functions(native, suffix)
            except OSError as error:
                failures.append(str(error))
                continue
            limit = GL.get_int(gl.GL_MAX_VERTEX_ATTRIBS)
            if limit < 2:
                raise OSError("Insufficient vertex attributes for instancing.")
            caps = GraphicsCapabilities(backend, version, path, limit)
            _observe(get_context(), window)
            _active = Instancing(caps, native, functions)
            return caps, _active
        raise OSError(" ".join(failures))
    except (ImportError, AttributeError, OSError) as error:
        return GraphicsCapabilities(backend, version, reason=str(error)), None


def get_instancing() -> Instancing:
    """Resolve the required feature before attaching a draw instruction."""
    caps, api = _probe()
    if api is None:
        raise GraphicsCapabilityError("instancing", caps, caps.reason or "")
    return api


class Instancing:
    def __init__(
        self,
        capabilities: GraphicsCapabilities,
        native: SDLContext,
        functions: Functions,
    ) -> None:
        self.capabilities = capabilities
        self._native = native
        self.functions = functions

    def is_current(self) -> bool:
        return (
            _active is self
            and current_thread() is main_thread()
            and get_context() is _observed_context
            and self._native.current() == self._native.handle
        )

    def check(self) -> None:
        if not self.is_current():
            raise GraphicsCapabilityError(
                "instancing",
                self.capabilities,
                "GL context is no longer current.",
            )

    def read(self, key: int) -> int:
        self.check()
        if key == _VAO_BINDING:
            return self.functions.bound_vao()
        return GL.get_int(key)

    def create_vertex_array(self) -> VertexArray:
        self.check()
        name = self.functions.create()
        if not name:
            raise GraphicsCapabilityError(
                "instancing",
                self.capabilities,
                "Could not allocate a vertex array.",
            )
        return VertexArray(self, name)


def _integer(value: int, maximum: int = _MAX_INT) -> int:
    value = index(value)
    if not 0 <= value <= maximum:
        raise ValueError(f"Expected an integer from 0 to {maximum}.")
    return value


class VertexArray:
    """Own one private VAO. Its element buffer and divisors stay local."""

    def __init__(self, api: Instancing, name: int) -> None:
        self._api = api
        self._name = name
        self._bound = False

    def close(self) -> None:
        if not self._name:
            return
        if self._bound:
            raise RuntimeError("Cannot release a bound vertex array.")
        # A replacement context may already have reused this numeric ID.
        # If the original context is temporarily unbound, allow a retry.
        if _active is self._api:
            self._api.check()
            self._api.functions.delete(self._name)
        self._name = 0

    @contextmanager
    def bind(self) -> Iterator[VertexArray]:
        api = self._api
        api.check()
        if not self._name or self._bound:
            raise RuntimeError("Vertex array is closed or already bound.")
        functions = api.functions
        previous = functions.bound_vao()
        array = GL.get_int(gl.GL_ARRAY_BUFFER_BINDING)
        program = GL.get_int(gl.GL_CURRENT_PROGRAM)
        self._bound = True
        try:
            functions.bind_vao(self._name)
            if functions.bound_vao() != self._name:
                raise GraphicsCapabilityError(
                    "instancing",
                    api.capabilities,
                    "Could not bind the vertex array.",
                )
            yield self
        finally:
            self._bound = False
            # Never replay the old program or buffer names in a new context.
            api.check()
            functions.bind_vao(previous)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, array)
            gl.glUseProgram(program)

    def _check_bound(self) -> None:
        self._api.check()
        if not self._bound or self._api.functions.bound_vao() != self._name:
            raise RuntimeError("Bind this vertex array before using it.")

    def set_divisor(self, attribute: int, divisor: int) -> None:
        self._check_bound()
        maximum = self._api.capabilities.max_vertex_attribs - 1
        self._api.functions.divisor(
            _integer(attribute, maximum), _integer(divisor, _MAX_UINT)
        )

    def draw_arrays(
        self, mode: int, first: int, count: int, instances: int
    ) -> None:
        self._check_bound()
        self._api.functions.arrays(
            _integer(mode, gl.GL_TRIANGLE_FAN),
            _integer(first),
            _integer(count),
            _integer(instances),
        )

    def draw_elements(
        self,
        mode: int,
        count: int,
        index_type: int,
        offset: int,
        instances: int,
    ) -> None:
        self._check_bound()
        # Without a bound index buffer an offset could be a CPU pointer.
        if not GL.get_int(gl.GL_ELEMENT_ARRAY_BUFFER_BINDING):
            raise RuntimeError("Bind an element buffer before indexed draws.")
        if index_type not in (gl.GL_UNSIGNED_BYTE, gl.GL_UNSIGNED_SHORT):
            raise ValueError(
                "Only unsigned byte and short indices are supported."
            )
        size = 1 if index_type == gl.GL_UNSIGNED_BYTE else 2
        offset, count = _integer(offset), _integer(count)
        if (
            offset % size
            or offset + size * count > self._api.functions.index_buffer_size()
        ):
            raise ValueError("Misaligned or out-of-bounds index buffer range.")
        self._api.functions.elements(
            _integer(mode, gl.GL_TRIANGLE_FAN),
            count,
            index_type,
            offset,
            _integer(instances),
        )
