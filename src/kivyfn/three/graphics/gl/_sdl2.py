"""Resolve only the missing GL calls through Kivy's loaded SDL2 library."""

from __future__ import annotations

import ctypes as ct
import os
import sys

_UINT = ct.c_uint
_INT = ct.c_int
_PTR = ct.c_void_p
_CALL = ct.WINFUNCTYPE if sys.platform == "win32" else ct.CFUNCTYPE


def _loaded_sdl() -> ct.CDLL:
    if sys.platform == "win32":
        # SDL entry points use cdecl. Windows GL entry points use APIENTRY.
        get_module = ct.WinDLL("kernel32").GetModuleHandleW
        get_module.argtypes = [ct.c_wchar_p]
        get_module.restype = _PTR
        handle = get_module("SDL2.dll")
        if not handle:
            raise OSError("Kivy's SDL2.dll is not loaded.")
        return ct.CDLL("SDL2.dll", handle=handle)

    module = sys.modules.get("kivy.core.window._window_sdl2")
    filename = getattr(module, "__file__", None)
    if filename and hasattr(os, "RTLD_NOLOAD"):
        return ct.CDLL(filename, mode=os.RTLD_NOLOAD)
    # Some builds link SDL into the process itself.
    return ct.CDLL(None)


class SDLContext:
    """A reference to the existing context. Never create or switch one."""

    def __init__(self) -> None:
        self._sdl = _loaded_sdl()
        self.current = self._sdl.SDL_GL_GetCurrentContext
        self.current.argtypes = []
        self.current.restype = _PTR
        self.handle = self.current()
        if not self.handle:
            raise OSError("There is no current SDL2 OpenGL context.")
        self._address = self._sdl.SDL_GL_GetProcAddress
        self._address.argtypes = [ct.c_char_p]
        self._address.restype = _PTR

    def bind(self, name: str, *signature):
        address = self._address(name.encode("ascii"))
        if address in (None, 0, 1, 2, 3, -1, _PTR(-1).value):
            raise OSError(f"Missing GL entry point {name}.")
        return _CALL(None, *signature)(address)


class Functions:
    """One complete family of functions for a single current context."""

    def __init__(self, context: SDLContext, suffix: str) -> None:
        bind = context.bind
        u, i = _UINT, _INT
        vao = "OES" if suffix else ""
        self.divisor = bind("glVertexAttribDivisor" + suffix, u, u)
        self.arrays = bind("glDrawArraysInstanced" + suffix, u, i, i, i)
        self.elements = bind(
            "glDrawElementsInstanced" + suffix, u, i, u, _PTR, i
        )
        self.bind_vao = bind("glBindVertexArray" + vao, u)
        self._gen = bind("glGenVertexArrays" + vao, i, ct.POINTER(u))
        self._delete = bind("glDeleteVertexArrays" + vao, i, ct.POINTER(u))
        # Kivy 2.3 cannot query these two scalar values by enum.
        self._get = bind("glGetIntegerv", u, ct.POINTER(i))
        self._buffer = bind("glGetBufferParameteriv", u, u, ct.POINTER(i))

    def bound_vao(self) -> int:
        result = _INT()
        self._get(0x85B5, ct.byref(result))  # GL_VERTEX_ARRAY_BINDING
        return result.value

    def index_buffer_size(self) -> int:
        return self.buffer_size(0x8893)  # GL_ELEMENT_ARRAY_BUFFER

    def buffer_size(self, target: int) -> int:
        result = _INT()
        self._buffer(target, 0x8764, ct.byref(result))  # GL_BUFFER_SIZE
        return result.value

    def create(self) -> int:
        name = _UINT()
        self._gen(1, ct.byref(name))
        return name.value

    def delete(self, name: int) -> None:
        self._delete(1, ct.byref(_UINT(name)))
