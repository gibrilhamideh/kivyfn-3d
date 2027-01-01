"""Nonblocking desktop GL timestamp pairs for a current SDL context."""

from __future__ import annotations

import ctypes as ct
from collections import deque

from ...profiling import _summary

_TIMESTAMP = 0x8E28
_BITS = 0x8864
_AVAILABLE = 0x8867
_RESULT = 0x8866


class _Queries:
    def __init__(self):
        from kivy.graphics import opengl as gl

        from ._sdl2 import SDLContext

        self.context = SDLContext()
        version = gl.glGetString(gl.GL_VERSION) or b""
        if not version[:1].isdigit() or version[:3] < b"3.3":
            raise OSError("Requires desktop OpenGL 3.3 or newer.")
        bind = self.context.bind
        u, i, ns = ct.c_uint, ct.c_int, ct.c_uint64
        get = bind("glGetQueryiv", u, u, ct.POINTER(i))
        bits = i()
        get(_TIMESTAMP, _BITS, ct.byref(bits))
        if bits.value < 1:
            raise OSError("No GPU timestamp counter.")
        generate = bind("glGenQueries", i, ct.POINTER(u))
        self.delete = bind("glDeleteQueries", i, ct.POINTER(u))
        self.stamp = bind("glQueryCounter", u, u)
        self.ready = bind("glGetQueryObjectiv", u, u, ct.POINTER(i))
        self.read = bind("glGetQueryObjectui64v", u, u, ct.POINTER(ns))
        self.ids = (u * 16)()
        generate(len(self.ids), self.ids)
        if not all(self.ids):
            self.close()
            raise OSError("GPU query allocation failed.")

    def current(self):
        return self.context.current() == self.context.handle

    def sample(self, pair):
        ready = ct.c_int()
        for query in reversed(pair):
            self.ready(query, _AVAILABLE, ct.byref(ready))
            if not ready.value:
                return None
        start, end = ct.c_uint64(), ct.c_uint64()
        self.read(pair[0], _RESULT, ct.byref(start))
        self.read(pair[1], _RESULT, ct.byref(end))
        return end.value - start.value

    def close(self):
        if self.current():
            self.delete(len(self.ids), self.ids)


class GpuTimer:
    """Sample non-overlapping GPU intervals without waiting for the GPU."""

    def __init__(self, capacity=300):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Expected a positive integer capacity.")
        self._samples = deque(maxlen=capacity)
        self._pending = deque()
        self._pair = None
        self._skipped = self._invalid = 0
        self._reason = None
        self._gl = None
        try:
            self._gl = _Queries()
        except (ImportError, OSError, AttributeError) as error:
            self._reason = str(error)
        else:
            ids = self._gl.ids
            self._free = list(zip(ids[::2], ids[1::2]))

    def _current(self):
        if self._gl is None:
            return False
        if self._gl.current():
            return True
        self._reason = "Graphics context changed."
        self._gl = None
        return False

    def _poll(self):
        while self._pending:
            pair = self._pending[0]
            ns = self._gl.sample(pair)
            if ns is None:
                break
            if ns >= 0:
                self._samples.append(ns / 1e6)
            else:
                self._invalid += 1
            self._free.append(self._pending.popleft())

    def begin(self):
        if not self._current():
            return
        if self._pair is not None:
            raise RuntimeError("GPU interval already open.")
        self._poll()
        if not self._free:
            self._skipped += 1
            return
        self._pair = self._free.pop()
        self._gl.stamp(self._pair[0], _TIMESTAMP)

    def end(self):
        if self._pair is not None and self._current():
            self._gl.stamp(self._pair[1], _TIMESTAMP)
            self._pending.append(self._pair)
            self._pair = None

    def summary(self):
        if self._current():
            self._poll()
        return dict(
            supported=self._gl is not None,
            reason=self._reason,
            samples=len(self._samples),
            pending=len(self._pending),
            skipped=self._skipped,
            invalid=self._invalid,
            timing=_summary(self._samples),
        )

    def close(self):
        if self._gl is not None:
            self._gl.close()
            self._gl = None
