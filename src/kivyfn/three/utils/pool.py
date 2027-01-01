"""Bounded reuse of independently owned objects on the calling thread."""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

_T = TypeVar("_T")


class ObjectPool(Generic[_T]):
    """Own up to capacity live objects, including those checked out.

    The factory must return a new, ready-to-use object. Reset must restore
    that state before reuse. Do not keep aliases after release or call back
    into this pool from its handlers.
    """

    def __init__(
        self,
        factory: Callable[[], _T],
        *,
        capacity: int,
        reset: Callable[[_T], None],
        dispose: Callable[[_T], None] | None = None,
    ):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Expected a positive integer capacity.")
        if not callable(factory) or not callable(reset):
            raise TypeError("Expected a factory and a reset function.")
        if dispose is not None and not callable(dispose):
            raise TypeError("Expected a disposal function or None.")
        self._factory = factory
        self._capacity = capacity
        self._reset = reset
        self._dispose = dispose
        self._idle: list[_T] = []
        self._owned: set[int] = set()
        self._active: dict[int, _T] = {}
        self._closed = self._busy = False
        self._created = self._reused = self._peak = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def idle_count(self) -> int:
        return len(self._idle)

    @property
    def created(self) -> int:
        return self._created

    @property
    def reused(self) -> int:
        return self._reused

    @property
    def peak_active(self) -> int:
        return self._peak

    @property
    def closed(self) -> bool:
        return self._closed

    def _check(self, *, allow_closed=False):
        if self._busy:
            raise RuntimeError("Recursive pool operation.")
        if self._closed and not allow_closed:
            raise RuntimeError("Pool is closed.")

    def _create(self):
        self._busy = True
        try:
            item = self._factory()
        finally:
            self._busy = False
        if item is None:
            raise ValueError("The factory returned None.")
        if id(item) in self._owned:
            raise ValueError("The factory returned an existing member.")
        self._owned.add(id(item))
        self._created += 1
        return item

    def prewarm(self, count: int) -> None:
        """Grow to count total objects. Existing active objects count too."""
        self._check()
        if type(count) is not int or not 0 <= count <= self.capacity:
            raise ValueError("Expected a count from zero to capacity.")
        while self.active_count + self.idle_count < count:
            self._idle.append(self._create())

    def try_acquire(self) -> _T | None:
        """Return None at capacity. Never take an object from a live user."""
        self._check()
        if self._idle:
            item = self._idle.pop()
            self._reused += 1
        elif self.active_count < self.capacity:
            item = self._create()
        else:
            return None
        self._active[id(item)] = item
        self._peak = max(self._peak, self.active_count)
        return item

    def acquire(self) -> _T:
        item = self.try_acquire()
        if item is None:
            raise RuntimeError("Pool capacity reached.")
        return item

    def _destroy(self, item):
        self._owned.remove(id(item))
        if self._dispose is not None:
            self._dispose(item)

    def release(self, item: _T) -> None:
        """Return one active object. Failed resets retire the object."""
        self._check(allow_closed=True)
        if id(item) not in self._active:
            raise ValueError("Object is not checked out from this pool.")
        del self._active[id(item)]
        self._busy = True
        try:
            if self._closed:
                self._destroy(item)
                return
            try:
                self._reset(item)
            except BaseException:
                self._destroy(item)
                raise
            self._idle.append(item)
        finally:
            self._busy = False

    def clear(self) -> None:
        """Dispose idle items, preserving all outstanding checkouts."""
        self._check(allow_closed=True)
        self._busy = True
        first = None
        try:
            while self._idle:
                try:
                    self._destroy(self._idle.pop())
                except Exception as error:
                    if first is None:
                        first = error
        finally:
            self._busy = False
        if first is not None:
            raise first

    def close(self) -> None:
        """Stop new checkouts and dispose active objects as they return."""
        self._check(allow_closed=True)
        self._closed = True
        self.clear()

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *_):
        self.close()
