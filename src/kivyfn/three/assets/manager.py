"""Explicit, single-threaded ownership of reusable assets."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

_T = TypeVar("_T")
_GLB = object()


@dataclass(slots=True, eq=False)
class _Entry:
    key: Hashable
    value: object
    dispose: Callable | None
    users: int = 0

    def release(self):
        if self.dispose is not None:
            self.dispose(self.value)


class AssetLease(Generic[_T]):
    """One reference. Close after detaching all instances using this lease."""

    def __init__(self, manager, entry):
        self._manager = manager
        self._entry = entry
        entry.users += 1
        manager._references += 1

    @property
    def value(self) -> _T:
        if self._entry is None:
            raise RuntimeError("Asset lease is closed.")
        return self._entry.value

    def share(self) -> AssetLease[_T]:
        """Pin the same generation, even after the key was invalidated."""
        if self._entry is None or self._manager.closed:
            raise RuntimeError("Asset lease or manager is closed.")
        return AssetLease(self._manager, self._entry)

    def close(self) -> None:
        if self._entry is not None:
            entry, self._entry = self._entry, None
            manager, self._manager = self._manager, None
            manager._drop(entry)

    def __enter__(self) -> _T:
        return self.value

    def __exit__(self, *_):
        self.close()


class AssetManager:
    """Cache by key on the owning thread, with bounded idle retention."""

    def __init__(self, *, idle_limit: int = 0):
        if type(idle_limit) is not int or idle_limit < 0:
            raise ValueError("Expected a nonnegative integer idle limit.")
        self._limit = idle_limit
        self._entries = {}
        self._idle = OrderedDict()
        self._loading = set()
        self._closed = False
        self._references = 0

    @property
    def references(self) -> int:
        """Live leases, including those awaiting deferred disposal."""
        return self._references

    @property
    def cached_count(self) -> int:
        return len(self._entries)

    @property
    def closed(self) -> bool:
        return self._closed

    def acquire(
        self,
        key: Hashable,
        load: Callable[[], _T],
        *,
        dispose: Callable[[_T], None] | None = None,
    ) -> AssetLease[_T]:
        """Load on a miss. The first disposer owns this generation."""
        if self.closed:
            raise RuntimeError("Asset manager is closed.")
        invalid = dispose is not None and not callable(dispose)
        if invalid or not callable(load):
            raise TypeError("Expected callable asset handlers.")
        if key in self._loading:
            raise RuntimeError("Recursive asset loading.")
        entry = self._entries.get(key)
        if entry is None:
            self._loading.add(key)
            try:
                entry = _Entry(key, load(), dispose)
            finally:
                self._loading.remove(key)
            self._entries[key] = entry
        else:
            self._idle.pop(key, None)
        return AssetLease(self, entry)

    def load_glb(self, path, *, flip_v=False, flip_winding=False):
        """Acquire an embedded GLB with context-reloadable textures."""
        from ..parsers.glb import GlbParser

        path = Path(path).expanduser().resolve(strict=True)
        info = path.stat()
        revision = info.st_mtime_ns, info.st_size, info.st_ino
        key = _GLB, path, revision, flip_v, flip_winding

        def load():
            return GlbParser.parse(
                path,
                flip_v=flip_v,
                flip_winding=flip_winding,
                embedded_only=True,
                reload_textures=True,
            )

        return self.acquire(key, load, dispose=lambda a: a.release_textures())

    def _drop(self, entry):
        self._references -= 1
        entry.users -= 1
        if entry.users:
            return
        if self._entries.get(entry.key) is not entry:
            entry.release()
            return
        self._idle[entry.key] = entry
        if len(self._idle) > self._limit:
            key, oldest = self._idle.popitem(last=False)
            del self._entries[key]
            oldest.release()

    def unload(self, key: Hashable) -> bool:
        """Forget a key. Existing leases retain their generation."""
        if key in self._loading:
            raise RuntimeError("Cannot unload an asset while loading it.")
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        if not entry.users:
            del self._idle[key]
            entry.release()
        return True

    def clear(self) -> None:
        """Invalidate all keys. A future acquire can rebuild each asset."""
        if self._loading:
            raise RuntimeError("Cannot clear while loading.")
        first = None
        for key in tuple(self._entries):
            try:
                self.unload(key)
            except Exception as error:
                if first is None:
                    first = error
        if first is not None:
            raise first

    def close(self) -> None:
        if self._loading:
            raise RuntimeError("Cannot close while loading.")
        self._closed = True
        self.clear()

    def __enter__(self):
        if self.closed:
            raise RuntimeError("Asset manager is closed.")
        return self

    def __exit__(self, *_):
        self.close()
