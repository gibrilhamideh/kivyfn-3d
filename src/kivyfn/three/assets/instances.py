"""Stable instance handles and a compact stream of visible affine matrices."""

from __future__ import annotations

from collections.abc import Callable
from math import hypot
from numbers import Real

import numpy as np

from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3

_IDENTITY = (0.0, 0.0, 0.0, 1.0)
_UNIT = (1.0, 1.0, 1.0)
_MAX_FLOAT = float(np.finfo(np.float32).max)


def _number(value: float) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError("Expected a real number.")
    if not -_MAX_FLOAT <= value <= _MAX_FLOAT:
        raise ValueError("Expected a finite value in the float32 range.")
    return float(value)


def _vector(value: Vector3) -> tuple[float, float, float]:
    if not isinstance(value, Vector3):
        raise TypeError("Expected a Vector3.")
    return _number(value.x), _number(value.y), _number(value.z)


def _scale(value: Vector3) -> tuple[float, float, float]:
    xyz = _vector(value)
    if any(np.float32(v) == 0 for v in xyz):
        raise ValueError("Instance scale must be nonzero on every axis.")
    return xyz


def _rotation(value: Quaternion) -> tuple[float, ...]:
    if not isinstance(value, Quaternion):
        raise TypeError("Expected a Quaternion.")
    values = tuple(_number(v) for v in value)
    length = hypot(*values)
    if not length:
        raise ValueError("A zero quaternion cannot define a rotation.")
    return tuple(v / length for v in values)


def _translations(values: np.ndarray) -> np.ndarray:
    rows = np.asarray(values)
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError("Expected an (N, 3) array of translations.")
    if rows.dtype.kind not in "fiu":
        raise TypeError("Translations must be real numbers.")
    with np.errstate(over="ignore"):
        rows = rows.astype(np.float32, copy=False)
    if not np.isfinite(rows).all():
        raise ValueError("Translations must be finite in float32.")
    return rows


class Instance3D:
    """A stable handle into a collection. Transform properties are copies."""

    __slots__ = ("_id", "_index", "_owner", "_rotation", "_scale", "_visible")

    def __init__(self, owner, identifier, index, rotation, scale):
        self._owner: InstanceCollection | None = owner
        self._id = identifier
        self._index = index
        self._visible = True
        self._rotation = rotation
        self._scale = scale

    def _require(self) -> InstanceCollection:
        owner = self._owner
        if (
            owner is None
            or not 0 <= self._index < owner.instance_count
            or owner._items[self._index] is not self
        ):
            raise ValueError("This instance is no longer in its collection.")
        return owner

    @property
    def id(self) -> int:
        return self._id

    @property
    def visible(self) -> bool:
        self._require()
        return self._visible

    @visible.setter
    def visible(self, value: bool) -> None:
        owner = self._require()
        if not isinstance(value, bool):
            raise TypeError("Visibility must be a bool.")
        if self._visible != value:
            self._visible = value
            owner._visible_count += 1 if value else -1
            owner._mark()

    def hide(self) -> None:
        self.visible = False

    def show(self) -> None:
        self.visible = True

    def remove(self) -> None:
        self._require().remove_instance(self)

    @property
    def translation(self) -> Vector3:
        row = self._require()._local[self._index]
        return Vector3(*row[:3, 3].tolist())

    @property
    def rotation(self) -> Quaternion:
        self._require()
        return Quaternion(*self._rotation)

    @property
    def scale(self) -> Vector3:
        self._require()
        return Vector3(*self._scale)

    def set_translation(self, translation: Vector3) -> None:
        owner = self._require()
        xyz = np.asarray(_vector(translation), dtype=np.float32)
        current = owner._local[self._index, :3, 3]
        if not np.array_equal(current, xyz):
            current[:] = xyz
            owner._mark_row(self)

    def translate_by(self, offset: Vector3) -> None:
        self.set_translation(self.translation + Vector3(*_vector(offset)))

    def _set_basis(self, rotation, scale) -> None:
        owner = self._require()
        if rotation == self._rotation and scale == self._scale:
            return
        row = owner._local[self._index]
        Transform._write_basis(row, *rotation, *scale)
        self._rotation, self._scale = rotation, scale
        owner._mark_row(self)

    def set_rotation(self, rotation: Quaternion) -> None:
        self._set_basis(_rotation(rotation), self._scale)

    def rotate_by(self, angle_degrees: float, axis: Vector3) -> None:
        xyz = _vector(axis)
        length = hypot(*xyz)
        if not length:
            raise ValueError("The rotation axis must be nonzero.")
        unit = Vector3(*(v / length for v in xyz))
        delta = Quaternion.from_axis_angle(unit, _number(angle_degrees))
        self.set_rotation(delta * self.rotation)

    def set_scale(self, scale: Vector3) -> None:
        self._set_basis(self._rotation, _scale(scale))

    def scale_by(self, factor: Vector3) -> None:
        x, y, z = _vector(factor)
        s = self.scale
        self.set_scale(Vector3(s.x * x, s.y * y, s.z * z))


class InstanceCollection:
    """Local transforms in insertion order, packed once per renderer flush."""

    def __init__(self, changed: Callable[[], None]) -> None:
        if not callable(changed):
            raise TypeError("Expected a change callback.")
        self._changed = changed
        self._items: list[Instance3D] = []
        self._visible_instances: tuple[Instance3D, ...] = ()
        self._next_id = 1
        self._visible_count = 0
        self._local = np.empty((0, 4, 4), dtype=np.float32)
        self._packed = np.empty((0, 3, 4), dtype=np.float32)
        self._selection: np.ndarray | None = None
        self._pending: tuple[int, int] | None = None
        self._repack = False
        self.revision = 0
        self.dirty_range = (0, 0)

    @property
    def instance_count(self) -> int:
        return len(self._items)

    @property
    def visible_instance_count(self) -> int:
        return self._visible_count

    @property
    def instances(self) -> tuple[Instance3D, ...]:
        return tuple(self._items)

    @property
    def visible_instances(self) -> tuple[Instance3D, ...]:
        """Handles aligned with the most recently committed matrices."""
        return self._visible_instances

    @property
    def matrices(self) -> np.ndarray:
        """Renderer-owned float32 rows from the most recent commit."""
        return self._packed

    def _mark_row(self, item: Instance3D) -> None:
        if self._repack:
            return
        if not item._visible:
            self._mark(0, 0)
            return
        index = item._index
        if self._selection is not None:
            index = int(self._selection.searchsorted(index))
        self._mark(index, index + 1)

    def _mark(self, start: int = 0, stop: int | None = None) -> None:
        """Merge visible row ranges. Topology changes require a full pack."""
        pending = self._pending
        if stop is None:
            self._repack = True
            stop = self._visible_count
        elif pending is not None and pending[1]:
            if not stop:
                return
            start = min(start, pending[0])
            stop = max(stop, pending[1])
        self._pending = start, stop
        if pending is None:
            self._changed()

    def add_instance(
        self,
        translation: Vector3 | None = None,
        rotation: Quaternion | None = None,
        scale: Vector3 | None = None,
    ) -> Instance3D:
        xyz = (0, 0, 0) if translation is None else _vector(translation)
        q = _IDENTITY if rotation is None else _rotation(rotation)
        s = _UNIT if scale is None else _scale(scale)
        return self._append(np.asarray([xyz], dtype=np.float32), q, s)[0]

    def add_instances(
        self, translations: np.ndarray
    ) -> tuple[Instance3D, ...]:
        return self._append(_translations(translations), _IDENTITY, _UNIT)

    def _append(self, positions, rotation, scale) -> tuple[Instance3D, ...]:
        if not len(positions):
            return ()
        start = self.instance_count
        stop = start + len(positions)
        if stop > len(self._local):
            capacity = max(stop, 2 * len(self._local), 8)
            local = np.empty((capacity, 4, 4), dtype=np.float32)
            local[:start] = self._local[:start]
            self._local = local
        rows = self._local[start:stop]
        Transform._write_basis(rows.transpose(1, 2, 0), *rotation, *scale)
        rows[:, :3, 3] = positions
        new = tuple(
            Instance3D(self, self._next_id + i, start + i, rotation, scale)
            for i in range(len(rows))
        )
        self._items.extend(new)
        self._next_id += len(rows)
        self._visible_count += len(rows)
        self._mark()
        return new

    def set_translations(self, translations: np.ndarray) -> None:
        """Update all live instances, including hidden ones, in order."""
        rows = _translations(translations)
        if len(rows) != self.instance_count:
            raise ValueError("Expected one translation per live instance.")
        current = self._local[: len(rows), :3, 3]
        if self._repack:
            current[:] = rows
            return
        # Compare columns in place to avoid a reduction per instance.
        mask = current[:, 0] != rows[:, 0]
        mask |= current[:, 1] != rows[:, 1]
        mask |= current[:, 2] != rows[:, 2]
        if not mask.any():
            return
        current[:] = rows
        if self._selection is not None:
            mask = mask[self._selection]
        changed = np.flatnonzero(mask)
        if changed.size:
            self._mark(int(changed[0]), int(changed[-1]) + 1)
        else:
            self._mark(0, 0)

    def remove_instance(self, instance: Instance3D) -> None:
        if not isinstance(instance, Instance3D):
            raise TypeError("Expected an Instance3D.")
        if instance._require() is not self:
            raise ValueError("This instance belongs to another collection.")
        i = instance._index
        self._items.pop(i)
        instance._owner = None
        self._visible_count -= int(instance._visible)
        n = self.instance_count
        self._local[i:n] = self._local[i + 1 : n + 1]
        for index in range(i, n):
            self._items[index]._index = index
        self._mark()

    def clear_instances(self) -> None:
        if self._items:
            for item in self._items:
                item._owner = None
            self._items.clear()
            self._visible_count = 0
            self._mark()

    def commit(self) -> None:
        """Publish a half-open range of visible rows for the next upload."""
        if self._pending is None:
            return
        start, stop = self._pending
        if self._repack:
            n = self._visible_count
            if n == self.instance_count:
                self._visible_instances = self.instances
                self._selection = None
            else:
                visible = tuple(h for h in self._items if h._visible)
                self._visible_instances = visible
                self._selection = np.fromiter(
                    (h._index for h in visible), np.intp, n
                )
            if len(self._packed) != n:
                self._packed = np.empty((n, 3, 4), dtype=np.float32)

        # The common case with no hidden rows is one strided copy.
        if self._selection is None:
            self._packed[start:stop] = self._local[start:stop, :3]
        elif start < stop:
            indices = self._selection[start:stop]
            self._packed[start:stop] = self._local[indices, :3]
        self.dirty_range = start, stop
        self.revision += 1
        self._pending = None
        self._repack = False
