"""World-space collision proxies independent of the rendered mesh."""

from __future__ import annotations

from math import hypot, ulp
from typing import TYPE_CHECKING

import numpy as np

from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.vector import Vector3

if TYPE_CHECKING:
    from .world import CollisionWorld3D

_MIN_SIZE = float(np.finfo(np.float32).smallest_subnormal)
_XYZ = tuple[float, float, float]
_ZERO = (0.0, 0.0, 0.0)
# Allow a few ULPs for contact and direction normalization.
_ROUND_UP = 1 + 8 * ulp(1.0)


def positive(value: float) -> float:
    value = number(value)
    if value < _MIN_SIZE:
        raise ValueError("Expected a positive float32 dimension.")
    return value


class ShapeCollider:
    """A shape in one collision world. The owner is application data."""

    __slots__ = (
        "_bounds",
        "_center",
        "_core",
        "_enabled",
        "_is_trigger",
        "_layer",
        "_radius",
        "_world",
        "owner",
    )

    def __init__(
        self,
        center: Vector3,
        core: _XYZ,
        radius: float,
        *,
        owner: object = None,
        layer: int = 0,
        is_trigger: bool = False,
        enabled: bool = True,
    ) -> None:
        self._world: CollisionWorld3D | None = None
        self._core = core
        self._radius = radius
        self.center = center
        self.owner = owner
        self.layer = layer
        self.is_trigger = is_trigger
        self.enabled = enabled

    @property
    def center(self) -> Vector3:
        return Vector3(*self._center)

    @center.setter
    def center(self, value: Vector3) -> None:
        point = vector(value)
        x, y, z = point
        hx, hy, hz = self._core
        r = self._radius
        bounds = (
            (x - (hx + r), y - (hy + r), z - (hz + r)),
            (x + (hx + r), y + (hy + r), z + (hz + r)),
        )
        if self._world is not None:
            self._world._move(self, bounds)
        self._center = point
        self._bounds = bounds

    @property
    def layer(self) -> int:
        return self._layer

    @layer.setter
    def layer(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("Expected an integer collision layer.")
        if not 0 <= value < 32:
            raise ValueError("Collision layers range from 0 through 31.")
        if self._world is not None and self._layer != value:
            self._world._revision += 1
        self._layer = value

    @property
    def is_trigger(self) -> bool:
        return self._is_trigger

    @is_trigger.setter
    def is_trigger(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError("is_trigger must be a bool.")
        if self._world is not None and self._is_trigger != value:
            self._world._revision += 1
        self._is_trigger = value

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError("enabled must be a bool.")
        if self._world is not None and self._enabled != value:
            self._world._revision += 1
        self._enabled = value

    def _overlaps(self, other: ShapeCollider) -> bool:
        # Each shape is a box, line segment or point padded by a radius.
        # Measure the distance between the two unpadded shapes.
        ax, ay, az = self._center
        bx, by, bz = other._center
        sx, sy, sz = self._core
        tx, ty, tz = other._core
        dx = max(0.0, abs(ax - bx) - (sx + tx))
        dy = max(0.0, abs(ay - by) - (sy + ty))
        dz = max(0.0, abs(az - bz) - (sz + tz))
        radius = self._radius + other._radius
        return hypot(dx, dy, dz) <= radius * _ROUND_UP


class BoxCollider(ShapeCollider):
    """A world-axis-aligned box with full dimensions along X, Y and Z."""

    __slots__ = ()

    def __init__(self, center: Vector3, size: Vector3, **kwargs) -> None:
        x, y, z = vector(size)
        if min(x, y, z) < _MIN_SIZE:
            raise ValueError("Box dimensions must be positive.")
        super().__init__(center, (x * 0.5, y * 0.5, z * 0.5), 0.0, **kwargs)

    @property
    def size(self) -> Vector3:
        return Vector3(*self._core) * 2


class SphereCollider(ShapeCollider):
    """A sphere with a positive radius."""

    __slots__ = ()

    def __init__(self, center: Vector3, radius: float, **kwargs) -> None:
        super().__init__(center, _ZERO, positive(radius), **kwargs)

    @property
    def radius(self) -> float:
        return self._radius


class CapsuleCollider(ShapeCollider):
    """An upright Y-axis capsule. Height includes both hemispheres."""

    __slots__ = ()

    def __init__(
        self, center: Vector3, radius: float, height: float, **kwargs
    ) -> None:
        radius = positive(radius)
        half = positive(height) * 0.5 - radius
        if half < 0:
            raise ValueError("Capsule height must be at least its diameter.")
        super().__init__(center, (0.0, half, 0.0), radius, **kwargs)

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def height(self) -> float:
        return (self._core[1] + self._radius) * 2
