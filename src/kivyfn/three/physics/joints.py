"""Rigid constraints with world-space anchors captured at construction."""

from __future__ import annotations

from math import atan2, degrees, hypot, pi, tau

from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3

from .body import RigidBody3D


def _point(value):
    return Vector3(*vector(value))


def _local(body, point):
    if body is None:
        return point
    return body._rotation.conjugate().rotate_vector(point - body._position)


def _world(body, local):
    if body is None:
        return local.copy()
    return body._position + body._rotation.rotate_vector(local)


def _rotation_vector(q):
    """Shortest world rotation, including the half-turn case."""
    if q.w < 0:
        q = -q
    length = hypot(q.x, q.y, q.z)
    scale = 2 * atan2(length, q.w) / length if length else 0.0
    return Vector3(q.x, q.y, q.z) * scale


class _Joint:
    def __init__(self, a, b, anchor_a, anchor_b, collide_connected):
        if not isinstance(a, RigidBody3D):
            raise TypeError("The first endpoint must be a RigidBody3D.")
        if b is not None and not isinstance(b, RigidBody3D):
            raise TypeError("The second endpoint must be a body or None.")
        if a is b:
            raise ValueError("A joint requires distinct endpoints.")
        if not isinstance(collide_connected, bool):
            raise TypeError("collide_connected must be a bool.")
        start = a.position if anchor_a is None else _point(anchor_a)
        end = start if anchor_b is None else _point(anchor_b)
        self._a = a
        self._b = b
        self._local_a = _local(a, start)
        self._local_b = _local(b, end)
        self._collide = collide_connected
        self._world = None

    @property
    def body_a(self) -> RigidBody3D:
        return self._a

    @property
    def body_b(self) -> RigidBody3D | None:
        return self._b

    @property
    def collide_connected(self) -> bool:
        return self._collide

    @property
    def anchor_a(self) -> Vector3:
        return _world(self._a, self._local_a)

    @property
    def anchor_b(self) -> Vector3:
        return _world(self._b, self._local_b)

    @property
    def error(self) -> float:
        """Absolute anchor constraint error in meters."""
        return self.anchor_a.distance(self.anchor_b)

    def _relative(self):
        rotation = self._a._rotation
        if self._b is not None:
            rotation = self._b._rotation.conjugate() * rotation
        return rotation

    def _delta(self):
        target = self._reference
        if self._b is not None:
            target = self._b._rotation * target
        return self._a._rotation * target.conjugate()


class _AxialJoint(_Joint):
    def _bind_axis(self, axis, limits):
        b = self._b
        unit = _point(axis)
        length = hypot(*unit)
        if not length:
            raise ValueError("Joint axis cannot be zero.")
        unit = Vector3(*(v / length for v in unit))
        if b is not None:
            unit = b._rotation.conjugate().rotate_vector(unit)
        self._axis = unit
        self._reference = self._relative().copy()
        self._previous = 0.0
        self._limits = None
        if limits is not None:
            low, high = limits
            low, high = number(low), number(high)
            if not -180 <= low <= 0 <= high <= 180:
                raise ValueError("Limits must span zero within ±180 degrees.")
            self._limits = low, high

    @property
    def axis(self) -> Vector3 | None:
        """Current world axis, carried by the second endpoint."""
        if self._axis is None:
            return None
        if self._b is None:
            return self._axis.copy()
        return self._b._rotation.rotate_vector(self._axis)

    def _swing_twist(self):
        # Factor the relative rotation into swing and signed twist.
        axis = self.axis
        if axis is None:
            return Vector3.zero(), 0.0
        q = self._delta()
        along = axis.x * q.x + axis.y * q.y + axis.z * q.z
        length = hypot(along, q.w)
        if length < 1e-12:
            return _rotation_vector(q), 0.0
        inverse = Quaternion(*(axis * (-along / length)), q.w / length)
        angle = 2 * atan2(along, q.w)
        # Stay on the same side of the signed half-turn as the previous
        # pose, even if this step crossed the stop before projection.
        if self._limits is not None:
            angle += tau * round((self._previous - angle) / tau)
        elif angle > pi:
            angle -= tau
        elif angle < -pi:
            angle += tau
        return _rotation_vector(q * inverse), angle


class BallJoint3D(_AxialJoint):
    """Pivot with optional swing cone and signed twist limits in degrees."""

    def __init__(
        self,
        a: RigidBody3D,
        b: RigidBody3D | None = None,
        *,
        anchor: Vector3,
        axis: Vector3 | None = None,
        swing_limit: float | None = None,
        twist_limits: tuple[float, float] | None = None,
        collide_connected: bool = False,
    ):
        if anchor is None:
            raise TypeError("Expected a world-space anchor.")
        super().__init__(a, b, anchor, None, collide_connected)
        self._axis = self._limits = None
        if swing_limit is not None:
            swing_limit = number(swing_limit)
            if not 0 <= swing_limit <= 180:
                raise ValueError("Swing limit must be in [0, 180] degrees.")
        self._swing_limit = swing_limit
        if axis is not None:
            self._bind_axis(axis, twist_limits)
        elif swing_limit is not None or twist_limits is not None:
            raise ValueError("A limited ball joint requires an axis.")

    @property
    def swing_limit(self) -> float | None:
        return self._swing_limit

    @property
    def twist_limits(self) -> tuple[float, float] | None:
        return self._limits

    @property
    def swing_angle(self) -> float:
        """Unsigned deviation in degrees, zero without a reference axis."""
        return degrees(self._swing_twist()[0].length)

    @property
    def twist_angle(self) -> float:
        """Signed rotation in degrees, zero without a reference axis."""
        return degrees(self._swing_twist()[1])


class FixedJoint3D(_Joint):
    """Lock the relative pose, including the initial rotation offset."""

    def __init__(
        self,
        a: RigidBody3D,
        b: RigidBody3D | None = None,
        *,
        anchor: Vector3 | None = None,
        collide_connected: bool = False,
    ):
        super().__init__(a, b, anchor, None, collide_connected)
        self._reference = self._relative().copy()

    def _angular_error(self):
        return _rotation_vector(self._delta())


class DistanceJoint3D(_Joint):
    """Hold two attachment points a fixed positive distance apart."""

    def __init__(
        self,
        a: RigidBody3D,
        b: RigidBody3D | None = None,
        *,
        anchor_a: Vector3 | None = None,
        anchor_b: Vector3 | None = None,
        length: float | None = None,
        collide_connected: bool = False,
    ):
        if anchor_b is None:
            if not isinstance(b, RigidBody3D):
                raise ValueError("Supply anchor_b for a world attachment.")
            anchor_b = b.position
        super().__init__(a, b, anchor_a, anchor_b, collide_connected)
        if length is None:
            length = self.anchor_a.distance(self.anchor_b)
        self._length = number(length)
        if self._length <= 0:
            raise ValueError("Use a ball joint for coincident anchors.")

    @property
    def length(self) -> float:
        return self._length

    @property
    def error(self) -> float:
        return abs(self.anchor_a.distance(self.anchor_b) - self._length)


class HingeJoint3D(_AxialJoint):
    """A pivot with one free axis and optional signed limits in degrees."""

    def __init__(
        self,
        a: RigidBody3D,
        b: RigidBody3D | None = None,
        *,
        anchor: Vector3,
        axis: Vector3,
        limits: tuple[float, float] | None = None,
        collide_connected: bool = False,
    ):
        if anchor is None:
            raise TypeError("Expected a world-space anchor.")
        super().__init__(a, b, anchor, None, collide_connected)
        self._bind_axis(axis, limits)

    @property
    def limits(self) -> tuple[float, float] | None:
        return self._limits

    @property
    def angle(self) -> float:
        """Right-handed twist of A relative to B since creation, in degrees."""
        return degrees(self._swing_twist()[1])
