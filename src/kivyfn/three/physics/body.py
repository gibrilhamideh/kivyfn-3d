"""Rigid motion about the center of mass of one or more solid spheres."""

from __future__ import annotations

from collections.abc import Iterable
from math import cos, exp, hypot, sin

import numpy as np

from kivyfn.three.collision import SphereCollider
from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3


def _nonnegative(value, name):
    value = number(value)
    if value < 0:
        raise ValueError(f"{name} cannot be negative.")
    return value


def _properties(parts, mass):
    if len(parts) == 1:
        sphere = parts[0]
        moment = 0.4 * mass * sphere.radius**2
        return sphere.center, (Vector3.zero(),), moment, 1.0 / moment

    # Uniform density. Overlapping primitives contribute independently.
    radii = np.array([part.radius for part in parts])
    centers = np.array([tuple(part.center) for part in parts])
    weights = (radii / radii.max()) ** 3
    weights /= weights.sum()
    center = weights @ centers
    offsets = centers - center
    moment = np.zeros((3, 3))
    for r, m, d in zip(radii, mass * weights, offsets):
        moment += m * ((0.4 * r * r + d @ d) * np.eye(3) - np.outer(d, d))
    try:
        inverse = np.linalg.inv(moment)
    except np.linalg.LinAlgError as error:
        raise ValueError("Degenerate inertia tensor.") from error
    if not np.isfinite(inverse).all():
        raise ValueError("Invalid inverse inertia.")
    return (
        Vector3(*center.tolist()),
        tuple(Vector3(*row) for row in offsets.tolist()),
        tuple(Vector3(*row) for row in moment.tolist()),
        tuple(Vector3(*row) for row in inverse.tolist()),
    )


def _turn(rotation, omega, dt):
    speed = hypot(*omega)
    if not speed:
        return rotation
    half = 0.5 * dt * speed
    axis = omega * (sin(half) / speed)
    return (Quaternion(*axis, cos(half)) * rotation).normalize()


def _transform(tensor, rotation, value):
    if isinstance(tensor, float):
        return value * tensor
    local = rotation.conjugate().rotate_vector(value)
    x, y, z = tensor
    result = Vector3(x.dot(local), y.dot(local), z.dot(local))
    return rotation.rotate_vector(result)


class RigidBody3D:
    """Moving spheres and compounds with world-space points and vectors."""

    def __init__(
        self,
        collider: SphereCollider | Iterable[SphereCollider],
        *,
        mass: float = 1.0,
        velocity: Vector3 | None = None,
        angular_velocity: Vector3 | None = None,
        layer_mask: int = -1,
        friction: float = 0.0,
        restitution: float = 0.0,
        linear_damping: float = 0.0,
        angular_damping: float = 0.0,
        allow_sleep: bool = True,
    ):
        if isinstance(collider, SphereCollider):
            parts = (collider,)
        elif isinstance(collider, Iterable):
            parts = tuple(collider)
        else:
            raise TypeError("Expected a sphere or an iterable of spheres.")
        if not parts or not all(isinstance(p, SphereCollider) for p in parts):
            raise TypeError("A moving body requires sphere colliders.")
        if len(set(parts)) != len(parts):
            raise ValueError("Each collider must be distinct.")
        if any(part._world is not None for part in parts):
            raise ValueError("Use unregistered colliders for moving bodies.")
        self._colliders = parts
        self._mass = number(mass)
        if self._mass < float(np.finfo(np.float32).smallest_subnormal):
            raise ValueError("Expected a positive float32 mass.")
        self._inv_mass = 1.0 / self._mass
        self._friction = _nonnegative(friction, "friction")
        self._restitution = _nonnegative(restitution, "restitution")
        if self._restitution > 1:
            raise ValueError("restitution cannot exceed one.")
        self._linear_damping = _nonnegative(linear_damping, "linear_damping")
        self._angular_damping = _nonnegative(
            angular_damping, "angular_damping"
        )
        if not isinstance(allow_sleep, bool):
            raise TypeError("allow_sleep must be a bool.")
        self._allow_sleep = allow_sleep
        self._island = ()
        self._support = ()
        self._quiet_ticks = 0
        self.layer_mask = layer_mask
        state = _properties(parts, self._mass)
        self._position, self._offsets, self._inertia, self._inverse = state
        self._rotation = Quaternion.identity()
        self.velocity = Vector3.zero() if velocity is None else velocity
        self._momentum = Vector3.zero()
        if angular_velocity is not None:
            self.angular_velocity = angular_velocity
        self.clear_forces()
        self._world = None

    @property
    def colliders(self) -> tuple[SphereCollider, ...]:
        return self._colliders

    @property
    def mass(self) -> float:
        return self._mass

    @property
    def friction(self) -> float:
        return self._friction

    @property
    def restitution(self) -> float:
        return self._restitution

    @property
    def linear_damping(self) -> float:
        return self._linear_damping

    @property
    def angular_damping(self) -> float:
        return self._angular_damping

    @property
    def allow_sleep(self) -> bool:
        return self._allow_sleep

    @property
    def sleeping(self) -> bool:
        """True while this body's contact group is at rest."""
        return bool(self._island)

    def wake_up(self) -> None:
        """Wake the entire resting group, including bodies stacked on top."""
        self._quiet_ticks = 0
        for body in self._island:
            body._island = ()
            body._support = ()
            body._quiet_ticks = 0

    @property
    def layer_mask(self) -> int:
        return self._layer_mask

    @layer_mask.setter
    def layer_mask(self, value: int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("Expected an integer layer mask.")
        self._layer_mask = value
        self.wake_up()

    @property
    def position(self) -> Vector3:
        return self._position.copy()

    @position.setter
    def position(self, value: Vector3):
        self._check_registration()
        self._position = Vector3(*vector(value))
        self.wake_up()
        self._sync()

    @property
    def rotation(self) -> Quaternion:
        return self._rotation.copy()

    @rotation.setter
    def rotation(self, value: Quaternion):
        if not isinstance(value, Quaternion):
            raise TypeError("Expected a Quaternion.")
        norm = hypot(*(number(c) for c in value))
        if not norm:
            raise ValueError("Rotation cannot be a zero quaternion.")
        self._check_registration()
        self._rotation = Quaternion(*(float(c) / norm for c in value))
        self.wake_up()
        self._sync()

    @property
    def velocity(self) -> Vector3:
        return self._velocity.copy()

    @velocity.setter
    def velocity(self, value: Vector3):
        self._velocity = Vector3(*vector(value))
        self.wake_up()

    @property
    def angular_velocity(self) -> Vector3:
        """World angular velocity in radians per second."""
        return self._inverse_inertia(self._momentum)

    @angular_velocity.setter
    def angular_velocity(self, value: Vector3):
        omega = Vector3(*vector(value))
        self._momentum = _transform(self._inertia, self._rotation, omega)
        self.wake_up()

    def _inverse_inertia(self, value):
        return _transform(self._inverse, self._rotation, value)

    def apply_impulse(self, impulse: Vector3, *, point: Vector3 | None = None):
        """Change momentum immediately, by default at the mass center."""
        impulse = Vector3(*vector(impulse))
        if point is not None:
            arm = Vector3(*vector(point)) - self._position
            self._momentum += arm.cross(impulse)
        if impulse.length_sq:
            self.wake_up()
            self._velocity += impulse * self._inv_mass

    def apply_force(self, force: Vector3, *, point: Vector3 | None = None):
        """Accumulate a force for the next fixed step."""
        force = Vector3(*vector(force))
        if point is not None:
            arm = Vector3(*vector(point)) - self._position
            self._torque += arm.cross(force)
        if force.length_sq:
            self.wake_up()
            self._force += force

    def apply_torque(self, torque: Vector3):
        """Accumulate world-space torque for the next fixed step."""
        torque = Vector3(*vector(torque))
        if torque.length_sq:
            self.wake_up()
            self._torque += torque

    def clear_forces(self):
        self._force = Vector3.zero()
        self._torque = Vector3.zero()

    def _check_registration(self):
        index = self._world.collisions if self._world is not None else None
        if any(shape._world is not index for shape in self._colliders):
            raise RuntimeError("Unexpected collider registration.")

    def _sync(self):
        if len(self._colliders) == 1:
            self._colliders[0].center = self._position
            return
        for shape, offset in zip(self._colliders, self._offsets):
            arm = self._rotation.rotate_vector(offset)
            shape.center = self._position + arm

    def _kick(self, dt, gravity):
        self._velocity += (gravity + self._force * self._inv_mass) * dt
        self._momentum += self._torque * dt
        if self._linear_damping:
            self._velocity *= exp(-self._linear_damping * dt)
        if self._angular_damping:
            self._momentum *= exp(-self._angular_damping * dt)
        self.clear_forces()

    def _drift(self, dt):
        self._position += self._velocity * dt
        if self._momentum.length_sq:
            # Evaluate angular velocity at the midpoint while conserving
            # world angular momentum even for asymmetric compounds.
            mid = _turn(self._rotation, self.angular_velocity, dt * 0.5)
            omega = _transform(self._inverse, mid, self._momentum)
            self._rotation = _turn(self._rotation, omega, dt)
        self._sync()
