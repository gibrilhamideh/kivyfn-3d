"""Fixed-step rigid-body simulation, independent of the scene and clock."""

from __future__ import annotations

from math import ceil, floor, pi, ulp
from typing import TypeVar

from kivyfn.three.collision import CollisionWorld3D
from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.vector import Vector3

from .body import RigidBody3D, _nonnegative
from .contacts import PhysicsContact3D, resolve
from .joints import BallJoint3D, HingeJoint3D, _Joint
from .sleeping import settle, support_state


_J = TypeVar("_J", bound=_Joint)


def _count(value):
    if type(value) is not int or value < 1:
        raise ValueError("Expected a positive integer.")
    return value


class PhysicsWorld3D:
    """Integrate explicitly added bodies against a shared collision index."""

    def __init__(
        self,
        collisions: CollisionWorld3D | None = None,
        *,
        gravity: Vector3 | None = None,
        fixed_dt: float = 1 / 120,
        max_steps: int = 8,
        iterations: int = 6,
        max_substeps: int = 16,
        restitution_threshold: float = 0.5,
        sleep_time: float = 0.5,
        sleep_linear_threshold: float = 0.02,
        sleep_angular_threshold: float = 0.05,
        optimize_collisions: bool = True,
    ):
        if collisions is None:
            collisions = CollisionWorld3D()
        if not isinstance(collisions, CollisionWorld3D):
            raise TypeError("Expected a CollisionWorld3D.")
        if not isinstance(optimize_collisions, bool):
            raise TypeError("optimize_collisions must be a bool.")
        self._optimize_collisions = optimize_collisions
        self._support_revision = None
        self._collisions = collisions
        self._order = {}
        self.gravity = Vector3(0, -9.81, 0) if gravity is None else gravity
        self._fixed_dt = number(fixed_dt)
        if self._fixed_dt <= 0:
            raise ValueError("fixed_dt must be positive.")
        self._max_steps = _count(max_steps)
        self._iterations = _count(iterations)
        self._max_substeps = _count(max_substeps)
        self._restitution_threshold = _nonnegative(
            restitution_threshold, "restitution_threshold"
        )
        quiet = _nonnegative(sleep_time, "sleep_time")
        self._sleep_ticks = max(1, ceil(quiet / self._fixed_dt))
        linear = _nonnegative(sleep_linear_threshold, "sleep_linear_threshold")
        angular = _nonnegative(
            sleep_angular_threshold, "sleep_angular_threshold"
        )
        self._linear_limit_sq = linear**2
        self._angular_limit_sq = angular**2
        self._owners = {}
        self._joints = {}
        self._excluded = {}
        self._next = 0
        self._elapsed = 0.0
        self.dropped_time = 0.0
        self.last_substeps = 0
        self.contacts: tuple[PhysicsContact3D, ...] = ()

    @property
    def collisions(self) -> CollisionWorld3D:
        return self._collisions

    @property
    def optimize_collisions(self) -> bool:
        """Use single-pass contact detection and reuse unchanged supports."""
        return self._optimize_collisions

    @property
    def bodies(self) -> tuple[RigidBody3D, ...]:
        return tuple(self._order)

    @property
    def joints(self) -> tuple[_Joint, ...]:
        """Registered joints in solver order."""
        return tuple(self._joints)

    def _change_joint(self, joint, delta):
        a, b = joint.body_a, joint.body_b
        a.wake_up()
        if b is not None:
            b.wake_up()
            if not joint.collide_connected:
                # Keep the pair excluded until the last such joint leaves.
                for pair in ((a, b), (b, a)):
                    count = self._excluded.get(pair, 0) + delta
                    if count:
                        self._excluded[pair] = count
                    else:
                        del self._excluded[pair]
        self._support_impulses.clear()
        self.contacts = ()

    def add_joint(self, joint: _J) -> _J:
        """Bind endpoints already registered in this world."""
        if not isinstance(joint, _Joint):
            raise TypeError("Expected a rigid joint.")
        if joint._world is not None:
            raise ValueError("Joint already belongs to a simulation.")
        for body in (joint.body_a, joint.body_b):
            if body is not None and body._world is not self:
                raise ValueError("Add both bodies to this world first.")
        self._change_joint(joint, 1)
        self._joints[joint] = None
        joint._world = self
        return joint

    def remove_joint(self, joint: _Joint) -> None:
        """Release a constraint without changing the endpoint velocities."""
        if joint not in self._joints:
            raise ValueError("Joint is not in this simulation.")
        self._change_joint(joint, -1)
        del self._joints[joint]
        joint._world = None

    @property
    def gravity(self) -> Vector3:
        return self._gravity.copy()

    @gravity.setter
    def gravity(self, value: Vector3):
        self._gravity = Vector3(*vector(value))
        self._support_impulses = {}
        for body in self._order:
            body.wake_up()

    @property
    def restitution_threshold(self) -> float:
        return self._restitution_threshold

    @property
    def fixed_dt(self) -> float:
        return self._fixed_dt

    @property
    def iterations(self) -> int:
        return self._iterations

    def add(self, body: RigidBody3D) -> RigidBody3D:
        """Register the entire compound or leave the index unchanged."""
        if not isinstance(body, RigidBody3D):
            raise TypeError("Expected a RigidBody3D.")
        if body._world is not None:
            raise ValueError("Body already belongs to a simulation.")
        if any(s._world is not None for s in body.colliders):
            raise ValueError("Collider already belongs to a world.")
        body._sync()
        for shape in body.colliders:
            self.collisions.add(shape)
            self._owners[shape] = body
        self._order[body] = self._next
        self._next += 1
        body._world = self
        return body

    def remove(self, body: RigidBody3D):
        """Preserve velocity while removing the body and queued forces."""
        if body not in self._order:
            raise ValueError("Body is not in this simulation.")
        for joint in self.joints:
            if body is joint.body_a or body is joint.body_b:
                self.remove_joint(joint)
        body.wake_up()
        for shape in body.colliders:
            if shape._world is self.collisions:
                self.collisions.remove(shape)
            del self._owners[shape]
        del self._order[body]
        body._world = None
        body.clear_forces()
        self._support_impulses.clear()
        self.contacts = ()

    def clear(self):
        """Reset the simulation. Leave external static colliders registered."""
        for body in self.bodies:
            self.remove(body)
        self._next = self.last_substeps = 0
        self._elapsed = self.dropped_time = 0.0

    def step(self) -> None:
        """Advance exactly one fixed tick, consuming pending forces once."""
        if any(s._world is not self.collisions for s in self._owners):
            raise RuntimeError("Remove moving bodies via PhysicsWorld3D.")
        dt = self._fixed_dt
        slices = 1
        # Edits to the shared index between steps can remove a support,
        # even when the collider stays in the same grid cell.
        changed = self._support_revision != self.collisions._revision
        if changed or not self._optimize_collisions:
            for body in self._order:
                if not body.sleeping:
                    continue
                if support_state(self, body) != body._support:
                    body.wake_up()
        for body in self._order:
            if body.sleeping:
                continue
            body._kick(dt, self._gravity)
            # Limit typical motion to half a sphere radius per collision
            # check. The hard cap bounds work even for extreme impulses.
            speed = body._velocity.length
            spin = 0.0
            if len(body.colliders) > 1:
                spin = body.angular_velocity.length
            for part, offset in zip(body.colliders, body._offsets):
                travel = dt * (speed + spin * offset.length)
                slices = max(slices, ceil(2 * travel / part.radius))
        limited = [
            j for j in self._joints
            if not j.body_a.sleeping and (
                (isinstance(j, HingeJoint3D) and j.limits is not None)
                or (isinstance(j, BallJoint3D) and j.axis is not None)
            )
        ]
        for joint in limited:
            a, b = joint.body_a, joint.body_b
            relative = a.angular_velocity
            if b is not None:
                relative -= b.angular_velocity
            # A spinning sphere can cross a stop without linear travel.
            slices = max(slices, ceil(relative.length * dt / (pi / 2)))
        slices = self.last_substeps = min(slices, self._max_substeps)
        events = []
        for _ in range(slices):
            for joint in limited:
                joint._previous = joint._swing_twist()[1]
            for body in self._order:
                if not body.sleeping:
                    body._drift(dt / slices)
            contacts = resolve(self)
            events.extend(contacts)
        settle(self, contacts)
        self.contacts = tuple(events)
        # Only our moving bodies changed during the step. Impacts already
        # wake sleeping groups in resolve(), independent of this stamp.
        self._support_revision = self.collisions._revision

    def advance(self, dt: float) -> int:
        """Consume elapsed seconds. Return the number of fixed ticks run."""
        dt = number(dt)
        if dt < 0:
            raise ValueError("Elapsed time cannot be negative.")
        elapsed = self._elapsed + dt
        ticks = elapsed / self._fixed_dt
        whole = floor(ticks + 4 * ulp(ticks))
        count = min(whole, self._max_steps)
        self._elapsed = max(0.0, elapsed - whole * self._fixed_dt)
        self.dropped_time += (whole - count) * self._fixed_dt
        if count == 1:
            self.step()
            return 1
        events = []
        for _ in range(count):
            self.step()
            events.extend(self.contacts)
        self.contacts = tuple(events)
        return count
