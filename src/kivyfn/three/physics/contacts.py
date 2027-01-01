"""Projected contact impulses, independent of position repair."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot, sqrt

from kivyfn.three.collision.shapes import ShapeCollider, SphereCollider
from kivyfn.three.collision.sweep import penetration
from kivyfn.three.math.vector import Vector3

from .joint_solver import JointSolver


@dataclass(frozen=True, slots=True)
class PhysicsContact3D:
    """Snapshot at detection. Impulses act on the first collider."""

    collider: SphereCollider
    other: ShapeCollider
    normal: Vector3
    point: Vector3
    depth: float
    impulse: float
    friction_impulse: Vector3 = field(default_factory=Vector3.zero)


class _Side:
    """Linear and angular response to a unit impulse along one axis."""

    def __init__(self, body, axis, point):
        self.body = body
        self.origin = body._position
        self.linear = axis * body._inv_mass
        self.arm = (point - self.origin).cross(axis)
        self.spin = body._inverse_inertia(self.arm)
        self.weight = body._inv_mass + self.spin.dot(self.arm)

    def speed(self, axis):
        body = self.body
        return body._velocity.dot(axis) + body._momentum.dot(self.spin)

    def push(self, impulse):
        self.body._velocity += self.linear * impulse
        self.body._momentum += self.arm * impulse


class _Axis:
    def __init__(self, first, second, axis, point):
        self.axis = axis
        self.first = _Side(first, axis, point)
        self.second = _Side(second, axis, point) if second else None
        self.weight = self.first.weight
        if self.second:
            self.weight += self.second.weight
        self.impulse = 0.0

    def speed(self):
        speed = self.first.speed(self.axis)
        if self.second:
            speed -= self.second.speed(self.axis)
        return speed

    def apply(self, target):
        change = target - self.impulse
        if change:
            self.impulse = target
            self.first.push(change)
            if self.second:
                self.second.push(-change)
        return bool(change)


class _Friction:
    """Solve both tangents together under a single Coulomb limit."""

    def __init__(self, first, second, normal, point, coefficient):
        self.coefficient = coefficient
        x, y, z = normal
        tangent = Vector3(-y, x, 0) if abs(x) > abs(z) else Vector3(0, -z, y)
        u = tangent.normalize()
        a = self.a = _Axis(first, second, u, point)
        b = self.b = _Axis(first, second, normal.cross(u), point)

        # The largest eigenvalue of the 2x2 inverse effective mass bounds
        # a projected step even when a compound couples the two tangents.
        coupling = a.first.spin.dot(b.first.arm)
        if second:
            coupling += a.second.spin.dot(b.second.arm)
        span = hypot(a.weight - b.weight, 2 * coupling)
        self.scale = 2 / (a.weight + b.weight + span)

    def solve(self, normal_impulse):
        a, b = self.a, self.b
        u = a.impulse - a.speed() * self.scale
        v = b.impulse - b.speed() * self.scale
        limit = self.coefficient * normal_impulse
        length = hypot(u, v)
        if length > limit:
            factor = limit / length
            u *= factor
            v *= factor
        return a.apply(u) | b.apply(v)

    def vector(self):
        return self.a.axis * self.a.impulse + self.b.axis * self.b.impulse


class _Constraint:
    def __init__(self, first, second, a, b, depth, normal, threshold):
        self.a = a
        self.b = b
        self.depth = depth
        # A tiny contact tolerance avoids opening a round-off gap between
        # two resting spheres when projecting their positions.
        self.slop = 1e-10 * min(a.radius, b.radius) if second else 0.0
        self.normal = n = Vector3(*normal)
        # Use one shared point so friction also conserves angular momentum.
        sink = depth if second is None else depth * 0.5
        self.point = a.center + n * (sink - a.radius)
        self.axis = _Axis(first, second, n, self.point)
        self.translation = first._inv_mass
        friction = first.friction
        bounce = first.restitution
        if second:
            self.translation += second._inv_mass
            friction = sqrt(friction * second.friction)
            bounce = max(bounce, second.restitution)
        self.friction = None
        if friction:
            self.friction = _Friction(first, second, n, self.point, friction)
        # Sample before any solver pass. Reapplying restitution to the
        # updated speed would erase the rebound in the second iteration.
        self.approach = -self.axis.speed()
        self.rebound = 0.0
        if self.approach > threshold:
            self.rebound = bounce * self.approach

    def solve(self):
        axis = self.axis
        delta = (self.rebound - axis.speed()) / axis.weight
        changed = axis.apply(max(0.0, axis.impulse + delta))
        if self.friction:
            changed |= self.friction.solve(axis.impulse)

        # Project only the unsatisfied depth. Contacts sharing a normal
        # must not push the same compound out once per sphere.
        a, b = axis.first, axis.second
        offset = a.body._position - a.origin
        if b:
            offset -= b.body._position - b.origin
        depth = self.depth - self.slop - offset.dot(self.normal)
        if depth > 0:
            shift = depth / self.translation
            a.body._position += a.linear * shift
            if b:
                b.body._position -= b.linear * shift
        return changed or depth > 0

    def snapshot(self):
        return PhysicsContact3D(
            self.a,
            self.b,
            self.normal,
            self.point,
            self.depth,
            self.axis.impulse,
            self.friction.vector() if self.friction else Vector3.zero(),
        )


def _pairs(world):
    index = world.collisions
    optimized = world.optimize_collisions
    for a, body in world._owners.items():
        if body.sleeping or not a.enabled or a.is_trigger:
            continue
        if optimized:
            # Discard excluded pairs before geometry work. Penetration
            # already includes touches, even on terrain triangles.
            targets = index._nearby(a, body.layer_mask, False, a)
        else:
            targets = index.overlap(
                a, layer_mask=body.layer_mask, include_triggers=False
            )
        order = world._order[body]
        layer = 1 << a.layer
        hits = []
        for b in targets:
            other = world._owners.get(b)
            if other is not None:
                if world._order[other] <= order and not other.sleeping:
                    continue
                if not (other.layer_mask & layer):
                    continue
                if world._excluded and (body, other) in world._excluded:
                    continue
            hit = penetration(a, b)
            if hit is not None:
                hits.append((body, other, a, b, *hit))
        if optimized and len(hits) > 1:
            # Always solve in registration order, independent of grid order.
            hits.sort(key=lambda pair: index._order[pair[3]])
        yield from hits


def resolve(world):
    # If a sleeper was hit, collect again in registration order so the
    # woken group's contacts with its supports participate immediately.
    while True:
        pairs = list(_pairs(world))
        woke = False
        for _, other, *_ in pairs:
            if other and other.sleeping:
                other.wake_up()
                woke = True
        if not woke:
            break
    previous = world._support_impulses
    world._support_impulses = {}
    joints = [
        JointSolver(joint)
        for joint in world._joints
        if not joint.body_a.sleeping
    ]
    if not pairs and not joints:
        return ()
    contacts = [_Constraint(*p, world.restitution_threshold) for p in pairs]
    # Warm-start persistent support loads only. Keep fast impacts and
    # adaptive substeps out of the cache. Each solver pass can release
    # a cached impulse if that support is no longer needed.
    resting = []
    speed = 2 * world._gravity.length * world.fixed_dt
    if speed and len(contacts) > 1 and world.last_substeps == 1:
        for contact in contacts:
            if contact.rebound or abs(contact.approach) > speed:
                continue
            key = contact.a, contact.b
            resting.append((key, contact))
            cached = previous.get(key)
            if cached and cached[0].dot(contact.normal) > 0.999:
                contact.axis.apply(cached[1])

    for _ in range(world.iterations):
        changed = False
        for contact in contacts:
            changed |= contact.solve()
        for joint in joints:
            changed |= joint.solve()
        if not changed:
            break
    for key, contact in resting:
        if contact.axis.impulse and abs(contact.axis.speed()) <= speed:
            value = contact.normal.copy(), contact.axis.impulse
            world._support_impulses[key] = value

    moved = {}
    for contact in contacts:
        for side in (contact.axis.first, contact.axis.second):
            if side is not None and side.body._position is not side.origin:
                moved[side.body] = None
    for solver in joints:
        moved[solver.joint.body_a] = None
        if solver.joint.body_b is not None:
            moved[solver.joint.body_b] = None
    for body in moved:
        body._sync()
    return tuple(contact.snapshot() for contact in contacts)
