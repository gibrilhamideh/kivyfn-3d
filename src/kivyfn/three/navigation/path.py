"""Shared paths measured in the XZ plane and independent travel cursors."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from math import hypot

from kivyfn.three.assets.terrain import Terrain3D
from kivyfn.three.collision.shapes import CapsuleCollider
from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.vector import Vector3


class NavigationPath:
    """Snapshot a route, optionally following the terrain between waypoints."""

    __slots__ = ("_offsets", "_points", "_terrain")

    def __init__(
        self, points: Iterable[Vector3], *, terrain: Terrain3D | None = None
    ):
        if terrain is not None and not isinstance(terrain, Terrain3D):
            raise TypeError("Expected a Terrain3D or None.")
        coords = []
        offsets = []
        distance = 0.0
        for point in points:
            x, y, z = vector(point)
            if terrain is not None:
                y = terrain.sample_height(x, z)
            if coords:
                px, py, pz = coords[-1]
                step = hypot(x - px, z - pz)
                if not step:
                    if y != py:
                        raise ValueError("A path cannot travel vertically.")
                    continue
                distance = number(distance + step)
                if distance == offsets[-1]:
                    raise ValueError("Segment too small for this path length.")
            coords.append((x, y, z))
            offsets.append(distance)
        if not coords:
            raise ValueError("Expected at least one waypoint.")
        self._points = tuple(coords)
        self._offsets = tuple(offsets)
        self._terrain = terrain

    @property
    def points(self) -> tuple[Vector3, ...]:
        return tuple(Vector3(*p) for p in self._points)

    @property
    def length(self) -> float:
        return self._offsets[-1]

    def reversed(self) -> NavigationPath:
        return NavigationPath(reversed(self.points), terrain=self._terrain)

    def _segment(self, distance):
        # Choose the outgoing leg at a corner and the last leg at arrival.
        end = len(self._offsets) - 1
        return bisect_right(self._offsets, distance, hi=end) - 1

    def sample(self, distance: float) -> Vector3:
        """Clamp XZ distance to the path and return a fresh world position."""
        distance = number(distance)
        if distance <= 0:
            return Vector3(*self._points[0])
        if distance >= self.length:
            return Vector3(*self._points[-1])
        i = self._segment(distance)
        start = self._offsets[i]
        t = (distance - start) / (self._offsets[i + 1] - start)
        ax, ay, az = self._points[i]
        bx, by, bz = self._points[i + 1]
        x, z = ax + (bx - ax) * t, az + (bz - az) * t
        if self._terrain is None:
            y = ay + (by - ay) * t
        else:
            y = self._terrain.sample_height(x, z)
        return Vector3(x, y, z)

    def _direction(self, distance):
        if not self.length:
            return Vector3.zero()
        i = self._segment(distance)
        ax, _, az = self._points[i]
        bx, _, bz = self._points[i + 1]
        dx, dz = bx - ax, bz - az
        size = hypot(dx, dz)
        return Vector3(dx / size, 0, dz / size)


def _blocker(a, b, discs):
    """Closest obstructing disc along a swept XZ segment."""
    dx, dz = b.x - a.x, b.z - a.z
    length = dx * dx + dz * dz
    best, nearest = None, 2.0
    for center, radius in discs:
        x, z = center.x - a.x, center.z - a.z
        dot = x * dx + z * dz
        if dot <= 0:
            continue
        t = min(1.0, dot / length)
        if t < nearest and hypot(x - dx * t, z - dz * t) < radius:
            best, nearest = (center, radius), t
    return best


class NavigationAgent:
    """Follow a path at a horizontal speed in world units per second."""

    def __init__(self, path: NavigationPath, *, speed: float = 3.2):
        self.speed = speed
        self.set_path(path)

    def set_path(self, path: NavigationPath) -> None:
        """Start at the first waypoint and preserve the current speed."""
        if not isinstance(path, NavigationPath):
            raise TypeError("Expected a NavigationPath.")
        self._path = path
        self._distance = self._carry = 0.0

    @property
    def path(self) -> NavigationPath:
        return self._path

    @property
    def speed(self) -> float:
        return self._speed

    @speed.setter
    def speed(self, value: float) -> None:
        value = number(value)
        if value < 0:
            raise ValueError("Speed must be nonnegative.")
        self._speed = value

    @property
    def distance(self) -> float:
        return self._distance

    @property
    def position(self) -> Vector3:
        return self._path.sample(self._distance)

    @property
    def direction(self) -> Vector3:
        return self._path._direction(self._distance)

    @property
    def arrived(self) -> bool:
        return self._distance == self._path.length

    def advance(self, dt: float) -> Vector3:
        """Consume a complete step across any number of path segments."""
        dt = number(dt)
        if dt < 0:
            raise ValueError("Elapsed seconds must be nonnegative.")
        if dt and self._speed and not self.arrived:
            # Keep fractional progress when taking many small fixed steps.
            step = self._speed * dt + self._carry
            total = self._distance + step
            self._carry = step - (total - self._distance)
            self._distance = min(total, self._path.length)
        return self.position

    def advance_avoiding(self, dt, grid, obstacles, *, radius):
        """Avoid nearby upright capsules on a single walkable layer.

        Replaces the remaining path on a successful sidestep. Otherwise
        waits before contact. Pass other agents only, in stable order.
        """
        dt, radius = number(dt), number(radius)
        if dt < 0 or radius <= 0:
            raise ValueError("Expected nonnegative time and positive radius.")
        if not dt or not self.speed or self.arrived:
            return self.position
        discs = []
        for body in obstacles:
            if not isinstance(body, CapsuleCollider):
                raise TypeError("Expected capsule obstacles.")
            if body.enabled and not body.is_trigger:
                discs.append((body.center, radius + body.radius))
        if not discs:
            return self.advance(dt)
        start = self.position
        path = self.path
        i = path._segment(self.distance)
        stop = min(path.length, self.distance + self.speed * dt)
        end = min(path._offsets[i + 1], self.distance + 1.4)
        block = _blocker(start, path.sample(end), discs)
        if block and self._bypass(grid, start, block, discs, i):
            # Both bypass segments were checked. Never skip past them
            # into an unchecked segment after a long frame.
            return self.advance(min(dt, self.path._offsets[1] / self.speed))
        a = start
        while True:
            last = min(path._offsets[i + 1], stop)
            b = path.sample(last)
            if _blocker(a, b, discs):
                return start
            if last >= stop:
                return self.advance(dt)
            i += 1
            a = b

    def _bypass(self, grid, start, block, discs, index):
        center, radius = block
        direction = self.direction
        right = Vector3(-direction.z, 0, direction.x)
        path = self.path
        ahead = min(path._offsets[index + 1], self.distance + 3.0)
        end = path.sample(ahead)
        # Prefer passing on the right. When already close, step
        # perpendicular to the blocker before turning back to the route.
        along = (center - start).dot(direction)
        bend = start + direction * max(0, along - radius)
        for side in (1, -1):
            offset = right * (side * (radius + 0.32))
            entry = bend + offset
            exit_point = start + direction * (along + radius) + offset
            route = [start, entry, exit_point, end]
            if all(
                grid.can_travel(a, b) and not _blocker(a, b, discs)
                for a, b in zip(route, route[1:])
            ):
                tail = path._segment(ahead) + 1
                route.extend(path.points[tail:])
                self.set_path(NavigationPath(route, terrain=path._terrain))
                return True
        return False
