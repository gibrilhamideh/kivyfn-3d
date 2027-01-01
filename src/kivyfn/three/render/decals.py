"""Bounded world-space projectors for opaque and masked PBR receivers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..math._validation import number, vector
from ..math.vector import Vector3

_LIMIT = 16


@dataclass(frozen=True, slots=True)
class _Mark:
    center: tuple
    right: tuple
    forward: tuple
    normal: tuple
    expiry: float


class DecalField:
    """One independently aged group of oriented rectangular projections."""

    def __init__(self, capacity: int = 16, *, lifetime=12.0, fade=4.0):
        if type(capacity) is not int or not 1 <= capacity <= _LIMIT:
            raise ValueError("Expected a capacity from 1 to 16.")
        self._lifetime = number(lifetime)
        self._fade = number(fade)
        if self._lifetime <= 0 or not 0 <= self._fade <= self._lifetime:
            raise ValueError("Expected positive lifetime and fade within it.")
        self._marks = deque(maxlen=capacity)
        self._time = 0.0
        self._rows = None

    @property
    def active_count(self) -> int:
        return len(self._marks)

    def clear(self) -> None:
        self._marks.clear()
        self._time = 0.0
        self._rows = None

    def add(
        self,
        center: Vector3,
        *,
        width: float,
        length: float,
        depth: float = 0.1,
        normal: Vector3 | None = None,
        forward: Vector3 | None = None,
        kind: int = 0,
    ) -> None:
        """Stamp a full width and length with depth on each side of center."""
        x, y, z = vector(center)
        w, h, d = number(width), number(length), number(depth)
        if min(w, h, d) < 1e-5:
            raise ValueError("Decal dimensions must be at least 1e-5.")
        if type(kind) is not int or not 0 <= kind <= 255:
            raise ValueError("Expected a mask index from 0 to 255.")
        up = Vector3(0, 1, 0) if normal is None else Vector3(*vector(normal))
        up = up.normalize()
        if forward is None:
            axis = Vector3(0, 0, -1) if abs(up.z) < 0.99 else Vector3(0, 1, 0)
        else:
            axis = Vector3(*vector(forward)).normalize()
        right = axis.cross(up).normalize()
        if right.length_sq < 0.5:
            raise ValueError("Expected nonzero, nonparallel directions.")
        along = up.cross(right)
        bound = number(0.25 * (w * w + h * h) + d * d)
        self._marks.append(
            _Mark(
                (x, y, z, bound),
                (*right.scale(1 / w), d),
                (*along.scale(1 / h), float(kind)),
                tuple(up),
                self._time + self._lifetime,
            )
        )
        self._rows = None

    def tick(self, dt: float) -> None:
        """Advance in seconds. A larger step accelerates the whole field."""
        elapsed = number(dt)
        if elapsed < 0:
            raise ValueError("Expected nonnegative elapsed time.")
        if not self._marks or not elapsed:
            return
        self._time += elapsed
        while self._marks and self._marks[0].expiry <= self._time + 1e-10:
            self._marks.popleft()
            self._rows = None
        if not self._marks:
            self._time = 0.0

    def apply(self, stage) -> None:
        """Upload changed poses and a single clock for continuous fading."""
        if not getattr(stage.shader, "decals", False):
            raise ValueError("Enable decals on the receiving PBR shader.")

        def send(name, value):
            if stage.uniforms.get(name) != value:
                stage.apply_uniform(name, value)

        send("kfn_decal_count", self.active_count)
        if not self._marks:
            return
        if self._rows is None:
            self._epoch = self._time
            rows = []
            for mark in self._marks:
                rows.extend([list(mark.center), list(mark.right)])
                rows.append(list(mark.forward))
                rows.append([*mark.normal, mark.expiry - self._epoch])
            rows.extend([0.0] * 4 for _ in range(4 * _LIMIT - len(rows)))
            self._rows = rows
            centers = [m.center for m in self._marks]
            pad = max(c[3] for c in centers) ** 0.5
            xs, _, zs, _ = zip(*centers)
            self._bounds = [
                min(xs) - pad, min(zs) - pad, max(xs) + pad, max(zs) + pad
            ]
        send("kfn_decal_bounds", self._bounds)
        send("kfn_decals", self._rows)
        oldest = self._marks[0].expiry - self._epoch
        clock = max(oldest - self._fade, self._time - self._epoch)
        send("kfn_decal_clock", [clock, self._fade])
