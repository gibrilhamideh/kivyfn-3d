"""Immutable blend trees over named animation sources."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import hypot, isfinite
from numbers import Real

Weights = tuple[tuple[str, float], ...]


def _number(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("Expected a numeric animation parameter.")
    if not isfinite(value):
        raise ValueError("Animation parameters must be finite.")
    return float(value)


def _name(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A blend source or parameter needs a nonempty name.")
    return value


def _duration(value):
    seconds = _number(value)
    if seconds <= 0:
        raise ValueError("A blend cycle needs a positive duration.")
    return seconds


@dataclass(frozen=True, slots=True)
class Blend1D:
    """Linear interpolation between adjacent (threshold, state) samples."""

    parameter: str
    samples: Sequence[tuple[float, str]]
    duration: float = 1.0
    _keys: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self):
        _name(self.parameter)
        pairs = sorted((_number(x), _name(s)) for x, s in self.samples)
        keys = tuple(x for x, _ in pairs)
        if len(keys) < 2 or len(set(keys)) != len(keys):
            raise ValueError("Use at least two distinct blend thresholds.")
        object.__setattr__(self, "duration", _duration(self.duration))
        object.__setattr__(self, "samples", tuple(pairs))
        object.__setattr__(self, "_keys", keys)

    def weights(self, value: float) -> Weights:
        """Return the active source names and weights, clamped at each end."""
        value = _number(value)
        i = bisect_right(self._keys, value)
        if i == 0:
            return ((self.samples[0][1], 1.0),)
        lo, left = self.samples[i - 1]
        if value == lo or i == len(self.samples):
            return ((left, 1.0),)
        hi, right = self.samples[i]
        t = (value - lo) / (hi - lo)
        return ((left, 1 - t), (right, t))


def _area(a, b, x, y):
    return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])


def _triangulate(points):
    # Sorted points arrive on or outside the current convex hull. Join
    # each to the visible edges, keeping collinear boundary samples.
    hull = {(0, 1): None, (1, 0): None}
    faces = []
    for i in range(2, len(points)):
        x, y, _ = points[i]
        visible = []
        for a, b in hull:
            area = _area(points[a], points[b], x, y)
            if area < 0:
                visible.append((a, b))
                faces.append((b, a, i, -area))
        if not visible:
            # The initial points lie on one line. Keep both orientations.
            hull[i - 1, i] = hull[i, i - 1] = None
        for a, b in visible:
            del hull[a, b]
            for edge in ((a, i), (i, b)):
                reverse = edge[1], edge[0]
                if reverse in hull:
                    del hull[reverse]
                else:
                    hull[edge] = None
    if not faces:
        raise ValueError("Blend2D needs non-collinear samples.")
    return tuple(faces), tuple(hull)


@dataclass(frozen=True, slots=True)
class Blend2D:
    """Barycentric interpolation over (x, y, state) samples."""

    x: str
    y: str
    samples: Sequence[tuple[float, float, str]]
    duration: float = 1.0
    _faces: tuple = field(init=False, repr=False)
    _hull: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if _name(self.x) == _name(self.y):
            raise ValueError("Blend2D needs two different parameters.")
        points = tuple(
            sorted(
                (_number(x), _number(y), _name(s)) for x, y, s in self.samples
            )
        )
        keys = {(x, y) for x, y, _ in points}
        if len(points) < 3 or len(keys) != len(points):
            raise ValueError("Use at least three distinct 2D blend points.")
        faces, hull = _triangulate(points)
        object.__setattr__(self, "duration", _duration(self.duration))
        object.__setattr__(self, "samples", points)
        object.__setattr__(self, "_faces", faces)
        object.__setattr__(self, "_hull", hull)

    def weights(self, x: float, y: float) -> Weights:
        """Sample one triangle or project onto the nearest boundary edge."""
        x, y = _number(x), _number(y)
        points = self.samples
        for a, b, c, area in self._faces:
            u = _area(points[b], points[c], x, y) / area
            v = _area(points[c], points[a], x, y) / area
            w = _area(points[a], points[b], x, y) / area
            if min(u, v, w) >= -1e-12:
                terms = ((a, u), (b, v), (c, w))
                total = sum(t for _, t in terms if t > 1e-12)
                return tuple(
                    (points[i][2], t / total) for i, t in terms if t > 1e-12
                )
        best = None
        for a, b in self._hull:
            ax, ay, left = points[a]
            bx, by, right = points[b]
            dx, dy = bx - ax, by - ay
            t = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)
            t = min(1.0, max(0.0, t))
            distance = hypot(x - ax - t * dx, y - ay - t * dy)
            if best is None or distance < best:
                best = distance
                edge = ((left, 1 - t), (right, t))
        return tuple((name, weight) for name, weight in edge if weight > 0)
