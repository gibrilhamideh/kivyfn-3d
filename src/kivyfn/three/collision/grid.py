"""Sparse world cells for local queries, with a bounded large-object path."""

from itertools import product
from math import ceil, floor, ulp

_MAX_CELLS = 256


def _span(bounds, size, pad=0.0):
    # Moving proxies compute these limits for both placement and queries.
    (a, b, c), (d, e, f) = bounds
    x = floor((a - pad) / size)
    y = floor((b - pad) / size)
    z = floor((c - pad) / size)
    i = floor((d + pad) / size)
    j = floor((e + pad) / size)
    k = floor((f + pad) / size)
    if (i - x + 1) * (j - y + 1) * (k - z + 1) > _MAX_CELLS:
        return None
    return range(x, i + 1), range(y, j + 1), range(z, k + 1)


class SpatialHash:
    def __init__(self, size):
        self.size = size
        self.cells = {}
        self.large = set()
        self.reach = 0.0

    def _insert(self, shape, span):
        if span is None:
            self.large.add(shape)
            return
        for key in product(*span):
            self.cells.setdefault(key, set()).add(shape)
        # Conservative even after removal. Limits work for infinite rays.
        for axis in span:
            bound = max(abs(axis.start), abs(axis.stop)) * self.size
            self.reach = max(self.reach, bound)

    def _remove(self, shape, span):
        if span is None:
            self.large.remove(shape)
            return
        for key in product(*span):
            bucket = self.cells[key]
            bucket.remove(shape)
            if not bucket:
                del self.cells[key]
        if not self.cells:
            self.reach = 0.0

    def add(self, shape):
        self._insert(shape, _span(shape._bounds, self.size))

    def discard(self, shape):
        self._remove(shape, _span(shape._bounds, self.size))

    def move(self, shape, bounds):
        if shape._bounds == bounds:
            return
        before = _span(shape._bounds, self.size)
        after = _span(bounds, self.size)
        if before != after:
            self._remove(shape, before)
            self._insert(shape, after)

    def _collect(self, found, span):
        for key in product(*span):
            bucket = self.cells.get(key)
            if bucket:
                found.update(bucket)

    def overlap(self, bounds):
        low, high = bounds
        pad = 16 * ulp(max(self.size, *map(abs, low), *map(abs, high)))
        span = _span(bounds, self.size, pad)
        if span is None:
            return None
        found = self.large.copy()
        self._collect(found, span)
        return found

    def ray(self, origin, direction, distance, extents=None):
        # Cover the segment with short closed boxes. This also includes
        # tangencies at grid corners where several cell faces meet.
        found = self.large.copy()
        if not self.cells:
            return found
        # At least one unit direction component exceeds 1/2 in magnitude.
        reach = self.reach + (max(extents) if extents else 0)
        distance = min(distance, 2 * (max(map(abs, origin)) + reach))
        steps = max(1, ceil(distance / (2 * self.size)))
        if steps > _MAX_CELLS:
            return None
        # Normalizing a ray can round its endpoint just outside a cell.
        scale = max(distance, *map(abs, origin))
        if extents:
            scale = max(self.size, scale, *extents)
        pad = 16 * ulp(scale)
        start = origin
        for step in range(1, steps + 1):
            t = distance if step == steps else distance * step / steps
            end = tuple(o + d * t for o, d in zip(origin, direction))
            low = tuple(map(min, start, end))
            high = tuple(map(max, start, end))
            if extents:
                low = tuple(a - b for a, b in zip(low, extents))
                high = tuple(a + b for a, b in zip(high, extents))
            span = _span((low, high), self.size, pad)
            if span is None:
                return None
            self._collect(found, span)
            start = end
        return found
