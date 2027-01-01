"""Conservative navigation cells for a single terrain height field."""

from __future__ import annotations

from collections.abc import Iterable
from math import ceil, radians, tan, ulp

import numpy as np
from numpy.typing import NDArray

from kivyfn.three.assets.terrain import Terrain3D
from kivyfn.three.collision.shapes import (
    BoxCollider,
    CapsuleCollider,
    ShapeCollider,
    SphereCollider,
)
from kivyfn.three.collision.terrain import TerrainCollider

_PRIMITIVES = (BoxCollider, SphereCollider, CapsuleCollider)


def _span(edges, center, half, radius):
    """Find the closed cells within reach and their gap to the shape core."""
    # Include contacts on either side of an exact grid line. Allow for
    # rounding when adding a small shape or cell size to a world position.
    scale = max(abs(edges[0]), abs(edges[-1]), abs(center), half, radius)
    half += 8 * ulp(scale)
    reach = half + radius
    first = max(0, edges.searchsorted(center - reach) - 1)
    stop = min(len(edges) - 1, edges.searchsorted(center + reach, "right"))
    left = edges[first:stop] - center
    right = center - edges[first + 1 : stop + 1]
    gap = np.maximum(0, np.maximum(left, right) - half)
    return slice(first, stop), gap


def bake(
    terrain: Terrain3D,
    obstacles: Iterable[ShapeCollider],
    radius: float,
    height: float,
    slope_limit: float,
) -> NDArray[np.bool_]:
    """Return a mask indexed by [z, x] for an upright cylindrical agent."""
    step = terrain.cell_size
    h = terrain.heights
    a, b = h[:-1, :-1], h[:-1, 1:]
    c, d = h[1:, :-1], h[1:, 1:]
    # Both triangle gradients must meet the limit, including at equality.
    rise = step * tan(radians(slope_limit)) * (1 + 8 * ulp(1.0))
    clear = np.hypot(b - a, c - a) <= rise
    clear &= np.hypot(d - c, d - b) <= rise
    if radius:
        border = ceil(radius / step)
        clear[:border] = clear[-border:] = False
        clear[:, :border] = clear[:, -border:] = False

    ox, oy, oz = terrain.origin
    xs = ox + np.arange(terrain.columns) * step
    zs = oz + np.arange(terrain.rows) * step
    # Height extrema occur at the corners. The interval encloses the body
    # everywhere in the cell, including across the shared diagonal.
    floor = oy + np.minimum(np.minimum(a, b), np.minimum(c, d))
    top = oy + np.maximum(np.maximum(a, b), np.maximum(c, d)) + height

    for shape in obstacles:
        if isinstance(shape, TerrainCollider):
            continue
        if not isinstance(shape, _PRIMITIVES):
            raise TypeError("Expected a box, sphere or capsule collider.")
        if not shape.enabled or shape.is_trigger:
            continue
        x, y, z = shape.center
        if isinstance(shape, BoxCollider):
            hx, hy, hz = shape.size * 0.5
            padding = radius
        else:
            hx = hz = 0.0
            hy = shape.radius
            if isinstance(shape, CapsuleCollider):
                hy = shape.height * 0.5
            padding = radius + shape.radius
        cols, dx = _span(xs, x, hx, padding)
        rows, dz = _span(zs, z, hz, padding)
        if not dx.size or not dz.size:
            continue
        hy += 8 * ulp(max(abs(oy), abs(y), hy, height))
        inside = np.hypot(dx, dz[:, None]) <= padding
        inside &= top[rows, cols] >= y - hy
        inside &= floor[rows, cols] <= y + hy
        clear[rows, cols] &= ~inside

    return clear
