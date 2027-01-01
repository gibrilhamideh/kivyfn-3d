"""Translate a sphere or vertical capsule against a stationary primitive."""

from math import copysign, hypot, inf, ulp

from kivyfn.three.math.vector import Vector3

from .raycast import _entry, _rounded
from .shapes import _ROUND_UP, BoxCollider
from .terrain import TerrainCollider


def _offset(value, extent):
    if value > extent:
        return value - extent
    if value < -extent:
        return value + extent
    return 0.0


def penetration(mover, target):
    """Minimum separation depth and outward direction, including touches."""
    if isinstance(target, TerrainCollider):
        return target._penetration(mover)
    x, y, z = mover._center
    a, b, c = target._center
    x, y, z = x - a, y - b, z - c
    w, h, d = target._core
    h += mover._core[1]
    r = target._radius + mover._radius
    dx, dy, dz = _offset(x, w), _offset(y, h), _offset(z, d)
    distance = hypot(dx, dy, dz)
    if distance > r * _ROUND_UP:
        return None
    if distance:
        axis = dx / distance, dy / distance, dz / distance
        return max(0.0, r - distance), axis

    # Inside the core, push through the nearest face. Resolve ties X/Y/Z.
    gaps = (w - abs(x), h - abs(y), d - abs(z))
    gap = min(gaps)
    face = gaps.index(gap)
    normal = [0.0, 0.0, 0.0]
    normal[face] = copysign(1.0, (x, y, z)[face])
    return r + gap, tuple(normal)


def _rounded_box(mover, target, direction):
    contact = penetration(mover, target)
    if contact is not None:
        return 0.0, contact[1]

    # Expand the box vertically by the moving capsule's central segment.
    # Between crossings of the six face planes the closest feature is
    # fixed. Project out its free axes and solve one circle/sphere entry.
    w, h, d = target._core
    extents = (w, h + mover._core[1], d)
    offsets = [0.0] * 3
    speeds = [0.0] * 3
    events = []
    for i, speed in enumerate(direction):
        distance = mover._center[i] - target._center[i]
        limit = extents[i]
        offsets[i] = _offset(distance, limit)
        if not speed:
            continue
        if offsets[i]:
            speeds[i] = speed
        for plane in (-limit, limit):
            t = (plane - distance) / speed
            if t >= 0:
                leaving = (plane > 0) == (speed > 0)
                offset = distance - plane if leaving else 0.0
                events.append((t, i, offset, speed if leaving else 0.0))

    events.sort()
    events.append((inf, 0, 0.0, 0.0))
    start = 0.0
    for stop, axis, offset, speed in events:
        length = hypot(*speeds)
        if length and start < stop:
            unit = tuple(v / length for v in speeds)
            hit = _entry(*offsets, *unit, mover._radius)
            if hit is not None:
                t = hit[0] / length
                if start <= t * _ROUND_UP and t <= stop * _ROUND_UP:
                    return t, hit[1]
        offsets[axis], speeds[axis] = offset, speed
        start = stop
    return None


def sweep(mover, target, direction, limit):
    if isinstance(target, BoxCollider):
        hit = _rounded_box(mover, target, direction)
    else:
        # The sum of two vertical segments is another vertical segment.
        half = mover._core[1] + target._core[1]
        radius = mover._radius + target._radius
        hit = _rounded(target._center, half, radius, mover._center, direction)
        if hit is not None and hit[0] == 0:
            contact = penetration(mover, target)
            if contact is not None:
                hit = 0.0, contact[1]
    if hit is None or hit[0] <= limit:
        return hit
    # A short cast far from the origin loses precision when subtracting
    # world positions. Only the components along the normal contribute.
    scale = max(abs(p * n) for p, n in zip(mover._center, hit[1]))
    # At grazing incidence, a small normal error means more error in
    # travel. Cap the allowance so it remains finite at exact tangency.
    incidence = abs(sum(d * n for d, n in zip(direction, hit[1])))
    tolerance = 16 * ulp(max(scale, limit)) / max(incidence, 1 / 64)
    if limit and hit[0] - limit <= tolerance:
        return limit, hit[1]
    return None


def contact_point(target, center, normal):
    """Choose the point nearest the mover's center on a shared contact line."""
    coordinates = []
    for i, n in enumerate(normal):
        c, extent = target._center[i], target._core[i]
        # Only a face normal can select a side from inside the core.
        # At seams a tiny residual component can have either sign.
        if abs(n) == 1.0:
            offset = copysign(extent, n)
        else:
            offset = max(-extent, min(center[i] - c, extent))
        coordinates.append(c + offset + target._radius * n)
    return Vector3(*coordinates)
