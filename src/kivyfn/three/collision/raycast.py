"""First contact of a unit world ray with a closed primitive."""

from math import copysign, hypot, inf, sqrt

from .shapes import _ROUND_UP, BoxCollider


def _inside(direction):
    return 0.0, tuple(-d for d in direction)


def _box(bounds, origin, direction):
    lower, upper = bounds
    near, far = 0.0, inf
    face = None
    for axis, d in enumerate(direction):
        low, high = lower[axis], upper[axis]
        value = origin[axis]
        if not d:
            if value < low or value > high:
                return None
            continue
        if d < 0:
            low, high = high, low
        entry = (low - value) / d
        if entry > near:
            near, face = entry, axis
        far = min(far, (high - value) / d)
        if near > far * _ROUND_UP:
            return None
    if face is None:
        return _inside(direction)
    normal = [0.0, 0.0, 0.0]
    normal[face] = -copysign(1.0, direction[face])
    return near, tuple(normal)


def _entry(x, y, z, dx, dy, dz, radius):
    """Sphere entry from outside, also used for the cylinder's XZ disk."""
    along = -(x * dx + y * dy + z * dz)
    if along <= 0:
        return None

    # Use the perpendicular distance to the line. Subtracting squared
    # distances along a long ray can erase the entire radius.
    a, b, c = y * dz - z * dy, z * dx - x * dz, x * dy - y * dx
    offset = hypot(a, b, c) / radius
    if offset > _ROUND_UP:
        return None
    chord = radius * sqrt(max(0.0, 1 - offset * offset))
    # Reconstruct the normal from the closest point and half chord.
    normal = (
        (dy * c - dz * b - chord * dx) / radius,
        (dz * a - dx * c - chord * dy) / radius,
        (dx * b - dy * a - chord * dz) / radius,
    )
    return max(0.0, along - chord), normal


def _rounded(shape, origin, direction):
    cx, cy, cz = shape._center
    x, y, z = origin[0] - cx, origin[1] - cy, origin[2] - cz
    dx, dy, dz = direction
    r = shape._radius
    half = shape._core[1]
    radial = hypot(x, z)
    limit = r * _ROUND_UP
    if hypot(radial, max(0.0, abs(y) - half)) <= limit:
        return _inside(direction)

    # A ray entering the infinite cylinder between the caps hits its
    # side. Otherwise it can only enter through the cap on that end.
    entry_y = y
    if half and radial > limit:
        speed = hypot(dx, dz)
        if not speed:
            return None
        side = _entry(x, 0.0, z, dx / speed, 0.0, dz / speed, r)
        if side is None:
            return None
        distance = side[0] / speed
        entry_y = y + dy * distance
        if abs(entry_y) <= half:
            return distance, side[1]
    return _entry(x, y - copysign(half, entry_y), z, dx, dy, dz, r)


def intersect_ray(collider, origin, direction, max_distance):
    """Return (world distance, outward normal) or None for a miss."""
    if isinstance(collider, BoxCollider):
        hit = _box(collider._bounds, origin, direction)
    else:
        hit = _rounded(collider, origin, direction)
    if hit is None or hit[0] <= max_distance:
        return hit
    if hit[0] <= max_distance * _ROUND_UP:
        return max_distance, hit[1]
    return None
