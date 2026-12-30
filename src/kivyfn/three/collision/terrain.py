"""Continuous queries on a finite, two-sided terrain surface."""

from __future__ import annotations

from math import floor, hypot, sqrt, ulp

from kivyfn.three.assets.terrain import Terrain3D
from kivyfn.three.math.vector import Vector3

from .raycast import _entry
from .shapes import BoxCollider, ShapeCollider


_DIAGONAL = sqrt(0.5)


class TerrainCollider(ShapeCollider):
    """Stationary target using a Terrain3D's exact world-space triangles."""

    __slots__ = ("_terrain", "_data")

    def __init__(self, terrain: Terrain3D, **kwargs) -> None:
        if not isinstance(terrain, Terrain3D):
            raise TypeError("Expected a Terrain3D.")
        self._terrain = terrain
        data = terrain.heights
        self._data = memoryview(data)
        x, y, z = terrain.origin
        lower = x, y + float(data.min()), z
        upper = (
            x + (terrain.columns - 1) * terrain.cell_size,
            y + float(data.max()),
            z + (terrain.rows - 1) * terrain.cell_size,
        )
        core = tuple((b - a) / 2 for a, b in zip(lower, upper))
        center = Vector3(*(a + b for a, b in zip(lower, core)))
        super().__init__(center, core, 0.0, **kwargs)
        self._bounds = lower, upper

    @property
    def terrain(self) -> Terrain3D:
        return self._terrain

    @ShapeCollider.center.setter
    def center(self, value: Vector3) -> None:
        if hasattr(self, "_center"):
            raise AttributeError("Terrain position is fixed by its origin.")
        self._center = tuple(value)

    def _ray(self, point, unit, limit):
        x, y, z = point
        if not unit[0] and not unit[2]:
            # Use the same tie-breaks as sample_normal on shared edges.
            low, high = self._bounds
            if not (low[0] <= x <= high[0] and low[2] <= z <= high[2]):
                return None
            grid = self.terrain
            base, dx, dz, u, v = grid._triangle(x, z)
            height = grid._origin[1] + base + u * dx + v * dz
            travel = (height - y) * unit[1]
            eps = 8 * ulp(max(abs(height), abs(y)))
            if travel < -eps or travel > limit + eps:
                return None
            if travel <= eps:
                return 0.0, (0, -unit[1], 0)
            size = grid.cell_size
            inv = -unit[1] / hypot(dx, size, dz)
            return min(limit, travel), (-dx * inv, size * inv, -dz * inv)

        hit = self._query(point, unit, limit)
        if hit is None:
            return None
        if not hit[0]:
            return 0.0, tuple(-d for d in unit)
        return hit[0], hit[1]

    def _overlaps(self, other):
        if isinstance(other, BoxCollider):
            return self._box(other._bounds)
        return self._penetration(other) is not None

    def _penetration(self, other):
        hit = self._query(
            other._center, (0, 0, 0), 0, other._radius, other._core[1]
        )
        if hit is not None:
            return -hit[0], hit[1]
        return None

    def _box(self, bounds):
        # On a clipped cell, height extrema occur at rectangle corners
        # or where its boundary intersects the diagonal between faces.
        (x, y, z), (xx, yy, zz) = bounds
        low, high = self._bounds
        if yy < low[1] or y > high[1]:
            return False
        x, z = max(x, low[0]), max(z, low[2])
        xx, zz = min(xx, high[0]), min(zz, high[2])
        if x > xx or z > zz:
            return False
        grid = self.terrain
        size = grid.cell_size
        for j in _span(z, zz, low[2], size, grid.rows):
            a = low[2] + j * size
            v0, v1 = max(0, (z - a) / size), min(1, (zz - a) / size)
            for i in _span(x, xx, low[0], size, grid.columns):
                b = low[0] + i * size
                u0, u1 = max(0, (x - b) / size), min(1, (xx - b) / size)
                h00, h10, h01, h11 = self._cell(i, j)
                heights = []
                for u in (u0, u1):
                    for v in (v0, v1):
                        if u + v <= 1:
                            h = h00 + u * (h10 - h00) + v * (h01 - h00)
                        else:
                            h = h11 + (1 - u) * (h01 - h11)
                            h += (1 - v) * (h10 - h11)
                        heights.append(h)
                left, right = max(u0, 1 - v1), min(u1, 1 - v0)
                if left <= right:
                    for t in (left, right):
                        heights.append(h01 + t * (h10 - h01))
                if min(heights) <= yy and max(heights) >= y:
                    return True
        return False

    def _cell(self, i, j):
        data = self._data
        y = self.terrain._origin[1]
        return (
            y + data[j, i],
            y + data[j, i + 1],
            y + data[j + 1, i],
            y + data[j + 1, i + 1],
        )

    def _cells(self, point, unit, limit, radius, half, eps):
        """Clip to the grid, then visit only the strip swept in each row."""
        low, high = self._bounds
        r = radius + eps
        start, stop = 0.0, limit
        for p, d, a, b, pad in zip(point, unit, low, high, (r, r + half, r)):
            if d:
                t1, t2 = (a - pad - p) / d, (b + pad - p) / d
                start = max(start, min(t1, t2))
                stop = min(stop, max(t1, t2))
                if start > stop:
                    return
            elif p < a - pad or p > b + pad:
                return

        x, y, z = point
        dx, dy, dz = unit
        grid = self.terrain
        size = grid.cell_size
        za, zb = z + start * dz, z + stop * dz
        zmin, zmax = min(za, zb) - r, max(za, zb) + r
        for j in _span(zmin, zmax, low[2], size, grid.rows):
            row = low[2] + j * size
            a, b = start, stop
            if dz:
                t1 = (row - r - z) / dz
                t2 = (row + size + r - z) / dz
                a, b = max(a, min(t1, t2)), min(b, max(t1, t2))
            xa, xb = x + a * dx, x + b * dx
            xmin, xmax = min(xa, xb) - r, max(xa, xb) + r
            ya, yb = y + a * dy, y + b * dy
            ymin, ymax = min(ya, yb) - r - half, max(ya, yb) + r + half
            for i in _span(xmin, xmax, low[0], size, grid.columns):
                h = self._cell(i, j)
                if min(h) <= ymax and max(h) >= ymin:
                    yield low[0] + i * size, row, h

    def _query(self, point, unit, limit, radius=0, half=0, accept=None):
        """Signed travel, normal and point. Negative travel is depth."""
        size = self.terrain.cell_size
        scale = max(size, radius + half, *map(abs, point))
        eps = 16 * ulp(scale)
        best = None
        low, high = self._bounds
        cells = self._cells(point, unit, limit, radius, half, eps)
        for x, z, heights in cells:
            a, b, c, d = heights
            # Reflect X and Z together for the second half of the cell.
            for base, ex, ez, step, ox, oz in (
                (a, b, c, size, x, z),
                (d, c, b, -size, x + size, z + size),
            ):
                anchor = ox, base, oz
                hit = _triangle(
                    anchor, ex, ez, step, point, unit, limit, radius, half, eps
                )
                if hit is None or (accept and not accept(unit, hit[1])):
                    continue
                if best is None or hit[0] < best[0]:
                    best = hit
                    limit = max(0, hit[0])
            # Only perimeter edges are exposed between the two offset
            # surfaces of the capsule's swept central segment.
            if half:
                for p, q in _border(x, z, heights, size, low, high, eps):
                    hit = _side(p, q, point, unit, limit, radius, half, eps)
                    if hit is None or (accept and not accept(unit, hit[1])):
                        continue
                    if best is None or hit[0] < best[0]:
                        best = hit
                        limit = max(0, hit[0])
        return best


def _span(start, stop, origin, size, count):
    first = min(count - 2, max(0, floor((start - origin) / size)))
    last = min(count - 2, floor((stop - origin) / size))
    return range(first, last + 1)


def _triangle(anchor, ex, ez, step, point, unit, limit, r, half, eps):
    """Cast against one triangle extruded vertically by the capsule core."""
    x, y, z = anchor
    px, py, pz = point
    dx, dy, dz = unit
    ax, az = (y - ex) / step, (y - ez) / step
    length = hypot(ax, 1, az)
    # Work in unnormalized plane coordinates until a hit is possible.
    plane = (px - x) * ax + (py - y) + (pz - z) * az
    velocity = dx * ax + dy + dz * az
    side = 1 if plane >= 0 else -1
    gap = abs(plane) - half - r * length
    if gap > eps * length:
        speed = -side * velocity
        if speed <= 0 or gap > speed * limit + eps * length:
            return None
        t = min(limit, gap / speed)
        distance = r
    else:
        t = 0
        distance = max(0, (abs(plane) - half) / length)
    ny = side / length
    nx, nz = ax * ny, az * ny
    cx, cz = px + dx * t - nx * distance, pz + dz * t - nz * distance
    u, v = (cx - x) / step, (cz - z) / step
    tol = eps / abs(step)
    if min(u, v) >= -tol and u + v <= 1 + tol:
        cy = y - ax * (cx - x) - az * (cz - z)
        if abs(plane) < half and not t:
            # The center line pierces the surface. Move it to the
            # nearer end before resolving any remaining rounded contact.
            return abs(plane) - half - r, (0, side, 0), (cx, cy, cz)
        return t + min(0.0, distance - r), (nx, ny, nz), (cx, cy, cz)

    if not r:
        # A coplanar ray can enter through a triangle edge.
        if abs(plane) > eps * length or abs(velocity) > 8 * ulp(length):
            return None
        near, far = 0.0, limit
        for start, rate in (
            (u, dx / step), (v, dz / step), (1 - u - v, -(dx + dz) / step)
        ):
            if rate > 0:
                near = max(near, -start / rate)
            elif rate < 0:
                far = min(far, -start / rate)
            elif start < -tol:
                return None
        if near > far + eps:
            return None
        contact = px + dx * near, py + dy * near, pz + dz * near
        return min(near, limit), (-dx, -dy, -dz), contact

    # Bound the distance to the triangle by the gap to its plane and
    # the XZ distance from the projection to its three half-spaces.
    # For short steps this often rules out every edge in a single test.
    outside = max(-u, -v, (u + v - 1) * _DIAGONAL) * abs(step)
    if hypot(distance, outside) > r + (limit - t) + eps:
        return None

    # Outside the face, the closest feature is an edge or its endpoint.
    # Both caps can strike a sloping edge, even in a horizontal sweep.
    b, c = (x + step, ex, z), (x, ez, z + step)
    best = None
    for offset in ((half, -half) if half else (0,)):
        if abs(plane - offset) > (r + limit + eps) * length:
            continue
        origin = px, py - offset, pz
        for p, q in ((anchor, b), (b, c), (c, anchor)):
            hit = _edge(p, q, origin, unit, limit, r, eps)
            if hit is not None and (best is None or hit[0] < best[0]):
                best = hit
                limit = max(0, hit[0])
    return best


def _edge(p, q, origin, unit, limit, r, eps):
    """Hit an edge cylinder or either of its spherical ends."""
    x, y, z = p
    ax, ay, az = q[0] - x, q[1] - y, q[2] - z
    px, py, pz = origin[0] - x, origin[1] - y, origin[2] - z
    length = hypot(ax, ay, az)
    ax, ay, az = ax / length, ay / length, az / length
    along = px * ax + py * ay + pz * az
    clamped = min(length, max(0, along))
    a, b, c = px - ax * clamped, py - ay * clamped, pz - az * clamped
    distance = hypot(a, b, c)
    if distance <= r + eps:
        point = x + ax * clamped, y + ay * clamped, z + az * clamped
        normal = (0, 1, 0)
        if distance:
            normal = a / distance, b / distance, c / distance
        return min(0, distance - r), normal, point
    if distance > r + limit + eps or not limit:
        return None
    dx, dy, dz = unit
    speed = dx * ax + dy * ay + dz * az
    vx, vy, vz = dx - ax * speed, dy - ay * speed, dz - az * speed
    vx0, vy0, vz0 = px - ax * along, py - ay * along, pz - az * along
    rate = hypot(vx, vy, vz)
    if rate and hypot(vx0, vy0, vz0) > r:
        hit = _entry(vx0, vy0, vz0, vx / rate, vy / rate, vz / rate, r)
        if hit is None:
            return None
        t = hit[0] / rate
        if t > limit + eps:
            return None
        along += speed * t
        if 0 <= along <= length:
            contact = x + ax * along, y + ay * along, z + az * along
            return min(t, limit), hit[1], contact
    end = p if along < 0 else q
    a, b, c = origin[0] - end[0], origin[1] - end[1], origin[2] - end[2]
    hit = _entry(a, b, c, dx, dy, dz, r)
    if hit is not None and hit[0] <= limit + eps:
        return min(hit[0], limit), hit[1], end
    return None


def _border(x, z, heights, size, low, high, eps):
    a, b, c, d = heights
    if x == low[0]:
        yield (x, a, z), (x, c, z + size)
    if z == low[2]:
        yield (x, a, z), (x + size, b, z)
    if x + size >= high[0] - eps:
        yield (x + size, b, z), (x + size, d, z + size)
    if z + size >= high[2] - eps:
        yield (x, c, z + size), (x + size, d, z + size)


def _side(p, q, point, unit, limit, r, half, eps):
    """A contact along the vertical portion of the capsule at a map edge."""
    a, b = (p[0], 0, p[2]), (q[0], 0, q[2])
    speed = hypot(unit[0], unit[2])
    axis = (unit[0] / speed, 0, unit[2] / speed) if speed else (0, 0, 0)
    origin = point[0], 0, point[2]
    hit = _edge(a, b, origin, axis, limit * speed if speed else 0, r, eps)
    if hit is None:
        return None
    t, normal, (x, _, z) = hit
    if t > 0:
        t = min(limit, t / speed)
    f = ((x - a[0]) + (z - a[2])) / ((b[0] - a[0]) + (b[2] - a[2]))
    y = p[1] + f * (q[1] - p[1])
    if abs(point[1] + max(0, t) * unit[1] - y) <= half + eps:
        return t, normal, (x, y, z)
    return None
