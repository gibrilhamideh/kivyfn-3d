"""A reusable XZ terrain grid with eight-way A* and safe line shortcuts."""

from __future__ import annotations

from collections.abc import Iterable
from heapq import heappop, heappush
from math import inf, sqrt

import numpy as np

from kivyfn.three.assets.terrain import Terrain3D
from kivyfn.three.collision.shapes import ShapeCollider
from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.vector import Vector3

from ._raster import bake
from .path import NavigationPath

_DIAGONAL = sqrt(2)


def _edges(clear):
    """Cache legal outgoing directions in one byte per cell."""
    padded = np.pad(clear, 1)
    mask = np.zeros_like(clear, dtype=np.uint8)
    rows, cols = clear.shape
    steps = []
    for dz in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if not (dx or dz):
                continue
            x, z = 1 + dx, 1 + dz
            open_step = clear & padded[z : z + rows, x : x + cols]
            if dx and dz:
                open_step &= padded[1:-1, x : x + cols]
                open_step &= padded[z : z + rows, 1:-1]
            mask[open_step] |= 1 << len(steps)
            steps.append((dz * cols + dx, _DIAGONAL if dx and dz else 1))
    choices = tuple(
        tuple(step for n, step in enumerate(steps) if bits & (1 << n))
        for bits in range(256)
    )
    return mask.tobytes(), choices


def _cost(index, goal_x, goal_z, width):
    # Octile distance is exact on an obstacle-free eight-way grid.
    z, x = divmod(index, width)
    dx, dz = abs(x - goal_x), abs(z - goal_z)
    return max(dx, dz) + (_DIAGONAL - 1) * min(dx, dz)


class NavigationGrid:
    """Bake one cell per terrain square for a single upright agent size.

    Positions use world coordinates. Only XZ selects the cell. Returned
    paths follow the height field. Bake a new grid after obstacles change.
    """

    def __init__(
        self,
        terrain: Terrain3D,
        obstacles: Iterable[ShapeCollider] = (),
        *,
        radius: float = 0.3,
        height: float = 1.8,
        slope_limit: float = 45,
    ):
        if not isinstance(terrain, Terrain3D):
            raise TypeError("Expected a Terrain3D.")
        radius = number(radius)
        height = number(height)
        limit = number(slope_limit)
        if radius < 0 or height <= 0 or not 0 <= limit < 90:
            raise ValueError("Invalid radius, height or slope limit.")
        self._terrain = terrain
        self._ox, _, self._oz = terrain.origin
        self._size = terrain.cell_size
        clear = bake(terrain, obstacles, radius, height, limit)
        self._rows, self._cols = clear.shape
        self._clear = clear.tobytes()
        self._edges, self._steps = _edges(clear)
        self._count = int(clear.sum())
        self._expanded = 0

    @property
    def walkable_count(self) -> int:
        return self._count

    @property
    def last_expanded(self) -> int:
        """Cells expanded by the last search. Direct shortcuts need none."""
        return self._expanded

    def _locate(self, point):
        x, _, z = vector(point)
        if not self._ox <= x <= self._ox + self._cols * self._size:
            return None
        if not self._oz <= z <= self._oz + self._rows * self._size:
            return None
        u, v = (x - self._ox) / self._size, (z - self._oz) / self._size
        i, j = min(int(u), self._cols - 1), min(int(v), self._rows - 1)
        index = j * self._cols + i
        if self._clear[index]:
            return index, u, v
        return None

    def is_walkable(self, point: Vector3) -> bool:
        return self._locate(point) is not None

    def can_travel(self, start: Vector3, end: Vector3) -> bool:
        """Check the complete straight segment, including corner crossings."""
        a, b = self._locate(start), self._locate(end)
        return a is not None and b is not None and self._visible(a, b)

    def _visible(self, a, b):
        # Walk grid-line crossings in order. At a simultaneous crossing
        # both orthogonal side cells must be free, just as for A* steps.
        index, u, v = a
        goal, tx, tz = b
        width = self._cols
        z, x = divmod(index, width)
        gz, gx = divmod(goal, width)
        sx, sz = (1 if gx > x else -1), (1 if gz > z else -1)
        dx, dz = abs(tx - u), abs(tz - v)
        # Compare crossing times scaled by dx * dz, avoiding division.
        cx = (x + 1 - u if sx > 0 else u - x) * dz
        cz = (z + 1 - v if sz > 0 else v - z) * dx
        free = self._clear
        while index != goal:
            if z == gz or (x != gx and cx < cz - 1e-10):
                x += sx
                cx += dz
            elif x == gx or cz < cx - 1e-10:
                z += sz
                cz += dx
            else:
                if not free[index + sx] or not free[index + sz * width]:
                    return False
                x += sx
                z += sz
                cx += dz
                cz += dx
            index = z * width + x
            if not free[index]:
                return False
        return True

    def _search(self, start, goal):
        width = self._cols
        gz, gx = divmod(goal, width)
        parent = {}
        cost = {start: 0.0}
        queue = [(0.0, 0.0, start)]
        closed = set()
        while queue:
            _, _, index = heappop(queue)
            if index in closed:
                continue
            if index == goal:
                route = [index]
                while index != start:
                    index = parent[index]
                    route.append(index)
                route.reverse()
                return route
            closed.add(index)
            self._expanded += 1
            current = cost[index]
            for delta, step in self._steps[self._edges[index]]:
                other = index + delta
                distance = current + step
                if other in closed or distance >= cost.get(other, inf):
                    continue
                cost[other] = distance
                parent[other] = index
                h = _cost(other, gx, gz, width)
                heappush(queue, (distance + h, h, other))
        return None

    def _waypoints(self, route, a, b, smooth):
        # The exact endpoints can replace their cell centers safely because
        # each adjacent step is contained in a fully clear row or square.
        corners = []
        for i in range(1, len(route) - 1):
            k = route[i]
            if smooth and 2 * k == route[i - 1] + route[i + 1]:
                continue
            z, x = divmod(k, self._cols)
            corners.append((k, x + 0.5, z + 0.5))
        if not smooth:
            return corners
        # Pull the path straight from each anchor to the last visible bend.
        turns = []
        corners.append(b)
        cursor = 0
        while cursor < len(corners):
            i = len(corners) - 1
            while i > cursor and not self._visible(a, corners[i]):
                i -= 1
            if i == len(corners) - 1:
                break
            a = corners[i]
            turns.append(a)
            cursor = i + 1
        return turns

    def find_path(
        self, start: Vector3, goal: Vector3, *, smooth: bool = True
    ) -> NavigationPath | None:
        """Return a terrain path or None for blocked or unreachable points."""
        if type(smooth) is not bool:
            raise TypeError("Expected a boolean smoothing option.")
        self._expanded = 0
        a, b = self._locate(start), self._locate(goal)
        if a is None or b is None:
            return None
        if a[0] == b[0] or (smooth and self._visible(a, b)):
            return NavigationPath((start, goal), terrain=self._terrain)
        route = self._search(a[0], b[0])
        if route is None:
            return None
        points = [start]
        for _, u, v in self._waypoints(route, a, b, smooth):
            x, z = self._ox + u * self._size, self._oz + v * self._size
            points.append(Vector3(x, 0, z))
        points.append(goal)
        return NavigationPath(points, terrain=self._terrain)
