"""A regular height grid shared by render meshes and collision queries."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import hypot, isqrt
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kivyfn.three.assets.bake import BATCH_LIMIT
from kivyfn.three.assets.geometry import Geometry
from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.vector import Vector3

_MAX_CELLS = BATCH_LIMIT // 6


@dataclass(frozen=True, slots=True, eq=False)
class TerrainChunk:
    """Resident world-space meshes ordered from finest to coarsest."""

    levels: tuple[Geometry, ...]
    min_x: float
    min_z: float
    max_x: float
    max_z: float
    lod_distances: tuple[float, ...]
    hysteresis: float

    def level_at(self, x: float, z: float, previous: int | None = None) -> int:
        """Use distance to the nearest point. Delay only outward switches."""
        x, z = number(x), number(z)
        if previous is not None:
            if isinstance(previous, bool) or not isinstance(
                previous, Integral
            ):
                raise TypeError("Expected an integer level.")
            if not 0 <= previous < len(self.levels):
                raise ValueError("Invalid previous level.")
        dx = max(self.min_x - x, 0.0, x - self.max_x)
        dz = max(self.min_z - z, 0.0, z - self.max_z)
        distance = hypot(dx, dz)
        for index, limit in enumerate(self.lod_distances):
            if previous is not None and previous <= index:
                limit += self.hysteresis
            if distance <= limit:
                return index
        return len(self.lod_distances)


def _topology(width, depth, step):
    """Keep the complete perimeter even on a clipped last row or column."""
    stride = width + 1
    indices = []

    def side(a, b, apex, increment, split):
        if split:
            for i in range(a, b, increment):
                indices.extend((i, i + increment, apex))
        else:
            indices.extend((a, b, apex))

    for z in range(0, depth, step):
        end_z = min(z + step, depth)
        top, bottom = z == 0, end_z == depth
        for x in range(0, width, step):
            end_x = min(x + step, width)
            left, right = x == 0, end_x == width
            nw, ne = z * stride + x, z * stride + end_x
            sw, se = end_z * stride + x, end_z * stride + end_x
            if not (left or right or top or bottom):
                indices.extend((nw, sw, ne, ne, sw, se))
            elif end_x - x == 1:
                # A narrow remainder has no interior sample for a fan.
                side(nw, sw, ne, stride, left)
                side(se, ne, sw, -stride, right)
            elif end_z - z == 1:
                side(ne, nw, sw, -1, top)
                side(sw, se, ne, 1, bottom)
            else:
                center = ((z + end_z) // 2) * stride + (x + end_x) // 2
                side(nw, sw, center, stride, left)
                side(sw, se, center, 1, bottom)
                side(se, ne, center, -stride, right)
                side(ne, nw, center, -1, top)

    used, compact = np.unique(np.asarray(indices), return_inverse=True)
    return used, compact.astype(np.uint16)


class Terrain3D:
    """Snapshot of Y offsets indexed by [z, x] from a world-space origin.

    The origin is the minimum X/Z corner. Each cell is split along the
    diagonal from (x + 1, z) to (x, z + 1). Samples include the far edges.
    """

    __slots__ = ("_heights", "_origin", "_cell_size")

    def __init__(
        self,
        heights: ArrayLike,
        *,
        cell_size: float = 1.0,
        origin: Vector3 | None = None,
    ) -> None:
        size = number(cell_size)
        if size < float(np.finfo(np.float32).smallest_subnormal):
            raise ValueError("cell_size must be positive.")
        self._cell_size = size
        self._origin = vector(origin if origin is not None else Vector3.zero())

        data = np.asarray(heights)
        if data.ndim != 2 or min(data.shape) < 2:
            raise ValueError("Expected at least two rows and two columns.")
        if data.dtype.kind not in "iuf":
            raise TypeError("Heights must be real numbers.")
        data = np.asarray(data, dtype=np.float64)
        x, y, z = self._origin
        number(y + float(data.min()))
        number(y + float(data.max()))
        number(x + (data.shape[1] - 1) * size)
        number(z + (data.shape[0] - 1) * size)

        # Immutable backing keeps shared collision and render data in sync.
        values = np.frombuffer(data.tobytes(), dtype=np.float64)
        self._heights = values.reshape(data.shape)

    @property
    def heights(self) -> NDArray[np.float64]:
        """Read-only Y offsets. The shape of this view is independent."""
        return self._heights.view()

    @property
    def origin(self) -> Vector3:
        return Vector3(*self._origin)

    @property
    def cell_size(self) -> float:
        return self._cell_size

    @property
    def rows(self) -> int:
        return self._heights.shape[0]

    @property
    def columns(self) -> int:
        return self._heights.shape[1]

    def _triangle(self, x, z):
        x, z = number(x), number(z)
        ox, _, oz = self._origin
        size = self._cell_size
        cols, rows = self.columns - 1, self.rows - 1
        if not (ox <= x <= ox + cols * size and oz <= z <= oz + rows * size):
            raise ValueError("Point lies outside the terrain.")
        fx, fz = (x - ox) / size, (z - oz) / size
        i, j = min(int(fx), cols - 1), min(int(fz), rows - 1)
        u, v = min(1.0, fx - i), min(1.0, fz - j)
        h = self._heights
        east, south = float(h[j, i + 1]), float(h[j + 1, i])
        if u + v <= 1:
            base = float(h[j, i])
            return base, east - base, south - base, u, v
        base = float(h[j + 1, i + 1])
        return base, base - south, base - east, u - 1, v - 1

    def sample_height(self, x: float, z: float) -> float:
        """World Y on the rendered triangle at (x, z)."""
        base, dx, dz, u, v = self._triangle(x, z)
        return self._origin[1] + base + u * dx + v * dz

    def sample_heights(
        self, x: ArrayLike, z: ArrayLike, *, outside: float | None = None
    ) -> NDArray[np.float64]:
        """Sample broadcast X/Z arrays on the same triangles as sample_height.

        By default reject points off the grid. Specify outside to fill them
        instead, for example with NaN to mask out particles past the edge.
        """
        x, z = np.broadcast_arrays(x, z)
        if x.dtype.kind not in "iuf" or z.dtype.kind not in "iuf":
            raise TypeError("Coordinates must be real numbers.")
        ox, oy, oz = self._origin
        cols, rows = self.columns - 1, self.rows - 1
        size = self._cell_size
        x, z = x.astype(float, copy=False), z.astype(float, copy=False)
        inside = (x >= ox) & (x <= ox + cols * size)
        inside &= (z >= oz) & (z <= oz + rows * size)
        if outside is None and not inside.all():
            raise ValueError("Point lies outside the terrain.")
        u = (np.where(inside, x, ox) - ox) / size
        v = (np.where(inside, z, oz) - oz) / size
        i = np.minimum(u.astype(np.intp), cols - 1)
        j = np.minimum(v.astype(np.intp), rows - 1)
        u, v = np.minimum(u - i, 1.0), np.minimum(v - j, 1.0)
        h = self._heights
        a, b = h[j, i], h[j, i + 1]
        c, d = h[j + 1, i], h[j + 1, i + 1]
        height = oy + np.where(
            u + v <= 1,
            a + u * (b - a) + v * (c - a),
            d + (u - 1) * (d - c) + (v - 1) * (d - b),
        )
        if outside is not None:
            return np.where(inside, height, float(outside))
        return np.asarray(height)

    def sample_normal(self, x: float, z: float) -> Vector3:
        """Upward face normal. The lower X/Z triangle wins diagonal ties."""
        _, dx, dz, _, _ = self._triangle(x, z)
        size = self._cell_size
        length = hypot(dx, size, dz)
        return Vector3(-dx / length, size / length, -dz / length)

    def subdivided(self) -> Terrain3D:
        """Halve the spacing, preserving the original triangle planes."""
        h = self._heights
        fine = np.empty((2 * self.rows - 1, 2 * self.columns - 1))
        fine[::2, ::2] = h
        fine[1::2, ::2] = (h[:-1] + h[1:]) * 0.5
        fine[::2, 1::2] = (h[:, :-1] + h[:, 1:]) * 0.5
        fine[1::2, 1::2] = (h[:-1, 1:] + h[1:, :-1]) * 0.5
        size = self.cell_size * 0.5
        return Terrain3D(fine, cell_size=size, origin=self.origin)

    def chunks(
        self,
        chunk_cells: int,
        *,
        lod_distances: Iterable[float] = (),
        hysteresis: float = 0.0,
    ) -> Iterator[TerrainChunk]:
        """Yield tiles with a doubled interior stride per distance cut."""
        if isinstance(chunk_cells, bool) or not isinstance(
            chunk_cells, Integral
        ):
            raise TypeError("Expected an integer chunk size.")
        size = int(chunk_cells)
        if not 1 <= size <= isqrt(_MAX_CELLS):
            raise ValueError("Expected a positive chunk size within budget.")
        cuts = tuple(number(value) for value in lod_distances)
        if 2 ** len(cuts) > size:
            raise ValueError("The coarsest step must fit a chunk.")
        if any(b <= a for a, b in zip((0.0, *cuts), cuts)):
            raise ValueError("Distances must be positive and increasing.")
        margin = number(hysteresis)
        if margin < 0:
            raise ValueError("Hysteresis must be nonnegative.")

        # Reuse index plans within this iterator, never mutable mesh buffers.
        plans = {}
        ox, _, oz = self._origin
        cell = self.cell_size
        for z in range(0, self.rows - 1, size):
            end_z = min(z + size, self.rows - 1)
            for x in range(0, self.columns - 1, size):
                end_x = min(x + size, self.columns - 1)
                base = self._tile(x, z, end_x, end_z)
                points = base.vertices.reshape(-1, base.stride)
                levels = [base]
                for i in range(len(cuts)):
                    key = end_x - x, end_z - z, 2 ** (i + 1)
                    if key not in plans:
                        plans[key] = _topology(*key)
                    used, indices = plans[key]
                    mesh = Geometry(
                        fmt=base.fmt.copy(),
                        vertices=points[used].ravel(),
                        indices=indices.copy(),
                    )
                    levels.append(mesh)
                yield TerrainChunk(
                    tuple(levels),
                    ox + x * cell,
                    oz + z * cell,
                    ox + end_x * cell,
                    oz + end_z * cell,
                    cuts,
                    margin,
                )

    def geometry(self) -> Geometry:
        """One world-space mesh suitable for Object3D at identity."""
        if (self.columns - 1) * (self.rows - 1) > _MAX_CELLS:
            raise ValueError("Too many indices. Use geometries().")
        return self._tile(0, 0, self.columns - 1, self.rows - 1)

    def geometries(self) -> Iterator[Geometry]:
        """Yield Kivy-sized tiles sharing edge positions, normals and UVs."""
        cols, rows = self.columns - 1, self.rows - 1
        width = min(cols, _MAX_CELLS // min(rows, isqrt(_MAX_CELLS)))
        depth = _MAX_CELLS // width
        for z in range(0, rows, depth):
            end_z = min(rows, z + depth)
            for x in range(0, cols, width):
                yield self._tile(x, z, min(cols, x + width), end_z)

    def _tile(self, x, z, end_x, end_z):
        width, depth = end_x - x + 1, end_z - z + 1
        vertices = np.empty((depth, width, 8), dtype=np.float32)
        ox, oy, oz = self._origin
        size = self._cell_size
        i, j = np.arange(x, end_x + 1), np.arange(z, end_z + 1)[:, None]
        vertices[:, :, 0] = ox + i * size
        vertices[:, :, 1] = oy + self._heights[z : end_z + 1, x : end_x + 1]
        vertices[:, :, 2] = oz + j * size
        vertices[:, :, 6] = i / (self.columns - 1)
        vertices[:, :, 7] = j / (self.rows - 1)

        # Include one neighboring sample so normals match across tiles.
        a, b = max(0, x - 1), max(0, z - 1)
        heights = self._heights[b : end_z + 2, a : end_x + 2]
        dz, dx = np.gradient(heights)
        length = np.sqrt(dx * dx + dz * dz + size * size)
        cut = np.s_[z - b : end_z - b + 1, x - a : end_x - a + 1]
        vertices[:, :, 3] = -dx[cut] / length[cut]
        vertices[:, :, 4] = size / length[cut]
        vertices[:, :, 5] = -dz[cut] / length[cut]

        grid = np.arange(width * depth, dtype=np.uint16).reshape(depth, width)
        offsets = np.array([0, width, 1, 1, width, width + 1], dtype=np.uint16)
        indices = grid[:-1, :-1, None] + offsets
        return Geometry(
            fmt=[
                (b"v_pos", 3, "float"),
                (b"v_normal", 3, "float"),
                (b"v_uv", 2, "float"),
            ],
            vertices=vertices.ravel(),
            indices=indices.ravel(),
        )
