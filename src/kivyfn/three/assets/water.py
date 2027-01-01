"""A level water body with signed bed depths and horizontal currents."""

from dataclasses import dataclass

import numpy as np

from kivyfn.three.math._validation import number
from kivyfn.three.math.vector import Vector3


@dataclass(frozen=True, slots=True)
class WaterSample:
    level: float
    depth: float
    flow: Vector3


class WaterBody:
    """Grid rows follow +Z and columns +X. Dry cells have depth <= 0.

    Flow is an optional (rows, columns, 2) field in world metres/second.
    Supply signed depths on both banks for subcell shoreline resolution.
    """

    def __init__(
        self, depths, *, level=0, origin=(0, 0), spacing=1, flow=None
    ):
        depth = np.array(depths, dtype=np.float32, copy=True)
        if depth.ndim != 2 or min(depth.shape) < 2:
            raise ValueError("Water needs at least two rows and columns.")
        if not np.isfinite(depth).all():
            raise ValueError("Water depths must be finite.")
        x, z = origin
        self.origin = number(x), number(z)
        self.level = number(level)
        self.spacing = number(spacing)
        if self.spacing <= 0:
            raise ValueError("Water grid spacing must be positive.")
        shape = (*depth.shape, 2)
        if flow is None:
            velocity = np.zeros(shape, np.float32)
        else:
            velocity = np.array(flow, np.float32, copy=True)
            if velocity.shape != shape or not np.isfinite(velocity).all():
                raise ValueError("Expected a finite (rows, columns, 2) flow.")
        depth.flags.writeable = velocity.flags.writeable = False
        self.depths = depth
        self.flow = velocity
        self.rows, self.columns = depth.shape
        self.speed_scale = max(0.001, float(np.abs(velocity).max()))

    @classmethod
    def from_terrain(cls, terrain, *, level, bounds, mask=None, flow=None):
        """Bake a field in (left, back, right, front) grid-aligned bounds.

        Optional mask(x, z) and flow(x, z) receive broadcast world grids.
        Mask out unrelated depressions beyond the banks.
        """
        x0, z0, x1, z1 = map(number, bounds)
        step = terrain.cell_size
        extents = x1 - x0, z1 - z0
        nx, nz = (round(span / step) for span in extents)
        if min(nx, nz) < 1:
            raise ValueError("Water bounds must contain a full cell.")
        origin = terrain.origin
        delta = x0 - origin.x, z0 - origin.z, *extents
        if any(abs(v / step - round(v / step)) > 1e-6 for v in delta):
            raise ValueError("Align water bounds with the terrain grid.")
        x = x0 + step * np.arange(nx + 1)
        z = z0 + step * np.arange(nz + 1)[:, None]
        depths = number(level) - terrain.sample_heights(x, z)
        if mask is not None:
            depths = np.where(mask(x, z), depths, -step)
        velocity = None
        if flow is not None:
            x, z = np.broadcast_arrays(x, z)
            dx, dz = flow(x, z)
            velocity = np.stack(np.broadcast_arrays(dx, dz, x)[:2], axis=-1)
        return cls(
            depths, level=level, origin=(x0, z0), spacing=step, flow=velocity
        )

    def sample(self, x, z):
        """Return None on land, matching Terrain3D's triangle diagonal."""
        u = (number(x) - self.origin[0]) / self.spacing
        v = (number(z) - self.origin[1]) / self.spacing
        if not (0 <= u <= self.columns - 1 and 0 <= v <= self.rows - 1):
            return None
        i = min(int(u), self.columns - 2)
        j = min(int(v), self.rows - 2)
        u, v = u - i, v - j
        step = 1
        if u + v > 1:
            i, j, u, v, step = i + 1, j + 1, 1 - u, 1 - v, -1

        def interp(grid):
            a = grid[j, i]
            b, c = grid[j, i + step], grid[j + step, i]
            return a + u * (b - a) + v * (c - a)

        depth = float(interp(self.depths))
        if depth <= 0:
            return None
        dx, dz = interp(self.flow)
        return WaterSample(self.level, depth, Vector3(float(dx), 0, float(dz)))

    def texture_pixels(self):
        """RGBA8 signed near-shore depth, flow XZ and deep-water depth."""
        data = np.empty((self.rows, self.columns, 4), np.float32)
        data[:, :, 0] = 128 + self.depths * 48
        data[:, :, 1:3] = 128 + self.flow * (127 / self.speed_scale)
        data[:, :, 3] = self.depths * 16
        return np.rint(np.clip(data, 0, 255)).astype(np.uint8)

    def surface_grid(self, stride=2):
        """Return compact X/Y/Z vertices and triangle indices for a mesh.

        Includes intersecting bank cells. Use terrain depth testing to
        cover the dry parts. Reduce stride for narrow streams.
        """
        if type(stride) is not int or stride <= 0:
            raise ValueError("Water stride must be a positive integer.")
        i = np.r_[np.arange(0, self.columns - 1, stride), self.columns - 1]
        j = np.r_[np.arange(0, self.rows - 1, stride), self.rows - 1]
        wet = self.depths[np.ix_(j, i)] > 0
        valid = wet[:-1, :-1] | wet[1:, :-1] | wet[:-1, 1:] | wet[1:, 1:]
        z, x = np.nonzero(valid)
        a = z * len(i) + x
        c = a + len(i)
        triangles = np.stack((a, c, a + 1, a + 1, c, c + 1), axis=1)
        ids, indices = np.unique(triangles.ravel(), return_inverse=True)
        row, col = np.divmod(ids, len(i))
        xyz = np.empty((len(ids), 3), np.float32)
        xyz[:, 0] = self.origin[0] + i[col] * self.spacing
        xyz[:, 1] = self.level
        xyz[:, 2] = self.origin[1] + j[row] * self.spacing
        return xyz, indices.astype(np.uint32)
