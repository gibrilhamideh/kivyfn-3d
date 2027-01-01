"""Ray queries against the same visible rows used for instanced drawing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kivyfn.three.assets.geometry import GeometryBounds
from kivyfn.three.collision.collider import Collider
from kivyfn.three.math.vector import Vector3

if TYPE_CHECKING:
    from kivyfn.three.assets.instanced_mesh import InstancedMesh3D
    from kivyfn.three.assets.instances import Instance3D
    from kivyfn.three.render.culling import ViewRows


class InstanceCollider(Collider):
    object3d: InstancedMesh3D

    def _boxes(self, rows):
        """Transform the source box into each instance's group-local box."""
        bounds = self.geometry.bounds
        lower = np.asarray(tuple(bounds.min), dtype=float)
        upper = np.asarray(tuple(bounds.max), dtype=float)
        linear = rows[:, :, :3]
        centers = linear @ ((lower + upper) * 0.5) + rows[:, :, 3]
        radii = np.abs(linear) @ ((upper - lower) * 0.5)
        return centers - radii, centers + radii

    def local_bounds(self) -> GeometryBounds | None:
        if not self.object3d._data.matrices.size:
            return None
        lower, upper = self._boxes(self.object3d._data.matrices)
        corners = np.stack((lower.min(axis=0), upper.max(axis=0)))
        return GeometryBounds.from_positions(corners.astype(np.float32))

    def _candidates(self, origin, direction, rows):
        """Yield ray entry parameters and row indices, nearest box first."""
        if not rows.size:
            return
        lower, upper = self._boxes(rows)
        near = np.zeros(len(lower))
        far = np.full(len(lower), np.inf)
        for axis, (o, d) in enumerate(zip(origin, direction)):
            low, high = lower[:, axis], upper[:, axis]
            if d == 0:
                far[(o < low) | (o > high)] = -np.inf
                continue
            if d < 0:
                low, high = high, low
            np.maximum(near, (low - o) / d, out=near)
            np.minimum(far, (high - o) / d, out=far)
        hits = np.flatnonzero(far >= near)
        for index in hits[np.argsort(near[hits], kind="stable")]:
            yield near[index], index

    def intersects_bounds(self, ray_origin, ray_direction) -> bool:
        rows = self.object3d._data.matrices
        hits = self._candidates(ray_origin, ray_direction, rows)
        return next(hits, None) is not None

    def iter_triangles(self):
        if self.geometry.index_count:
            yield from super().iter_triangles()
        else:
            for triangle in self.geometry.get_positions().reshape(-1, 3, 3):
                yield tuple(Vector3(*p) for p in triangle)

    def _nearest(self, origin, direction, selection=None):
        data = self.object3d._data
        rows = data.matrices if selection is None else selection.matrices
        indices = None if selection is None else selection.indices
        best = np.inf
        handle = None
        for entry, index in self._candidates(origin, direction, rows):
            if entry > best:
                break
            if selection is not None and not selection.is_primary(index):
                continue
            row = rows[index]
            inverse = np.linalg.inv(row[:, :3].astype(float))
            local = inverse @ (origin - row[:, 3])
            axis = inverse @ direction
            length = np.linalg.norm(axis)
            distance, _ = super().intersects_geometry(local, axis / length)
            if distance is not None and distance / length < best:
                best = float(distance / length)
                source = index if indices is None else indices[index]
                handle = data.visible_instances[source]
        if handle is not None:
            return best, handle
        return None

    def intersects_geometry(self, ray_origin, ray_direction):
        origin = np.asarray(tuple(ray_origin), dtype=float)
        direction = np.asarray(tuple(ray_direction), dtype=float)
        length = np.linalg.norm(direction)
        if length:
            direction /= length
            hit = self._nearest(origin, direction)
            if hit is not None:
                distance, _ = hit
                return distance, Vector3(*(origin + distance * direction))
        return None, None

    def raycast_instance(
        self,
        origin: Vector3,
        direction: Vector3,
        *,
        selection: ViewRows | None = None,
    ) -> tuple[float, Vector3, Instance3D] | None:
        if (
            not self.object3d.visible_in_tree
            or not self.object3d._data.matrices.size
        ):
            return None
        unit = direction.normalize()
        if not unit.length_sq:
            return None
        matrix = self.world_matrix.values
        try:
            inverse = np.linalg.inv(matrix[:3, :3].astype(float))
        except np.linalg.LinAlgError:
            return None
        local = inverse @ (np.asarray(tuple(origin)) - matrix[:3, 3])
        # Preserve the world distance parameter even under inherited shear.
        hit = self._nearest(local, inverse @ tuple(unit), selection)
        if hit is None:
            return None
        distance, handle = hit
        return distance, origin + unit * distance, handle

    def intersects_ray(self, ray_origin, ray_direction):
        hit = self.raycast_instance(ray_origin, ray_direction)
        return None if hit is None else hit[:2]
