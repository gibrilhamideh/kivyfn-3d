"""Per-view streams derived from a group's last committed instance data."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .frustum import InstanceBounds
from .instanced import TransformBuffer

if TYPE_CHECKING:
    from kivy.graphics.transformation import Matrix

    from kivyfn.three.assets.geometry import Geometry
    from kivyfn.three.assets.instanced_mesh import InstancedMesh3D
    from kivyfn.three.assets.instances import InstanceCollection
    from kivyfn.three.render.stage import RenderStage


_IDENTITY = tuple(np.eye(4).ravel())


class InstanceCulling:
    """Share one local spatial index across all parts, cameras and lights."""

    def __init__(
        self,
        data: InstanceCollection,
        geometry: tuple[Geometry, ...],
        cell_size: float | None,
    ) -> None:
        self.data = data
        self.cell_size = cell_size
        # Rigid model vertices already include their blueprint transforms.
        positions = [g.get_positions() for g in geometry]
        self.minimum = np.min([p.min(axis=0) for p in positions], axis=0)
        self.maximum = np.max([p.max(axis=0) for p in positions], axis=0)
        self._revision = -1
        self._bounds: InstanceBounds | None = None
        self._stages: dict[RenderStage, StageVisibility] = {}

    def bounds(self) -> InstanceBounds:
        if self._bounds is None or self._revision != self.data.revision:
            self._bounds = InstanceBounds(
                self.data.matrices, self.minimum, self.maximum, self.cell_size
            )
            self._revision = self.data.revision
        return self._bounds

    def acquire(
        self, stage: RenderStage, source: InstancedMesh3D
    ) -> StageVisibility:
        if stage not in self._stages:
            self._stages[stage] = StageVisibility(self, stage)
        selection = self._stages[stage]
        selection.add(source)
        return selection

    def release(self, stage: RenderStage) -> None:
        del self._stages[stage]
        if not self._stages:
            self._bounds = None


class ViewRows:
    """A compact GPU stream in insertion order, shared by all model parts."""

    def __init__(self) -> None:
        self.buffer = TransformBuffer()
        self.indices: np.ndarray | None = None
        self.matrices = np.empty((0, 3, 4), np.float32)
        self.dirty_range = (0, 0)
        self.revision = 0
        self._source_revision = -1

    def sync(
        self, data: InstanceCollection, indices: np.ndarray | None
    ) -> None:
        rows = data.matrices
        same = indices is self.indices or (
            indices is not None
            and self.indices is not None
            and np.array_equal(indices, self.indices)
        )
        if same and self._source_revision == data.revision:
            return

        # Camera changes can replace every selected row without changing
        # the row count. Sparse updates are safe only for the same selection.
        sparse = same and self._source_revision + 1 == data.revision
        if indices is None:
            self.matrices = rows
            start, stop = data.dirty_range if sparse else (0, len(rows))
        elif sparse:
            start, stop = indices.searchsorted(data.dirty_range).tolist()
            self.matrices[start:stop] = rows[indices[start:stop]]
        else:
            self.matrices = rows[indices]
            start, stop = 0, len(self.matrices)
        self.indices = indices
        self._source_revision = data.revision
        self.dirty_range = start, stop
        self.revision += 1


def _union(selections):
    """None means every instance intersects at least one frustum."""
    parts = []
    for indices in selections:
        if indices is None:
            return None
        parts.append(indices)
    return parts[0] if len(parts) == 1 else np.unique(np.concatenate(parts))


class StageVisibility:
    """Use the same matrix snapshots as the draw, even between flushes."""

    def __init__(self, group: InstanceCulling, stage: RenderStage) -> None:
        self.group = group
        self.stage = stage
        self.cube = stage.is_texture_cube
        faces = stage.target.faces if self.cube else (None,)
        self.views = {face: ViewRows() for face in faces}
        self._models: dict[InstancedMesh3D, tuple[float, ...]] = {}
        self._revision = -1
        self._projection = self._view = None

    def add(self, source: InstancedMesh3D) -> None:
        self._models[source] = _IDENTITY
        self._revision = -1

    def set_model(self, source: InstancedMesh3D, matrix: Matrix) -> None:
        model = matrix.get()
        if self._models.get(source) != model:
            self._models[source] = model
            self._revision = -1

    def remove(self, source: InstancedMesh3D) -> None:
        self._models.pop(source, None)
        self._revision = -1
        if not self._models:
            for rows in self.views.values():
                rows.buffer.release()
            self.group.release(self.stage)

    def _sync(self) -> None:
        data = self.group.data
        uniforms = self.stage.uniforms
        projection = uniforms["projection_mat"]
        view = None if self.cube else uniforms["view_mat"]
        if (
            self._revision == data.revision
            and self._projection is projection
            and self._view is view
        ):
            return

        # Matrix.get() returns columns. Distinct transforms are possible
        # when an application moves an individual part of a rigid model.
        models = [
            np.asarray(m).reshape(4, 4).T for m in set(self._models.values())
        ]
        projection_mat = np.asarray(projection.tolist()).T
        bounds = self.group.bounds()
        for face, rows in self.views.items():
            if self.cube:
                # sync_view replaces the projection on every view change.
                # The target binds a different view_mat inside each face.
                camera = self.stage.view
                view_mat = camera.get_view_matrix(
                    mode="cube", face=face
                ).values
            else:
                view_mat = np.asarray(view.tolist()).T
            clip = projection_mat @ view_mat
            # Large camera and group translations can cancel in clip
            # space after the GPU has already rounded world positions.
            scale = np.abs(projection_mat) @ np.abs(view_mat)
            selected = _union(
                bounds.select(clip @ model, scale @ np.abs(model))
                for model in models
            )
            rows.sync(data, selected)

        self._revision = data.revision
        self._projection = projection
        self._view = view

    def current(self) -> ViewRows:
        self._sync()
        face = self.stage.target.bound_face if self.cube else None
        return self.views[face]

    def counts(self) -> tuple[int, int, int, int]:
        """Count unique visible and culled copies, draws and submitted rows."""
        self._sync()
        total = len(self.group.data.matrices)
        if not self.cube:
            n = len(self.views[None].matrices)
            return n, total - n, int(bool(n)), n
        indices = _union(rows.indices for rows in self.views.values())
        visible = total if indices is None else len(indices)
        sizes = [len(rows.matrices) for rows in self.views.values()]
        return visible, total - visible, sum(map(bool, sizes)), sum(sizes)
