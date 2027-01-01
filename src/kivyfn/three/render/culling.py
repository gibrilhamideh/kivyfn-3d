"""Per-view streams derived from a group's last committed instance data."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .frustum import InstanceBounds, clip_planes
from .instanced import TransformBuffer
from .lod import LODSelector

if TYPE_CHECKING:
    from kivy.graphics.transformation import Matrix

    from kivyfn.three.assets.geometry import Geometry
    from kivyfn.three.assets.instanced_mesh import InstancedMesh3D
    from kivyfn.three.assets.instances import InstanceCollection
    from kivyfn.three.assets.lod import LODGroup3D
    from kivyfn.three.render.stage import RenderStage


_IDENTITY = tuple(np.eye(4).ravel())


class InstanceCulling:
    """Share one local spatial index across all parts, cameras and lights."""

    def __init__(
        self,
        data: InstanceCollection,
        geometry: tuple[Geometry, ...],
        cell_size: float | None,
        enabled: bool = True,
        lod: LODGroup3D | None = None,
        margin: float = 0.0,
    ) -> None:
        self.data = data
        self.enabled = enabled
        self.lod = lod
        self.cell_size = cell_size
        self.margin = margin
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
        self.packed: np.ndarray | None = None
        self.matrices = np.empty((0, 3, 4), np.float32)
        self.dirty_range = (0, 0)
        self.revision = 0
        self._source_revision = -1

    def sync(
        self, data: InstanceCollection, indices: np.ndarray | None
    ) -> None:
        rows = data.matrices
        if self.packed is not None:
            self.packed = None
            self.indices = None
            self._source_revision = -1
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

    def sync_faded(
        self, data: InstanceCollection, indices: np.ndarray, fades: np.ndarray
    ) -> None:
        """Interleave a signed cutoff with each affine transform."""
        same = (
            self.packed is not None
            and self._source_revision == data.revision
            and np.array_equal(self.indices, indices)
        )
        if same:
            if np.array_equal(self.packed[:, 12], fades):
                return
        else:
            self.packed = np.empty((len(indices), 13), np.float32)
            self.matrices = self.packed[:, :12].reshape(-1, 3, 4)
            self.matrices[:] = data.matrices[indices]
            self.indices = indices
            self._source_revision = data.revision
        self.packed[:, 12] = fades
        self.dirty_range = 0, len(indices)
        self.revision += 1

    def is_primary(self, index: int) -> bool:
        """Pick the dominant mesh without depending on the dither pattern."""
        if self.packed is None:
            return True
        cutoff = self.packed[index, 12]
        return cutoff == 0 or cutoff >= 0.5 or -0.5 < cutoff < 0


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
        # Without culling a cube can reuse one upload across all faces.
        self.per_face = self.cube and group.enabled
        faces = stage.target.faces if self.per_face else (None,)
        lod = group.lod
        count = lod.level_count if lod is not None else 1
        self.views = tuple(
            {face: ViewRows() for face in faces} for _ in range(count)
        )
        self._selector = None
        self._first = 0
        self._skipped = 0
        self._visible = (0,) * count
        self._bias = None
        self._fade_width = 0.0
        self.transitions = 0
        self._hidden: set[InstancedMesh3D] = set()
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

    def set_visible(self, source: InstancedMesh3D, visible: bool) -> None:
        if visible:
            self._hidden.discard(source)
        else:
            self._hidden.add(source)
        self._revision = -1

    def remove(self, source: InstancedMesh3D) -> None:
        self._hidden.discard(source)
        self._models.pop(source, None)
        self._revision = -1
        if not self._models:
            for views in self.views:
                for rows in views.values():
                    rows.buffer.release()
            self.group.release(self.stage)

    def _sync(self) -> None:
        lod = self.group.lod
        if lod is not None:
            scale = lod.stage_lod_bias.get(self.stage.name, 1.0)
            bias = scale * lod.lod_bias
            width = lod.fade_width if self.stage.lod_fade_active else 0.0
            if bias != self._bias or width != self._fade_width:
                self._bias = bias
                self._fade_width = width
                limits = tuple(level.screen_height for level in lod.levels)
                self._selector = LODSelector(limits, lod.hysteresis, width)
                self._revision = -1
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
        active = self._models.keys() - self._hidden
        matrices = {self._models[source] for source in active}
        models = [np.asarray(m).reshape(4, 4).T for m in matrices]
        projection_mat = np.asarray(projection.tolist()).T
        bounds = self.group.bounds()
        selections = {}
        clips = []
        for face in self.views[0]:
            if self.cube and not self.group.enabled:
                selections[face] = None
                continue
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
            clips = [clip @ model for model in models]
            selected = None
            if self.group.enabled and clips:
                # Large camera and group translations can cancel in clip
                # space after the GPU has already rounded world positions.
                scale = np.abs(projection_mat) @ np.abs(view_mat)
                offsets = None
                if margin := self.group.margin:
                    # Use world plane normals before applying model scale.
                    # Retain the unmodified clip transforms for LOD.
                    normals = clip_planes(clip[:, :3])
                    offsets = margin * np.linalg.norm(normals, axis=1)
                selected = _union(
                    bounds.select(matrix, scale @ np.abs(model), offsets)
                    for matrix, model in zip(clips, models)
                )
            selections[face] = selected

        if self._selector is None:
            for face, selected in selections.items():
                self.views[0][face].sync(data, selected)
        else:
            self._sync_levels(
                active, models if self.cube else clips, selections
            )

        self._revision = data.revision
        self._projection = projection
        self._view = view

    def _sync_levels(self, active, transforms, selections) -> None:
        group = self.group
        data = group.data
        available = sorted({part.lod_level for part in active})
        self.transitions = 0
        if not available:
            self._visible = (0,) * len(self.views)
            self._skipped = 0
            return
        chosen = _union(selections.values())
        self._first = available[0]
        self._skipped = (
            0 if chosen is None else len(data.matrices) - len(chosen)
        )
        # With hidden or missing levels, keep the nearest complete
        # substitute. Fading against an absent draw would punch holes.
        if self._fade_width and len(available) == len(self.views):
            levels, fades, self._visible = self._selector.select_faded(
                data, chosen, transforms, group.bounds(), self._bias
            )
            self.transitions = sum(map(len, levels)) - sum(self._visible)
            for views, indices, values in zip(self.views, levels, fades):
                views[None].sync_faded(data, indices, values)
            return

        # Pick once per light. Neighbouring faces must agree at seams.
        eye = self.stage.view.get_camera_position() if self.cube else None
        levels = self._selector.select(
            data, chosen, transforms, group.bounds(), self._bias, eye
        )

        # Tags can restrict a stage to a subset of levels. Use the nearest
        # available substitute, preferring the finer one in a tie.
        if len(available) != len(levels):
            levels = list(levels)
            for i, indices in enumerate(levels):
                if i not in available and len(indices):
                    target = min(available, key=lambda j: abs(i - j))
                    levels[target] = np.union1d(levels[target], indices)
                    levels[i] = indices[:0]

        self._visible = tuple(map(len, levels))
        for face, selected in selections.items():
            if self.cube and selected is not None:
                mask = np.zeros(len(data.matrices), dtype=bool)
                mask[selected] = True
                streams = (ids[mask[ids]] for ids in levels)
            else:
                streams = levels
            for views, indices in zip(self.views, streams):
                if self._fade_width:
                    fades = np.zeros(len(indices), np.float32)
                    views[face].sync_faded(data, indices, fades)
                else:
                    views[face].sync(data, indices)

    def current(self, level: int | None = None) -> ViewRows:
        self._sync()
        face = self.stage.target.bound_face if self.per_face else None
        return self.views[level or 0][face]

    def counts(self, level: int | None = None) -> tuple[int, int, int, int]:
        """Count unique visible and culled copies, draws and submitted rows."""
        self._sync()
        views = self.views[level or 0]
        if level is not None:
            visible = self._visible[level]
            skipped = self._skipped if level == self._first else 0
        else:
            total = len(self.group.data.matrices)
            if self.cube:
                indices = _union(rows.indices for rows in views.values())
                visible = total if indices is None else len(indices)
            else:
                visible = len(views[None].matrices)
            skipped = total - visible
        if not self.per_face:
            submitted = len(views[None].matrices)
            calls = self.stage.target.frame_count if submitted else 0
            return visible, skipped, calls, submitted * calls
        sizes = [len(rows.matrices) for rows in views.values()]
        return visible, skipped, sum(map(bool, sizes)), sum(sizes)
