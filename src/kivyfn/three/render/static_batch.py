"""Stage-local static draws. Source objects stay in the scene graph."""

from __future__ import annotations

from collections.abc import Iterator
from math import floor
from typing import TYPE_CHECKING

import numpy as np
from kivy.graphics import InstructionGroup

from kivyfn.three.assets.geometry import Geometry
from kivyfn.three.assets.instanced_mesh import InstancedMesh3D
from kivyfn.three.assets.object3d import Object3D
from kivyfn.three.graph.static_batch import StaticBatch3D
from kivyfn.three.render.instances import RenderInstance, RenderInstanceManager
from kivyfn.three.render.stage import RenderStage

if TYPE_CHECKING:
    from kivyfn.three.scene.registry import SceneRegistry


# Keep both the index buffer length and vertex offsets safe for Kivy Mesh.
_LIMIT = 65535
_POSITION = (b"v_pos", 3, "float")
_ATTRIBUTES = {
    _POSITION,
    (b"v_normal", 3, "float"),
    (b"v_tangent", 4, "float"),
    (b"v_uv", 2, "float"),
    (b"v_color", 3, "float"),
    (b"v_color", 4, "float"),
}


def _can_share_material(obj: Object3D) -> bool:
    color = obj.material.base_color
    return (
        len(color) == 4
        and color[3] == 1
        and not {"model_mat", "normal_mat"}.intersection(obj.material.custom)
    )


def _compatible(g: Geometry) -> bool:
    offset = 0
    for field in g.fmt:
        if not isinstance(field, tuple) or field not in _ATTRIBUTES:
            return False
        name, size, _ = field
        if (
            name == b"v_color"
            and size == 4
            and np.any(g.vertices[offset + 3 :: g.stride] != 1)
        ):
            return False
        offset += size
    return (
        g.mode == "triangles"
        and not g.has_skin
        and not g.has_morph_targets
        and not g.morph_targets
        and g.vertices.dtype == np.float32
        and g.indices.dtype == np.uint16
        and g.vertices.ndim == g.indices.ndim == 1
        and 0 < g.index_count <= _LIMIT
        and g.index_count % 3 == 0
        and 0 < g.vertex_count <= _LIMIT
        and g.fmt[0] == _POSITION
    )


def _bake(vertices: np.ndarray, obj: Object3D) -> None:
    """Transform a private copy, including the pivot in the local matrix."""
    matrix = obj.local_matrix.values
    linear = matrix[:3, :3]
    vertices[:, :3] = vertices[:, :3] @ linear.T + matrix[:3, 3]
    offset = 3
    for name, size, _ in obj.geometry.fmt[1:]:
        if name in (b"v_normal", b"v_tangent"):
            xyz = vertices[:, offset : offset + 3]
            if name == b"v_normal":
                xyz[:] = xyz @ np.linalg.inv(linear)
            else:
                xyz[:] = xyz @ linear.T
                if np.linalg.det(linear) < 0:
                    vertices[:, offset + 3] *= -1
            length = np.linalg.norm(xyz, axis=1, keepdims=True)
            np.divide(xyz, length, out=xyz, where=length > 0)
        offset += size


def _combine(objects: list[Object3D]) -> Geometry:
    first = objects[0].geometry
    rows = sum(obj.geometry.vertex_count for obj in objects)
    count = sum(obj.geometry.index_count for obj in objects)
    vertices = np.empty((rows, first.stride), dtype=np.float32)
    indices = np.empty(count, dtype=np.uint16)
    row = start = 0
    for obj in objects:
        g = obj.geometry
        end = row + g.vertex_count
        stop = start + g.index_count
        if int(g.indices.max()) >= g.vertex_count:
            raise ValueError(f"Invalid vertex index in {obj.name!r}.")
        vertices[row:end] = g.vertices.reshape(-1, first.stride)
        _bake(vertices[row:end], obj)
        np.add(g.indices, row, out=indices[start:stop])
        row, start = end, stop

    return Geometry(
        fmt=list(first.fmt),
        vertices=vertices.ravel(),
        indices=indices,
        has_tangents=first.has_tangents,
        has_colors=first.has_colors,
        texture=first.texture,
    )


class _Slot(InstructionGroup):
    """Keep the source's place even when a preceding draw includes it."""

    def __init__(self, owner: StaticBatch3D, source: Object3D) -> None:
        super().__init__()
        self.owner = owner
        self.source = source
        self.material = source.material
        self.shareable = _can_share_material(source)
        self.instance: RenderInstance | None = None
        self.count = 0

    def key(self) -> tuple | None:
        obj = self.source
        if (
            not self.shareable
            or obj.morph_weights
            or not _compatible(obj.geometry)
        ):
            return None
        cell = None
        size = self.owner.cell_size
        if size is not None:
            position = obj.local_matrix.values[:3, 3]
            cell = tuple(floor(float(x) / size) for x in position)
        g = obj.geometry
        return (
            self.owner,
            id(obj.material),
            tuple(g.fmt),
            g.has_tangents,
            g.has_colors,
            id(g.texture),
            cell,
        )

    def release(self) -> None:
        if self.instance is not None:
            self.clear()
            self.instance.destroy()
            self.instance = None
            self.count = 0

    def sync(self, instance: RenderInstance, count: int) -> None:
        node = self.owner if count > 1 else self.source
        model = node.world_matrix
        instance.sync_transform(model, model.to_normal())


def _runs(
    stage: RenderStage, dirty: set[StaticBatch3D]
) -> Iterator[list[_Slot]]:
    """Only merge consecutive draws. Unrelated instructions are barriers."""
    run = []
    key = None
    rows = count = 0
    for item in stage.target.render_group.children:
        # A different owner may become visible independently. Keep its
        # place even when all of its slots are currently hidden.
        if run and (
            not isinstance(item, _Slot) or item.owner is not run[0].owner
        ):
            yield run
            run = []
        if (
            not isinstance(item, _Slot)
            or item.owner not in dirty
            or not item.source.visible_in_tree
        ):
            continue
        current = item.key()
        g = item.source.geometry
        if run and (
            current is None
            or current != key
            or rows + g.vertex_count > _LIMIT
            or count + g.index_count > _LIMIT
        ):
            yield run
            run = []

        if not run:
            key = current
            rows = count = 0
        run.append(item)
        rows += g.vertex_count
        count += g.index_count
    if run:
        yield run


class StaticBatchManager:
    """Own stage slots and rebuild only on explicit or queued changes."""

    def __init__(self, instances: RenderInstanceManager) -> None:
        self._instances = instances
        self.pending: set[StaticBatch3D] = set()
        self.slots: dict[RenderStage, dict[int, _Slot]] = {}
        self._dirty: dict[RenderStage, set[StaticBatch3D]] = {}
        self._moved: set[StaticBatch3D] = set()

    def add(self, obj: Object3D, stage: RenderStage) -> bool:
        owner = obj.parent
        if not isinstance(owner, StaticBatch3D) or obj.is_skinned_mesh:
            return False
        if stage.use_render_id or isinstance(obj, InstancedMesh3D):
            return False
        if owner.stages is not None and stage.name not in owner.stages:
            return False

        slot = _Slot(owner, obj)
        self.slots.setdefault(stage, {})[id(obj)] = slot
        stage.add(slot)
        self._dirty.setdefault(stage, set()).add(owner)
        return True

    def remove(self, obj: Object3D, stage: RenderStage) -> bool:
        slots = self.slots.get(stage)
        if not slots:
            return False
        slot = slots.pop(id(obj), None)
        if slot is None:
            # An ordinary descendant may have separated two runs.
            bindings = self._instances.instances_of(object3d=obj)
            if stage.name in bindings:
                self._check_gap(stage, bindings[stage.name].group)
            return False
        if slots:
            self._check_gap(stage, slot)
        stage.remove(slot)
        slot.release()
        if slots:
            self._dirty.setdefault(stage, set()).add(slot.owner)
        else:
            del self.slots[stage]
            self._dirty.pop(stage, None)
        return True

    def _check_gap(self, stage: RenderStage, group: InstructionGroup) -> None:
        children = stage.target.render_group.children
        try:
            index = children.index(group)
        except ValueError:
            return
        if 0 < index < len(children) - 1:
            left, right = children[index - 1], children[index + 1]
            if (
                isinstance(left, _Slot)
                and isinstance(right, _Slot)
                and left.owner is right.owner
            ):
                self._dirty.setdefault(stage, set()).add(left.owner)

    def refresh(self, registry: SceneRegistry) -> None:
        # An explicit buffer edit can also affect ordinary draws and ID
        # passes, even when the geometry is shared across several batches.
        geometries = {
            id(obj.geometry): obj.geometry
            for owner in self.pending
            for obj in owner.children
            if owner.is_object3d(obj)
        }
        for geometry in geometries.values():
            if (
                geometry.index_count
                and int(geometry.indices.max()) >= geometry.vertex_count
            ):
                raise ValueError("Invalid vertex index in static geometry.")
            geometry.compute_bounds()
        self.pending.clear()
        for object_id in registry.object_ids:
            obj = registry.object_by_id(object_id)
            if obj is None or id(obj.geometry) not in geometries:
                continue
            self.changed(obj)
            bindings = self._instances.instances_of(object3d=obj)
            for instance in bindings.values():
                instance.refresh_geometry(obj.geometry)

    def changed(self, obj: Object3D) -> None:
        if isinstance(obj.parent, StaticBatch3D):
            for stage, slots in self.slots.items():
                if id(obj) in slots:
                    self._dirty.setdefault(stage, set()).add(obj.parent)

    def material_changed(self, obj: Object3D) -> None:
        if not isinstance(obj.parent, StaticBatch3D):
            return
        shareable = _can_share_material(obj)
        for stage, slots in self.slots.items():
            slot = slots.get(id(obj))
            if slot is None:
                continue
            if (
                slot.material is not obj.material
                or slot.shareable != shareable
            ):
                slot.material = obj.material
                slot.shareable = shareable
                self._dirty.setdefault(stage, set()).add(slot.owner)
            elif slot.instance is not None:
                slot.instance.set_material(obj.material)
                stage.ask_update()

    def moved(self, owner: StaticBatch3D) -> None:
        self._moved.add(owner)

    def flush(self) -> None:
        if not self._dirty and not self._moved:
            return

        # A depth pass and a color pass can share the same baked arrays.
        # Each still owns its Kivy instructions and transform bindings.
        baked: dict[tuple[int, ...], Geometry] = {}
        for stage, slots in self.slots.items():
            dirty = self._dirty.get(stage)
            if dirty:
                self._rebuild(stage, slots, dirty, baked)
            moved = self._moved - dirty if dirty else self._moved
            if moved:
                for slot in slots.values():
                    if slot.owner in moved and slot.instance is not None:
                        slot.sync(slot.instance, slot.count)
                        stage.ask_update()

        self._dirty.clear()
        self._moved.clear()

    def _rebuild(
        self,
        stage: RenderStage,
        slots: dict[int, _Slot],
        dirty: set[StaticBatch3D],
        baked: dict[tuple[int, ...], Geometry],
    ) -> None:
        # Prepare all draws first so a failed bake keeps the prior mesh.
        draws = []
        for run in _runs(stage, dirty):
            leader = run[0]
            obj = leader.source
            geometry = obj.geometry
            if len(run) > 1:
                key = tuple(id(slot.source) for slot in run)
                if key not in baked:
                    baked[key] = _combine([slot.source for slot in run])
                geometry = baked[key]
            instance = RenderInstance(
                geometry=geometry,
                material=obj.material,
                stage=stage,
                render_id=None,
            )
            instance.sync_morph(weights=tuple(obj.morph_weights))
            leader.sync(instance, len(run))
            draws.append((leader, instance, len(run)))

        for slot in slots.values():
            if slot.owner in dirty:
                slot.release()
        for leader, instance, count in draws:
            leader.instance = instance
            leader.count = count
            leader.add(instance.group)
        stage.ask_update()

    def draws(
        self, stage: RenderStage, attached: set
    ) -> Iterator[tuple[RenderInstance, int]]:
        for slot in self.slots.get(stage, {}).values():
            if slot.instance is not None and slot in attached:
                yield slot.instance, slot.count
