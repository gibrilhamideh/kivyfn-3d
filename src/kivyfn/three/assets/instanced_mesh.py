"""Many independently transformed copies of one rigid mesh."""

from __future__ import annotations

from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np
from kivy.clock import Clock

from kivyfn.three.assets.geometry import Geometry, GeometryBounds
from kivyfn.three.assets.instances import Instance3D, InstanceCollection
from kivyfn.three.assets.material import Material
from kivyfn.three.assets.object3d import Object3D
from kivyfn.three.collision.instanced import InstanceCollider
from kivyfn.three.graphics.capabilities import get_graphics_capabilities
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3

if TYPE_CHECKING:
    from kivyfn.three.assets.instanced_model import InstancedModel3D
    from kivyfn.three.assets.lod import LODGroup3D
    from kivyfn.three.render.culling import InstanceCulling
    from kivyfn.three.render.instanced import InstancedDraw, TransformBuffer
    from kivyfn.three.render.stage import RenderStage
    from kivyfn.three.scene.scene import Scene


def validate_geometry(geometry: Geometry) -> None:
    if (
        geometry.has_skin
        or geometry.has_morph_targets
        or geometry.morph_targets
    ):
        raise ValueError("InstancedMesh3D requires rigid geometry.")
    if (
        geometry.mode != "triangles"
        or geometry.vertices.dtype != np.float32
        or geometry.indices.dtype != np.uint16
        or geometry.vertices.ndim != 1
        or geometry.indices.ndim != 1
        or not geometry.vertex_count
        or geometry.vertices.size % geometry.stride
        or (geometry.index_count or geometry.vertex_count) % 3
    ):
        raise ValueError(
            "Expected float32 triangles and optional uint16 indices."
        )
    if (
        geometry.index_count
        and geometry.indices.max().item() >= geometry.vertex_count
    ):
        raise ValueError("An index is outside the source vertex buffer.")
    names = set()
    for name, size, kind in geometry.fmt:
        if (
            kind != "float"
            or size not in (1, 2, 3, 4)
            or not isinstance(name, bytes)
            or not name
            or b"\0" in name
            or name.startswith(b"kfn_")
            or name in names
        ):
            raise ValueError(f"Unsupported vertex attribute {name!r}.")
        names.add(name)
    if geometry.fmt[0] != (b"v_pos", 3, "float"):
        raise ValueError("Instanced geometry must start with vec3 v_pos.")


class InstanceGroup:
    """One set of stable handles shared by every primitive in a group."""

    scene: Scene | None
    _data: InstanceCollection
    _instance_buffer: TransformBuffer | None = None
    _culling: InstanceCulling | None = None

    def _init_instances(
        self,
        geometry: tuple[Geometry, ...],
        frustum_culling: bool,
        cell_size: float | None,
        culling_margin: float,
        lod: LODGroup3D | None = None,
    ) -> None:
        if not isinstance(frustum_culling, bool):
            raise TypeError("frustum_culling must be a bool.")
        if cell_size is not None:
            if isinstance(cell_size, bool) or not isinstance(cell_size, Real):
                raise TypeError("cell_size must be a real number.")
            if not isfinite(cell_size) or cell_size <= 0:
                raise ValueError("cell_size must be finite and positive.")
            if not frustum_culling:
                raise ValueError("cell_size requires frustum_culling=True.")
            cell_size = float(cell_size)
        if isinstance(culling_margin, bool) or not isinstance(
            culling_margin, Real
        ):
            raise TypeError("culling_margin must be a real number.")
        if not isfinite(culling_margin) or culling_margin < 0:
            raise ValueError("culling_margin must be finite and nonnegative.")
        if culling_margin and not frustum_culling:
            raise ValueError("culling_margin requires frustum_culling=True.")

        self._data = InstanceCollection(self._mark_instances_dirty)
        if frustum_culling or lod is not None:
            from kivyfn.three.render.culling import InstanceCulling

            self._culling = InstanceCulling(
                self._data,
                geometry,
                cell_size,
                frustum_culling,
                lod,
                float(culling_margin),
            )

    @property
    def frustum_culling(self) -> bool:
        """Whether each view filters the group's visible copies."""
        return self._culling is not None and self._culling.enabled

    @property
    def cell_size(self) -> float | None:
        """Optional grid spacing in group-local units."""
        return self._culling.cell_size if self._culling else None

    @property
    def culling_margin(self) -> float:
        """Extra visibility distance in world units for displaced vertices."""
        return self._culling.margin if self._culling else 0.0

    @property
    def instance_count(self) -> int:
        return self._data.instance_count

    @property
    def visible_instance_count(self) -> int:
        return self._data.visible_instance_count

    @property
    def instances(self) -> tuple[Instance3D, ...]:
        return self._data.instances

    def add_instance(
        self,
        translation: Vector3 | None = None,
        rotation: Quaternion | None = None,
        scale: Vector3 | None = None,
    ) -> Instance3D:
        return self._data.add_instance(
            translation=translation, rotation=rotation, scale=scale
        )

    def add_instances(
        self, translations: np.ndarray
    ) -> tuple[Instance3D, ...]:
        """Add translations from an (N, 3) array and return stable handles."""
        return self._data.add_instances(translations=translations)

    def set_translations(self, translations: np.ndarray) -> None:
        """Update every live copy in insertion order, including hidden ones."""
        self._data.set_translations(translations)

    def remove_instance(self, instance: Instance3D) -> None:
        self._data.remove_instance(instance)

    def clear_instances(self) -> None:
        self._data.clear_instances()

    def _commit_instances(self) -> None:
        self._data.commit()

    def _mark_instances_dirty(self) -> None:
        if self.scene is not None:
            self.scene.renderer.queue_instances(self)


class InstancedMesh3D(InstanceGroup, Object3D):
    """One shared rigid mesh with stable handles and group-local transforms."""

    __events__ = ("on_render_error",)

    def __init__(
        self,
        geometry: Geometry,
        material: Material,
        name: str = "",
        *,
        frustum_culling: bool = False,
        cell_size: float | None = None,
        culling_margin: float = 0.0,
        _model: InstancedModel3D | None = None,
        _lod_level: int | None = None,
        **kwargs,
    ) -> None:
        # The owning model already checked the context and its primitives.
        self._model = _model
        self._lod_level = _lod_level
        if _model is None:
            validate_geometry(geometry)
            get_graphics_capabilities().require_instancing()
            self._init_instances(
                (geometry,), frustum_culling, cell_size, culling_margin
            )
        else:
            self._data = _model._data
            self._culling = _model._culling
        self._draws: dict[RenderStage, InstancedDraw] = {}
        super().__init__(
            geometry=geometry, material=material, name=name, **kwargs
        )
        self.collider = InstanceCollider(self)

    @property
    def lod_level(self) -> int | None:
        """Zero-based detail level, or None outside an LOD group."""
        return self._lod_level

    @property
    def instance_owner(self) -> InstancedMesh3D | InstancedModel3D:
        """The node that owns these copies and receives picking events."""
        return self if self._model is None else self._model

    def get_geometry_bounds(self) -> GeometryBounds | None:
        """Group-local bounds of visible copies at the last renderer flush."""
        return self.collider.local_bounds()

    def raycast_instance(
        self, origin: Vector3, direction: Vector3
    ) -> tuple[float, Vector3, Instance3D] | None:
        """Pick the nearest visible copy from the last renderer flush.

        Return world distance, world hit point and the stable instance handle.
        Call scene.renderer.flush() first to include pending scene edits.
        """
        return self.collider.raycast_instance(origin, direction)

    def set_morph_weights(self, weights: tuple[float, ...]) -> None:
        if weights:
            raise ValueError("Instanced meshes do not support morph weights.")

    def _commit_instances(self) -> None:
        super()._commit_instances()
        for stage in self._draws:
            stage.ask_update()

    @property
    def render_error(self) -> Exception | None:
        """First failed stage, if any. Other stages can continue drawing."""
        for draw in self._draws.values():
            if draw.error is not None:
                return draw.error
        return None

    def _report_error(self, stage: RenderStage, error: Exception) -> None:
        # Notify outside Kivy's Cython draw callback, after restoring state.
        def notify(_dt):
            draw = self._draws.get(stage)
            if draw is not None and draw.error is error:
                self.dispatch("on_render_error", stage.name, error)
                if self._model is not None:
                    self._model.dispatch("on_render_error", stage.name, error)

        Clock.schedule_once(notify, 0)

    def on_render_error(self, stage_name: str, error: Exception) -> None:
        """A failed draw pauses this mesh in the affected stage."""

    def retry_render(self) -> None:
        """Retry failed draws after correcting a shader or restoring GL."""
        for draw in self._draws.values():
            if draw.error is not None:
                draw.retry()
