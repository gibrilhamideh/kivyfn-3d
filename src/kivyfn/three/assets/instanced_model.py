"""Rigid model instancing with one set of transforms for all mesh parts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kivy.properties import BooleanProperty

from kivyfn.three.assets.instanced_mesh import InstancedMesh3D, InstanceGroup
from kivyfn.three.assets.instances import Instance3D
from kivyfn.three.graph.node import Node3D
from kivyfn.three.graphics.capabilities import get_graphics_capabilities
from kivyfn.three.math.vector import Vector3

if TYPE_CHECKING:
    from kivyfn.three.assets.lod import LODGroup3D
    from kivyfn.three.assets.model_parts import ModelPart
    from kivyfn.three.parsers.glb.blueprint import GlbBlueprint
    from kivyfn.three.parsers.glb.scene import GlbScene
    from kivyfn.three.parsers.obj.blueprint import ObjBlueprint
    from kivyfn.three.types import OverlayAnchor


class InstancedModel3D(InstanceGroup, Node3D):
    """Repeat a rigid blueprint with one stable handle per complete model.

    Each part is a mesh in model space. Parts have their own materials,
    tags and render IDs but share the model's instance list. Constructor
    tags are added to the tags in the selected blueprint scene.
    """

    __events__ = ("on_render_error",)
    pickable = BooleanProperty(False)

    def __init__(
        self,
        blueprint: GlbBlueprint | ObjBlueprint,
        name: str = "",
        *,
        scene: int | GlbScene | None = None,
        tags: set[str] | None = None,
        new_material: bool = True,
        frustum_culling: bool = False,
        cell_size: float | None = None,
        culling_margin: float = 0.0,
        **kwargs,
    ) -> None:
        from kivyfn.three.assets.model_parts import build_parts

        get_graphics_capabilities().require_instancing()
        sources = build_parts(blueprint, scene, new_material=new_material)
        self._init_model(
            (sources,),
            name,
            tags,
            frustum_culling,
            cell_size,
            culling_margin,
            **kwargs,
        )

    def _init_model(
        self,
        levels: tuple[tuple[ModelPart, ...], ...],
        name: str,
        tags: set[str] | None,
        frustum_culling: bool,
        cell_size: float | None,
        culling_margin: float,
        *,
        lod: LODGroup3D | None = None,
        **kwargs,
    ) -> None:
        geometry = tuple(part.geometry for level in levels for part in level)
        self._init_instances(
            geometry, frustum_culling, cell_size, culling_margin, lod
        )
        self._parts: tuple[InstancedMesh3D, ...] = ()
        super().__init__(name=name, **kwargs)
        extra = set(tags or ())
        self._parts = tuple(
            InstancedMesh3D(
                source.geometry,
                source.material,
                name=source.name,
                tags=extra.union(source.tags),
                pickable=self.pickable,
                _model=self,
                _lod_level=index if lod is not None else None,
            )
            for index, level in enumerate(levels)
            for source in level
        )
        for part in self._parts:
            self.add_child(part)

    @property
    def parts(self) -> tuple[InstancedMesh3D, ...]:
        """Mesh groups in draw order. Their materials are editable."""
        return self._parts

    @property
    def part_count(self) -> int:
        return len(self._parts)

    def remove_child(self, child) -> None:
        if child in self._parts:
            raise ValueError("Model parts must stay attached to their owner.")
        super().remove_child(child)

    def clear_children(self) -> None:
        """Remove attachments and retain the built-in mesh parts."""
        for child in tuple(self.children):
            if child not in self._parts:
                self.remove_child(child)

    def on_pickable(self, _model, value: bool) -> None:
        for part in self._parts:
            part.pickable = value

    @property
    def tags(self) -> set[str]:
        """All stage tags used by at least one part."""
        return set().union(*(part.tags for part in self._parts))

    def tag(self, tag: str) -> None:
        for part in self._parts:
            part.tag(tag)

    def untag(self, tag: str) -> None:
        for part in self._parts:
            part.untag(tag)

    def set_tags(self, tags: set[str]) -> None:
        for part in self._parts:
            part.set_tags(tags)

    def _commit_instances(self) -> None:
        super()._commit_instances()
        stages = set()
        for part in self._parts:
            stages.update(part._draws)
            self.scene.overlays.invalidate_bounds(part)
        for stage in stages:
            stage.ask_update()

    def get_anchor_position(self, anchor: OverlayAnchor) -> Vector3:
        if anchor == "origin":
            return Vector3.zero()
        bounds = self.get_local_bounds()
        return Vector3.zero() if bounds is None else bounds.get_anchor(anchor)

    def raycast_instance(
        self, origin: Vector3, direction: Vector3
    ) -> tuple[float, Vector3, Instance3D] | None:
        """Nearest visible part, returning distance, world point and handle."""
        closest = None
        for part in self._parts:
            # World queries use the finest mesh independently of any camera.
            if part.lod_level:
                continue
            hit = part.raycast_instance(origin, direction)
            if hit is not None and (closest is None or hit[0] < closest[0]):
                closest = hit
        return closest

    def intersects_ray(
        self, origin: Vector3, direction: Vector3
    ) -> tuple[float, Vector3] | None:
        hit = self.raycast_instance(origin, direction)
        return None if hit is None else hit[:2]

    @property
    def render_error(self) -> Exception | None:
        for part in self._parts:
            error = part.render_error
            if error is not None:
                return error
        return None

    def on_render_error(self, stage_name: str, error: Exception) -> None:
        """A part failed to draw in the named stage."""

    def retry_render(self) -> None:
        for part in self._parts:
            part.retry_render()
