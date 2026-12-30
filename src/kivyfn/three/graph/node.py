# kivyfn/three/graph/node.py

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Iterator,
    TypeGuard,
    TypeVar,
    overload,
)

from kivy.event import EventDispatcher
from kivy.uix.widget import Widget
from kivy.properties import (
    BooleanProperty,
    ListProperty,
    ObjectProperty,
    StringProperty,
    DictProperty,
)

from kivyfn.three.types import SceneObject, RenderableObject, WalkFilter, OverlayAnchor
from kivyfn.three.overlays.overlay import Overlay
from kivyfn.three.math.vector import Vector3, Vector2
from kivyfn.three.math.transform import Transform

if TYPE_CHECKING:
    from kivyfn.three.scene import Scene
    from kivyfn.three.math.quaternion import Quaternion
    from kivyfn.three.math.matrix import Matrix4
    from kivyfn.three.assets.object3d import Object3D
    from kivyfn.three.skinning.skinned_mesh import SkinnedMesh3D
    from kivyfn.three.skinning.skinned_model import SkinnedModel3D
    from kivyfn.three.lights.sources.base import Light3D
    from kivyfn.three.controls.interaction import InteractionEvent
    from kivyfn.three.behaviors.behavior import Behavior
    from kivyfn.three.assets.geometry import GeometryBounds



NodeFilter = Literal[
    "all",
    "lights",
    "nodes",
    "objects",
    "renderables",
    "skinned_model",
    "skinned_mesh",
]

NodeKind = Literal[
    "light",
    "node",
    "object",
    "skinned_model",
    "skinned_mesh",
]

NodeSearchField = Literal[
    "name",
    "asset_name",
]


B = TypeVar("B", bound="Behavior")


class Node3D(EventDispatcher):
    scene: Scene | None = ObjectProperty(None, allownone=True)
    uid: str | None = StringProperty(None, allownone=True)
    name: str = StringProperty("")
    asset_name: str = StringProperty("")
    visible: bool = BooleanProperty(True)

    children: list[SceneObject] = ListProperty([])
    parent: SceneObject  | None = ObjectProperty(
        None,
        allownone=True,
    )
    extras: dict = DictProperty()

    origin: Vector3 = ObjectProperty(Vector3.zero())

    transform: Transform = ObjectProperty()

    __events__ = (
        "on_press",
        "on_release",
        "on_drag",
        "on_transform_dirty",
        "on_visibility_dirty",
        "on_enter_scene",
        "on_leave_scene",

    )

    def __init__(
        self,
        name: str = "",
        transform: Transform | None = None,
        uid: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.uid = uid
        self.name = name
        self.transform = transform or Transform()

        self.behaviors: dict[str, Behavior] = {}
        self._overlays: dict[str, Overlay] = {}

        self._local_matrix = self.transform.to_matrix4(
            origin=self.origin,
        )

        self._world_matrix = self._local_matrix.copy()

        self._local_matrix_dirty = False
        self._world_matrix_dirty = False

        self._graph_start = 0
        self._graph_end = 0


    def __repr__(self) -> str:
        return (
            "Node3D("
            f"name={self.name!r}, "
            f"children={len(self.children)}, "
            f"visible={self.visible}"
            ")"
        )

    # =================================== #
    # Matrix 
    # =================================== #
    def _set_local_matrix(
        self,
        matrix: Matrix4,
    ) -> None:
        self._local_matrix = matrix

    def _set_world_matrix(
        self,
        matrix: Matrix4,
    ) -> None:
        self._world_matrix = matrix

    # =================================== #
    # Matrices
    # =================================== #
    @property
    def local_matrix(self) -> Matrix4:
        return self._local_matrix

    @property
    def world_matrix(self) -> Matrix4:
        return self._world_matrix

    @property
    def world_position(self) -> Vector3:
        return self.world_matrix.transform_point(Vector3(0.0, 0.0, 0.0))

    @property
    def world_forward(self) -> Vector3:
        return self.world_matrix.transform_direction(
            Vector3(0.0, 0.0, -1.0)
        ).normalize()

    # =================================== #
    # Transform State
    # =================================== #
    @property
    def translation(self) -> Vector3:
        return self.transform.translation.copy()

    @property
    def rotation(self) -> Quaternion:
        return self.transform.rotation.copy()

    @property
    def scale(self) -> Vector3:
        return self.transform.scale.copy()

    # =================================== #
    # Translation
    # =================================== #
    def set_translation(
        self,
        translation: Vector3,
    ) -> None:
        self.transform.set_translation(translation)
        self.mark_transform_dirty()

    def translate_by(
        self,
        offset: Vector3,
    ) -> None:
        self.transform.translate_by(offset)
        self.mark_transform_dirty()

    # =================================== #
    # Scale
    # =================================== #
    def set_scale(
        self,
        scale: Vector3,
    ) -> None:
        self.transform.set_scale(scale)
        self.mark_transform_dirty()

    def scale_by(
        self,
        factor: Vector3,
    ) -> None:
        self.transform.scale_by(factor)
        self.mark_transform_dirty()

    # =================================== #
    # Rotation
    # =================================== #
    def set_rotation(
        self,
        rotation: Quaternion,
    ) -> None:
        self.transform.set_rotation(rotation)
        self.mark_transform_dirty()

    def rotate_by(
        self,
        angle_degrees: float,
        axis: Vector3,
    ) -> None:
        self.transform.rotate_by(angle_degrees, axis)
        self.mark_transform_dirty()


    def set_morph_weights(
        self,
        weights: tuple[float, ...],
    ) -> None:
        for child in self.children:
            child.set_morph_weights(weights)

    # =================================== #
    # Dirty Propagation
    # =================================== #
    def mark_transform_dirty(self) -> None:
        self._local_matrix_dirty = True
        self._world_matrix_dirty = True
        if self.scene is not None:
            self.scene.renderer.queue_transform(self)

        self.dispatch("on_transform_dirty")

    def mark_visibility_dirty(self) -> None:
        if self.scene is not None:
            self.scene.renderer.queue_visibility(self)

        self.dispatch("on_visibility_dirty")

    def mark_world_matrix_dirty(self) -> None:
        self._world_matrix_dirty = True


    # =================================== #
    # Events
    # =================================== #
    def on_transform_dirty(self) -> None:
        pass

    def on_visibility_dirty(self) -> None:
        pass

    def on_enter_scene(self, scene: Scene) -> None:
        pass

    def on_leave_scene(self, scene: Scene) -> None:
        pass


    # =================================== #
    # Relationships
    # =================================== #
    def add_child(
        self,
        child,
    ) -> None:
        if child.parent is self:
            return

        if child.parent is not None:
            child.parent.remove_child(child)

        self.children.append(child)
        child.parent = self

        if self.scene is not None:
            child._enter_scene(self.scene)


        child.mark_transform_dirty()
        child.mark_visibility_dirty()


    def remove_child(
        self,
        child,
    ) -> None:
        if child.parent is not self:
            return

        if child.scene is not None:
            child._leave_scene()

        self.children.remove(child)
        child.parent = None

    def clear_children(self) -> None:
        for child in list(self.children):
            self.remove_child(child)

    # =================================== #
    # Overlays
    # =================================== #
    def attach_overlay(
        self,
        widget: Widget,
        *,
        name: str,
        stage: str,
        anchor: OverlayAnchor = "origin",
        anchor_hint: Vector2 | None = None,
        world_offset: Vector3 | None = None,
        screen_offset: Vector2 | None = None,
        hide_when_offscreen: bool = True,
    ) -> Overlay:
        if name in self._overlays:
            raise ValueError(
                f"Overlay {name!r} already exists on node {self.name!r}."
            )

        overlay = Overlay(
            name=name,
            target=self,
            widget=widget,
            stage=stage,
            anchor=anchor,
            anchor_hint=anchor_hint,
            world_offset=world_offset,
            screen_offset=screen_offset,
            hide_when_offscreen=hide_when_offscreen,
        )

        self._overlays[name] = overlay

        if self.scene is not None:
            self.scene.overlays.activate(overlay)
        else:
            overlay.hide()

        return overlay


    def detach_overlay(
        self,
        name: str,
    ) -> None:
        overlay = self._overlays.get(name)

        if overlay is None:
            raise ValueError(
                f"Overlay {name!r} not found on node {self.name!r}."
            )

        if self.scene is not None:
            self.scene.overlays.deactivate(overlay)
        else:
            overlay.hide()

        self._overlays.pop(name)


    def get_overlay(
        self,
        name: str,
    ) -> Overlay | None:
        return self._overlays.get(name)


    def require_overlay(
        self,
        name: str,
    ) -> Overlay:
        overlay = self.get_overlay(name)

        if overlay is None:
            raise ValueError(
                f"Overlay {name!r} not found on node {self.name!r}."
            )

        return overlay


    def has_overlay(
        self,
        name: str,
    ) -> bool:
        return name in self._overlays


    def overlays(
        self,
    ) -> dict[str, Overlay]:
        return dict(self._overlays)


    def clear_overlays(
        self,
    ) -> None:
        for name in list(self._overlays):
            self.detach_overlay(name)

    # =================================== #
    # Overlay Anchors
    # =================================== #

    def get_local_bounds(
        self,
    ) -> GeometryBounds | None:

        from kivyfn.three.assets.geometry import GeometryBounds
        world_to_local = self.world_matrix.copy().inverse()
        points: list[Vector3] = []

        for renderable in self.walk(
            filter="renderables",
        ):
            bounds = renderable.get_geometry_bounds()
            if bounds is None:
                continue

            for corner in bounds.corners():
                world_position = (
                    renderable.world_matrix.transform_point(
                        corner,
                    )
                )

                local_position = world_to_local.transform_point(
                    world_position,
                )

                points.append(local_position)

        if not points:
            return None

        return GeometryBounds.from_points(points)

    def get_anchor_position(
        self,
        anchor: OverlayAnchor,
    ) -> Vector3:
        if anchor == "origin":
            return Vector3.zero()

        bounds = self.get_local_bounds()

        if bounds is None:
            raise ValueError(
                f"Node3D {self.name!r} has no renderable geometry "
                f"for anchor {anchor!r}."
            )

        return bounds.get_anchor(anchor)

    # =================================== #
    # Scene context
    # =================================== #
    def _enter_scene(
        self,
        scene: Scene,
        *,
        render: bool = True,
    ) -> None:
        if self.scene is scene:
            return

        if self.scene is not None:
            self._leave_scene()

        self.scene = scene

        for overlay in self._overlays.values():
            scene.overlays.activate(overlay)

        for child in self.children:
            child._enter_scene(
                scene,
                render=False,
            )

        if render:
            scene.renderer.queue_render(self)

    def _leave_scene(
        self,
        *,
        render: bool = True,
    ) -> None:
        scene = self.scene
        if scene is None:
            return

        self.dispatch(
            "on_leave_scene",
            scene,
        )

        scene.overlays.deactivate_target(self)

        if render:
            scene.renderer.queue_remove(self)

        for child in self.children:
            child._leave_scene(
                render=False,
            )

        self.scene = None

    # =================================== #
    # Type Helpers
    # =================================== #
    @property
    def kind(self) -> NodeKind:
        return "node"

    @property
    def is_node(self) -> bool:
        return self.kind == "node"

    @property
    def is_light(self) -> bool:
        return self.kind == "light"

    @property
    def is_object(
        self,
    ) -> bool:
        return self.kind == "object"

    @property
    def is_skinned_model(
        self,
    ) -> bool:
        return self.kind == "skinned_model"


    @property
    def is_skinned_mesh(
        self,
    ) -> bool:
        return self.kind == "skinned_mesh"

    @property
    def is_renderable(
        self,
    ) -> bool:
        return self.kind in {"object", "skinned_mesh"}


    def is_object3d(
        self,
        node: SceneObject,
    ) -> TypeGuard[Object3D]:
        return node.is_object

    # =================================== #
    # Interaction Events
    # =================================== #
    def on_press(
        self,
        event: InteractionEvent,
    ) -> None:
        pass

    def on_release(
        self,
        event: InteractionEvent,
    ) -> None:
        pass

    def on_drag(
        self,
        event: InteractionEvent,
    ) -> None:
        pass

    # =================================== #
    # Traversal
    # =================================== #
    def __iter__(self) -> Iterator[SceneObject]:
        return iter(self.children)

    def root(self) -> SceneObject:
        current: SceneObject = self

        while current.parent is not None:
            current = current.parent

        return current

    @overload
    def walk(
        self,
        *,
        filter: Literal["nodes"],
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[Node3D]:
        ...

    @overload
    def walk(
        self,
        *,
        filter: Literal["renderables"],
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[RenderableObject]:
        ...

    @overload
    def walk(
        self,
        *,
        filter: Literal["objects"],
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[Object3D]:
        ...

    @overload
    def walk(
        self,
        *,
        filter: Literal["skinned_model"],
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[SkinnedModel3D]:
        ...

    @overload
    def walk(
        self,
        *,
        filter: Literal["skinned_mesh"],
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[SkinnedMesh3D]:
        ...

    @overload
    def walk(
        self,
        *,
        filter: Literal["lights"],
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[Light3D]:
        ...

    @overload
    def walk(
        self,
        *,
        filter: Literal["all"] = "all",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[SceneObject]:
        ...

    def walk(
        self,
        *,
        filter: NodeFilter = "all",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[Any]:
        if include_self and self._matches_walk(
            self,
            filter=filter,
            include=include,
            exclude=exclude,
        ):
            yield self

        for child in self.children:
            yield from child.walk(
                filter=filter,
                include_self=True,
                include=include,
                exclude=exclude,
            )

    @overload
    def walk_ancestors(
        self,
        *,
        filter: Literal["nodes"],
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[Node3D]:
        ...

    @overload
    def walk_ancestors(
        self,
        *,
        filter: Literal["renderables"],
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[RenderableObject]:
        ...

    @overload
    def walk_ancestors(
        self,
        *,
        filter: Literal["objects"],
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[Object3D]:
        ...

    @overload
    def walk_ancestors(
        self,
        *,
        filter: Literal["skinned_model"],
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[SkinnedModel3D]:
        ...

    @overload
    def walk_ancestors(
        self,
        *,
        filter: Literal["skinned_mesh"],
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[SkinnedMesh3D]:
        ...

    @overload
    def walk_ancestors(
        self,
        *,
        filter: Literal["lights"],
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[Light3D]:
        ...

    @overload
    def walk_ancestors(
        self,
        *,
        filter: Literal["all"] = "all",
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[SceneObject]:
        ...

    def walk_ancestors(
        self,
        *,
        filter: NodeFilter = "all",
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Iterator[Any]:
        current: SceneObject | None = self if include_self else self.parent

        while current is not None:
            if self._matches_walk(
                current,
                filter=filter,
                include=include,
                exclude=exclude,
            ):
                yield current

            current = current.parent

    def nodes(
        self,
        *,
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Node3D]:
        return list(
            self.walk(
                filter="nodes",
                include_self=include_self,
                include=include,
                exclude=exclude,
            )
        )

    def renderables(
        self,
        *,
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[RenderableObject]:
        return list(
            self.walk(
                filter="renderables",
                include_self=include_self,
                include=include,
                exclude=exclude,
            )
        )

    def objects(
        self,
        *,
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Object3D]:
        return list(
            self.walk(
                filter="objects",
                include_self=include_self,
                include=include,
                exclude=exclude,
            )
        )

    def skinned_models(
        self,
        *,
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SkinnedModel3D]:
        return list(
            self.walk(
                filter="skinned_model",
                include_self=include_self,
                include=include,
                exclude=exclude,
            )
        )

    def skinned_meshs(
        self,
        *,
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SkinnedMesh3D]:
        return list(
            self.walk(
                filter="skinned_mesh",
                include_self=include_self,
                include=include,
                exclude=exclude,
            )
        )

    def lights(
        self,
        *,
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Light3D]:
        return list(
            self.walk(
                filter="lights",
                include_self=include_self,
                include=include,
                exclude=exclude,
            )
        )

    @overload
    def descendants(
        self,
        *,
        filter: Literal["nodes"],
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Node3D]:
        ...

    @overload
    def descendants(
        self,
        *,
        filter: Literal["renderables"],
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[RenderableObject]:
        ...

    @overload
    def descendants(
        self,
        *,
        filter: Literal["objects"],
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Object3D]:
        ...

    @overload
    def descendants(
        self,
        *,
        filter: Literal["skinned_model"],
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SkinnedModel3D]:
        ...

    @overload
    def descendants(
        self,
        *,
        filter: Literal["skinned_mesh"],
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SkinnedMesh3D]:
        ...

    @overload
    def descendants(
        self,
        *,
        filter: Literal["lights"],
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Light3D]:
        ...

    @overload
    def descendants(
        self,
        *,
        filter: Literal["all"] = "all",
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SceneObject]:
        ...

    def descendants(
        self,
        *,
        filter: NodeFilter = "all",
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Any]:
        return list(
            self.walk(
                filter=filter,
                include_self=False,
                include=include,
                exclude=exclude,
            )
        )

    @overload
    def ancestors(
        self,
        *,
        filter: Literal["nodes"],
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Node3D]:
        ...

    @overload
    def ancestors(
        self,
        *,
        filter: Literal["renderables"],
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[RenderableObject]:
        ...

    @overload
    def ancestors(
        self,
        *,
        filter: Literal["objects"],
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Object3D]:
        ...

    @overload
    def ancestors(
        self,
        *,
        filter: Literal["skinned_model"],
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SkinnedModel3D]:
        ...

    @overload
    def ancestors(
        self,
        *,
        filter: Literal["skinned_mesh"],
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SkinnedMesh3D]:
        ...


    @overload
    def ancestors(
        self,
        *,
        filter: Literal["lights"],
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Light3D]:
        ...

    @overload
    def ancestors(
        self,
        *,
        filter: Literal["all"] = "all",
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SceneObject]:
        ...

    def ancestors(
        self,
        *,
        filter: NodeFilter = "all",
        include_self: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Any]:
        return list(
            self.walk_ancestors(
                filter=filter,
                include_self=include_self,
                include=include,
                exclude=exclude,
            )
        )

    @overload
    def find(
        self,
        name: str,
        *,
        filter: Literal["nodes"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Node3D | None:
        ...

    @overload
    def find(
        self,
        name: str,
        *,
        filter: Literal["renderables"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> RenderableObject | None:
        ...

    @overload
    def find(
        self,
        name: str,
        *,
        filter: Literal["objects"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Object3D | None:
        ...

    @overload
    def find(
        self,
        name: str,
        *,
        filter: Literal["skinned_model"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> SkinnedModel3D | None:
        ...


    @overload
    def find(
        self,
        name: str,
        *,
        filter: Literal["skinned_mesh"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> SkinnedMesh3D | None:
        ...

    @overload
    def find(
        self,
        name: str,
        *,
        filter: Literal["lights"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Light3D | None:
        ...

    @overload
    def find(
        self,
        name: str,
        *,
        filter: Literal["all"] = "all",
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> SceneObject | None:
        ...

    def find(
        self,
        name: str,
        *,
        filter: NodeFilter = "all",
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Any | None:
        for node in self.walk(
            filter=filter,
            include_self=include_self,
            include=include,
            exclude=exclude,
        ):
            if self._search_value(node, by) == name:
                return node

        return None

    @overload
    def find_all(
        self,
        name: str,
        *,
        filter: Literal["nodes"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Node3D]:
        ...

    @overload
    def find_all(
        self,
        name: str,
        *,
        filter: Literal["renderables"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[RenderableObject]:
        ...

    @overload
    def find_all(
        self,
        name: str,
        *,
        filter: Literal["objects"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Object3D]:
        ...

    @overload
    def find_all(
        self,
        name: str,
        *,
        filter: Literal["skinned_model"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SkinnedModel3D]:
        ...

    @overload
    def find_all(
        self,
        name: str,
        *,
        filter: Literal["skinned_mesh"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SkinnedMesh3D]:
        ...

    @overload
    def find_all(
        self,
        name: str,
        *,
        filter: Literal["lights"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Light3D]:
        ...

    @overload
    def find_all(
        self,
        name: str,
        *,
        filter: Literal["all"] = "all",
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SceneObject]:
        ...

    def find_all(
        self,
        name: str,
        *,
        filter: NodeFilter = "all",
        by: NodeSearchField = "name",
        include_self: bool = True,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Any]:
        return [
            node
            for node in self.walk(
                filter=filter,
                include_self=include_self,
                include=include,
                exclude=exclude,
            )
            if self._search_value(node, by) == name
        ]

    @overload
    def fuzzy_find(
        self,
        text: str,
        *,
        filter: Literal["nodes"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Node3D | None:
        ...

    @overload
    def fuzzy_find(
        self,
        text: str,
        *,
        filter: Literal["renderables"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> RenderableObject | None:
        ...

    @overload
    def fuzzy_find(
        self,
        text: str,
        *,
        filter: Literal["objects"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Object3D | None:
        ...

    @overload
    def fuzzy_find(
        self,
        text: str,
        *,
        filter: Literal["skinned_model"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> SkinnedModel3D | None:
        ...

    @overload
    def fuzzy_find(
        self,
        text: str,
        *,
        filter: Literal["skinned_mesh"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> SkinnedMesh3D | None:
        ...

    @overload
    def fuzzy_find(
        self,
        text: str,
        *,
        filter: Literal["lights"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Light3D | None:
        ...

    @overload
    def fuzzy_find(
        self,
        text: str,
        *,
        filter: Literal["all"] = "all",
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> SceneObject | None:
        ...

    def fuzzy_find(
        self,
        text: str,
        *,
        filter: NodeFilter = "all",
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> Any | None:
        matches = self.fuzzy_find_all(
            text,
            filter=filter,
            by=by,
            include_self=include_self,
            case_sensitive=case_sensitive,
            include=include,
            exclude=exclude,
        )

        return matches[0] if matches else None

    @overload
    def fuzzy_find_all(
        self,
        text: str,
        *,
        filter: Literal["nodes"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Node3D]:
        ...

    @overload
    def fuzzy_find_all(
        self,
        text: str,
        *,
        filter: Literal["renderables"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[RenderableObject]:
        ...

    @overload
    def fuzzy_find_all(
        self,
        text: str,
        *,
        filter: Literal["objects"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Object3D]:
        ...

    @overload
    def fuzzy_find_all(
        self,
        text: str,
        *,
        filter: Literal["skinned_model"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SkinnedMesh3D]:
        ...

    @overload
    def fuzzy_find_all(
        self,
        text: str,
        *,
        filter: Literal["skinned_mesh"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SkinnedMesh3D]:
        ...

    @overload
    def fuzzy_find_all(
        self,
        text: str,
        *,
        filter: Literal["lights"],
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Light3D]:
        ...

    @overload
    def fuzzy_find_all(
        self,
        text: str,
        *,
        filter: Literal["all"] = "all",
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SceneObject]:
        ...

    def fuzzy_find_all(
        self,
        text: str,
        *,
        filter: NodeFilter = "all",
        by: NodeSearchField = "name",
        include_self: bool = True,
        case_sensitive: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Any]:
        needle = text if case_sensitive else text.lower()

        return [
            node
            for node in self.walk(
                filter=filter,
                include_self=include_self,
                include=include,
                exclude=exclude,
            )
            if needle in (
                self._search_value(node, by)
                if case_sensitive
                else self._search_value(node, by).lower()
            )
        ]

    @overload
    def find_by_extra(
        self,
        key: str,
        value: Any = None,
        *,
        filter: Literal["nodes"],
        include_self: bool = True,
        require_value: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Node3D]:
        ...

    @overload
    def find_by_extra(
        self,
        key: str,
        value: Any = None,
        *,
        filter: Literal["renderables"],
        include_self: bool = True,
        require_value: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[RenderableObject]:
        ...

    @overload
    def find_by_extra(
        self,
        key: str,
        value: Any = None,
        *,
        filter: Literal["objects"],
        include_self: bool = True,
        require_value: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Object3D]:
        ...

    @overload
    def find_by_extra(
        self,
        key: str,
        value: Any = None,
        *,
        filter: Literal["skinned_model"],
        include_self: bool = True,
        require_value: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SkinnedModel3D]:
        ...

    @overload
    def find_by_extra(
        self,
        key: str,
        value: Any = None,
        *,
        filter: Literal["skinned_mesh"],
        include_self: bool = True,
        require_value: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SkinnedMesh3D]:
        ...

    @overload
    def find_by_extra(
        self,
        key: str,
        value: Any = None,
        *,
        filter: Literal["lights"],
        include_self: bool = True,
        require_value: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Light3D]:
        ...

    @overload
    def find_by_extra(
        self,
        key: str,
        value: Any = None,
        *,
        filter: Literal["all"] = "all",
        include_self: bool = True,
        require_value: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[SceneObject]:
        ...

    def find_by_extra(
        self,
        key: str,
        value: Any = None,
        *,
        filter: NodeFilter = "all",
        include_self: bool = True,
        require_value: bool = False,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> list[Any]:
        result: list[Any] = []

        for node in self.walk(
            filter=filter,
            include_self=include_self,
            include=include,
            exclude=exclude,
        ):
            extras = getattr(node, "extras", None)

            if not isinstance(extras, dict):
                continue

            if key not in extras:
                continue

            if require_value and extras.get(key) != value:
                continue

            result.append(node)

        return result

    def require(
        self,
        name: str,
        *,
        filter: NodeFilter = "all",
        by: NodeSearchField = "name",
        include_self: bool = True,
    ) -> Any:
        node = self.find(
            name,
            filter=filter,
            by=by,
            include_self=include_self,
        )

        if node is None:
            raise ValueError(f"Node not found by {by}: {name!r}")

        return node

    # =================================== #
    # Visibility
    # =================================== #
    def show(self) -> None:
        self.visible = True

    def hide(self) -> None:
        self.visible = False

    @property
    def visible_in_tree(self) -> bool:
        if not self.visible:
            return False

        if self.parent is None:
            return True

        return self.parent.visible_in_tree

    def on_visible(self, *_) -> None:
        self.mark_visibility_dirty()

    # =================================== #
    # Behaviors
    # =================================== #
    def add_behavior(
        self,
        behavior_type: type[B],
        *,
        name: str | None = None,
        **kwargs,
    ) -> B:
        behavior = behavior_type(
            self,
            name=name,
            **kwargs,
        )

        if behavior.name in self.behaviors:
            raise ValueError(
                f"Behavior {behavior.name!r} is already attached "
                f"to node {self.name!r}."
            )

        self.behaviors[behavior.name] = behavior
        return behavior

    def get_behavior(
        self,
        name: str,
    ) -> Behavior | None:
        return self.behaviors.get(name)

    def require_behavior(
        self,
        name: str,
    ) -> Behavior:
        behavior = self.get_behavior(name)

        if behavior is None:
            raise ValueError(
                f"Behavior not found on node {self.name!r}: {name!r}"
            )

        return behavior

    def remove_behavior(
        self,
        name: str,
    ) -> Behavior:
        behavior = self.behaviors.pop(name)

        behavior.remove()
        return behavior

    # =================================== #
    # Internal
    # =================================== #
    def _matches_filter(
        self,
        node: SceneObject,
        filter: NodeFilter,
    ) -> bool:
        match filter:
            case "all":
                return True
            case "nodes":
                return node.is_node
            case "objects":
                return node.is_object
            case "renderables":
                return node.is_renderable
            case "lights":
                return node.is_light
            case "skinned_model":
                return node.is_skinned_model
            case "skinned_mesh":
                return node.is_skinned_mesh



    def _matches_walk(
        self,
        node: SceneObject,
        *,
        filter: NodeFilter,
        include: WalkFilter | None = None,
        exclude: WalkFilter | None = None,
    ) -> bool:
        if not self._matches_filter(node, filter):
            return False

        if include is not None and not include(node):
            return False

        if exclude is not None and exclude(node):
            return False

        return True

    def _search_value(
        self,
        node: SceneObject,
        by: NodeSearchField,
    ) -> str:
        value = getattr(node, by, "")

        if value is None:
            return ""

        return str(value)
