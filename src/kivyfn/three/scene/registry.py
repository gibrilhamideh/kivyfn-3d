# kivyfn/three/scene/registry.py

from __future__ import annotations

from typing import cast

from kivyfn.three.graph.node import Node3D
from kivyfn.three.types import SceneObject
from kivyfn.three.assets.object3d import Object3D


class SceneRegistry:
    """
    Tracks scene nodes by id, uid, render_id, transform dependencies,
    object ids, and skin dependencies.

    by_id is the only object source of truth.

    Secondary indexes store ids:

        by_uid: uid -> node_id
        by_render_id: render_id -> object_id
        object_ids: set[object_id]
        transforms: transform dependency index
        skins: skin dependency index

    This class does not own the scene tree.
    It only indexes nodes that are already part of a Scene.

    Public query rules:
    - SceneRegistry lookup methods accept scalar keys
    - dependency indexes accept ids only
    - dependency indexes return ids only
    - SceneRegistry does not pass through transform/skin methods
    """

    def __init__(
        self,
        root: Node3D
    ) -> None:
        self._next_render_id: int = 1

        self.by_id: dict[int, SceneObject] = {}
        self.by_uid: dict[str, int] = {}
        self.by_render_id: dict[int, int] = {}
        # The destination scene can flush a move before the source does.
        self._render_ids: dict[int, int] = {}
        self.object_ids: set[int] = set()

        self._root = root
        self._graph: list[SceneObject] = [root]


    def __len__(
        self,
    ) -> int:
        return len(self.by_id)

    # =================================== #
    # Node API
    # =================================== #
    def register(
        self,
        node: SceneObject,
    ) -> None:
        self._register_indexes(node)

    def unregister(
        self,
        node: SceneObject,
    ) -> None:
        self._unregister_indexes(node)


    # =================================== #
    # Internal Node Indexing
    # =================================== #
    def _register_indexes(
        self,
        node: SceneObject,
    ) -> None:
        self.register_id(node)

        try:
            if node.uid is not None:
                self.register_uid(node)
            if node.is_renderable:
                self.register_render_id(cast(Object3D, node))
                self.object_ids.add(id(node))
        except ValueError:
            if node.uid is not None and self.by_uid.get(node.uid) == id(node):
                self.unregister_uid(node)
            self.unregister_id(node)
            raise

    def _unregister_indexes(
        self,
        node: SceneObject,
    ) -> None:
        if node.uid is not None:
            self.unregister_uid(node)

        if node.is_renderable:
            object3d = cast(Object3D, node)
            object_id = id(object3d)

            self.unregister_render_id(object3d)
            self.object_ids.discard(object_id)

        self.unregister_id(node)

    # =================================== #
    # ID API
    # =================================== #

    def register_id(
        self,
        node: SceneObject,
    ) -> None:
        node_id = id(node)

        if node_id in self.by_id:
            raise ValueError(
                f"Duplicate scene object id: {node_id!r}"
            )

        self.by_id[node_id] = node

    def unregister_id(
        self,
        node: SceneObject,
    ) -> None:
        self.by_id.pop(
            id(node),
            None,
        )

    def get_by_id(
        self,
        node_id: int,
    ) -> SceneObject | None:
        return self.by_id.get(
            node_id,
        )

    def require_by_id(
        self,
        node_id: int,
    ) -> SceneObject:
        node = self.get_by_id(
            node_id,
        )

        if node is None:
            raise ValueError(
                f"Scene object id not found: {node_id!r}"
            )

        return node

    # =================================== #
    # UID API
    # =================================== #

    def register_uid(
        self,
        node: SceneObject,
    ) -> None:
        if node.uid is None:
            return

        if node.uid in self.by_uid:
            raise ValueError(
                f"Duplicate node uid: {node.uid!r}"
            )

        self.by_uid[node.uid] = id(node)

    def unregister_uid(
        self,
        node: SceneObject,
    ) -> None:
        if node.uid is None:
            return

        self.by_uid.pop(
            node.uid,
            None,
        )

    def get_by_uid(
        self,
        uid: str,
    ) -> SceneObject | None:
        node_id = self.by_uid.get(
            uid,
        )

        if node_id is None:
            return None

        return self.get_by_id(
            node_id,
        )

    def require_by_uid(
        self,
        uid: str,
    ) -> SceneObject:
        node = self.get_by_uid(
            uid,
        )

        if node is None:
            raise ValueError(
                f"Scene object uid not found: {uid!r}"
            )

        return node

    # =================================== #
    # Render ID API
    # =================================== #

    def register_render_id(
        self,
        object3d: Object3D,
    ) -> None:
        render_id = object3d.render_id
        if render_id is not None and render_id in self.by_render_id:
            if (
                self.by_render_id[render_id] == id(object3d)
                or render_id != object3d._automatic_render_id
            ):
                raise ValueError(f"Duplicate render_id: {render_id!r}")
            render_id = None

        # Reuse an available ID. Only engine-assigned IDs can be remapped.
        if render_id is None:
            render_id = self.generate_render_id()
            object3d.render_id = render_id
            object3d._automatic_render_id = render_id
        elif render_id != object3d._automatic_render_id:
            object3d._automatic_render_id = None

        self.by_render_id[render_id] = id(object3d)
        self._render_ids[id(object3d)] = render_id

    def unregister_render_id(self, object3d: Object3D) -> None:
        render_id = self._render_ids.pop(id(object3d), None)
        if render_id is not None:
            self.by_render_id.pop(render_id, None)

    def get_by_render_id(
        self,
        render_id: int,
    ) -> Object3D | None:
        object_id = self.by_render_id.get(
            render_id,
        )

        if object_id is None:
            return None

        return self.object_by_id(
            object_id,
        )

    def require_by_render_id(
        self,
        render_id: int,
    ) -> Object3D:
        object3d = self.get_by_render_id(
            render_id,
        )

        if object3d is None:
            raise ValueError(
                f"Object3D render_id not found: {render_id!r}"
            )

        return object3d

    def generate_render_id(
        self,
    ) -> int:
        # ID passes encode 24 bits and reserve zero for the background.
        first = self._next_render_id
        while True:
            render_id = self._next_render_id
            self._next_render_id = render_id % 0xFFFFFF + 1
            if render_id not in self.by_render_id:
                return render_id
            if self._next_render_id == first:
                raise ValueError("All scene render IDs are in use.")

    # =================================== #
    # Object API
    # =================================== #

    def object_by_id(
        self,
        object_id: int,
    ) -> Object3D | None:
        if object_id not in self.object_ids:
            return None

        node = self.get_by_id(
            object_id,
        )

        if node is None:
            return None

        return cast(
            Object3D,
            node,
        )

    # =================================== #
    # Graph API
    # =================================== #
    def rebuild_graph(self) -> None:
        self._graph.clear()
        self._apply(self._root)

    def affected_by(self, node_ids: set[int]) -> list[SceneObject]:
        """Return a parent-first snapshot of the requested subtrees."""
        graph = self._graph
        if id(self._root) in node_ids:
            return graph.copy()

        if len(node_ids) == 1:
            node = self.by_id.get(next(iter(node_ids)))
            if node is None:
                return []
            return graph[node._graph_start : node._graph_end]

        # Preorder makes each subtree contiguous. Earlier spans either
        # contain a later start or end before it, so only sort the starts.
        lookup = self.by_id.get
        starts = [
            node._graph_start
            for node_id in node_ids
            if (node := lookup(node_id)) is not None and node._graph_start
        ]
        starts.sort()

        affected: list[SceneObject] = []
        end = 0
        for start in starts:
            if start < end:
                continue
            node = graph[start]
            end = node._graph_end
            if end == start + 1:
                affected.append(node)
            else:
                affected.extend(graph[start:end])
        return affected

    def _apply(self, node: SceneObject) -> None:
        node._graph_start = len(self._graph)
        self._graph.append(node)
        for child in node.children:
            self._apply(child)
        node._graph_end = len(self._graph)
