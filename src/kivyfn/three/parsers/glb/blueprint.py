# kivyfn/three/parsers/glb/blueprint.py

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from kivyfn.three.animations.binding import AnimationBinding
from kivyfn.three.animations.controller import AnimationController
from kivyfn.three.animations.library import AnimationLibrary
from kivyfn.three.animations.target import (
    BoneAnimationTarget,
    MultiBoneAnimationTarget,
    NodeAnimationTarget,
)
from kivyfn.three.animations.types import (
    AnimationTarget,
    AnimationTargetProtocol,
)
from kivyfn.three.graph.node import Node3D
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.parsers.glb.instance import GlbInstance
from kivyfn.three.parsers.glb.node import GlbNode, GlbNodeFilter
from kivyfn.three.parsers.glb.scene import GlbScene
from kivyfn.three.parsers.glb.skin import GlbSkin
from kivyfn.three.skinning.skeleton import Skeleton
from kivyfn.three.skinning.skin import Skin
from kivyfn.three.skinning.skinned_mesh import SkinnedMesh3D
from kivyfn.three.skinning.skinned_model import SkinnedModel3D


@dataclass(slots=True)
class GlbNodeClassification:
    runtime_indices: set[int] = field(default_factory=set)
    skin_only_indices: set[int] = field(default_factory=set)
    skin_owner_indices: set[int] = field(default_factory=set)
    skin_node_indices_by_skin: dict[int, set[int]] = field(default_factory=dict)
    animated_targets: set[int] = field(default_factory=set)
    animated_skin_targets: set[int] = field(default_factory=set)
    animated_scene_targets: set[int] = field(default_factory=set)


@dataclass(slots=True)
class GlbBlueprint:
    """
    Parsed reusable GLB template.

    This is asset-level data. It does not own runtime scene nodes.
    instantiate() creates a GlbInstance with its own runtime node map.
    """

    scenes: list[GlbScene] = field(default_factory=list)

    nodes_by_index: dict[int, GlbNode] = field(default_factory=dict)
    nodes_by_name: dict[str, GlbNode] = field(default_factory=dict)
    skins: list[GlbSkin] = field(default_factory=list)
    joint_indices: set[int] = field(default_factory=set)

    animations: AnimationLibrary | None = None

    # Set by parser after scenes are loaded.
    default_scene: GlbScene = field(init=False)

    textures: tuple[Texture2D, ...] = field(default=(), repr=False)

    def release_textures(self) -> None:
        """Release shared GL textures after removing all live instances."""
        for texture in self.textures:
            texture.delete()
        self.textures = ()

    def instantiate(
        self,
        scene: int | GlbScene | None = None,
        *,
        instance_name: str = "",
        new_material: bool = True,
    ) -> GlbInstance:
        glb_scene = self._resolve_scene(scene)

        by_gltf_index: dict[int, Node3D] = {}
        bone_bindings: dict[int, list[tuple[SkinnedModel3D, int]]] = {}

        classification = self._classify_nodes(glb_scene)

        root = Node3D(
            name=instance_name or glb_scene.name or "Scene",
        )

        skip_indices = classification.skin_only_indices

        for node in glb_scene.roots:
            for child in node.instantiate(
                by_gltf_index=by_gltf_index,
                skip_indices=skip_indices,
                new_material=new_material,
            ):
                root.add_child(
                    child,
                )

        self._bind_skins(
            glb_scene=glb_scene,
            classification=classification,
            root=root,
            by_gltf_index=by_gltf_index,
            bone_bindings=bone_bindings,
        )

        animations = self._bind_animations(
            root=root,
            animated=classification.animated_targets,
            by_gltf_index=by_gltf_index,
            bone_bindings=bone_bindings,
        )

        return GlbInstance(
            root=root,
            by_gltf_index=by_gltf_index,
            animations=animations,
            _attachments=tuple(
                (by_gltf_index[index], *bindings[0])
                for index, bindings in bone_bindings.items()
                if index in by_gltf_index
            ),
        )

    def set_default_scene(
        self,
        scene: GlbScene,
    ) -> None:
        if not any(
            candidate is scene
            for candidate in self.scenes
        ):
            raise ValueError(
                "Default GLB scene must belong to this blueprint."
            )

        self.default_scene = scene

    def _resolve_scene(
        self,
        scene: int | GlbScene | None,
    ) -> GlbScene:
        if not self.scenes:
            raise ValueError(
                "Cannot instantiate GLB: no scenes were loaded."
            )

        if scene is None:
            try:
                return self.default_scene

            except AttributeError as error:
                raise ValueError(
                    "Cannot instantiate GLB: default scene was not set."
                ) from error

        if isinstance(scene, GlbScene):
            if not any(
                candidate is scene
                for candidate in self.scenes
            ):
                raise ValueError(
                    "GLB scene does not belong to this blueprint."
                )

            return scene

        if scene < 0 or scene >= len(self.scenes):
            raise ValueError(
                f"GLB scene index does not exist: {scene!r}. "
                f"Available scenes: 0..{len(self.scenes) - 1}."
            )

        return self.scenes[scene]

    def _bind_animations(
        self,
        *,
        root: Node3D,
        animated: set[int],
        by_gltf_index: dict[int, Node3D],
        bone_bindings: dict[int, list[tuple[SkinnedModel3D, int]]],
    ) -> AnimationController | None:
        if self.animations is None or self.animations.is_empty:
            return None

        targets: dict[AnimationTarget, AnimationTargetProtocol] = {}
        for index in animated:
            # One glTF node can drive multiple skins and a rigid prop. Pure
            # bone tracks retain their single target for packed sampling.
            group: list[AnimationTargetProtocol] = [
                BoneAnimationTarget(model=model, bone_index=bone_index)
                for model, bone_index in bone_bindings.get(index, ())
            ]
            if index in by_gltf_index:
                group.append(NodeAnimationTarget(by_gltf_index[index]))
            if len(group) == 1:
                targets[index] = group[0]
            elif group:
                targets[index] = MultiBoneAnimationTarget(tuple(group))

        return self.animations.bind(AnimationBinding(root, targets))

    def _animated_targets(self) -> set[int]:
        if self.animations is None:
            return set()
        return {
            channel.target
            for clip in self.animations.clips.values()
            for channel in clip.channels
            if isinstance(channel.target, int)
        }

    def _bind_skins(
        self,
        *,
        glb_scene: GlbScene,
        classification: GlbNodeClassification,
        root: Node3D,
        by_gltf_index: dict[int, Node3D],
        bone_bindings: dict[int, list[tuple[SkinnedModel3D, int]]],
    ) -> None:
        models: dict[int, SkinnedModel3D] = {}
        for node in self._walk_scene(glb_scene):
            index = node.skin_index
            if index is None:
                continue
            model = models.get(index)
            if model is None:
                indices = classification.skin_node_indices_by_skin[index]
                skin = self._create_skin(glb_scene, self.skins[index], indices)
                model = SkinnedModel3D(name=skin.name, skin=skin)
                root.add_child(model)
                models[index] = model
                for bone, key in enumerate(skin.skeleton.bone_indices):
                    bone_bindings.setdefault(key, []).append((model, bone))

            # A multi-primitive node puts its own pieces first. Any later
            # children are independent glTF nodes with their own bindings.
            owner = by_gltf_index[node.gltf_index]
            count = len(node.primitives)
            parts = [owner] if count == 1 else owner.children[:count]
            if not count or len(parts) != count:
                raise ValueError(f"No skinned geometry on {node.name!r}.")
            for part in parts:
                if not isinstance(part, SkinnedMesh3D):
                    raise TypeError(f"Expected a skin on {node.name!r}.")
                if not part.geometry.has_skin:
                    raise ValueError(
                        f"Skinned mesh {node.name!r} requires JOINTS_0 "
                        "and WEIGHTS_0."
                    )
                model.attach_skinned_mesh(part)

    def _create_skin(
        self, scene: GlbScene, skin: GlbSkin, indices: set[int]
    ) -> Skin:
        # Bone transforms are parent first. The GPU palette always follows
        # the original skin.joints order, including noncontiguous indices.
        bones = [
            node
            for node in self._walk_scene(scene)
            if node.gltf_index in indices
        ]
        lookup = {node.gltf_index: i for i, node in enumerate(bones)}
        parents = [
            -1 if bone.parent is None else lookup[bone.parent.gltf_index]
            for bone in bones
        ]
        skeleton = Skeleton(
            name=f"{skin.name}.Skeleton",
            bone_names=tuple(bone.name for bone in bones),
            bone_indices=tuple(lookup),
            parent_bone_indices=np.asarray(parents, dtype=np.int32),
            bone_local_transforms=tuple(b.transform.copy() for b in bones),
        )
        joints = [lookup[i] for i in skin.joint_indices]
        return Skin(
            name=skin.name,
            skeleton=skeleton,
            joint_names=tuple(bones[i].name for i in joints),
            joint_indices=skin.joint_indices,
            joint_bone_indices=np.asarray(joints, dtype=np.int32),
            inverse_bind_matrices=skin.inverse_bind_matrices,
        )

    def _classify_nodes(self, glb_scene: GlbScene) -> GlbNodeClassification:
        result = GlbNodeClassification()
        result.animated_targets = self._animated_targets()
        nodes: dict[int, GlbNode] = {}
        for node in self._walk_scene(glb_scene):
            index = node.gltf_index
            if index in nodes:
                raise ValueError(f"Repeated or cyclic glTF node {index}.")
            parent = node.parent
            if parent is not None and parent.gltf_index not in nodes:
                raise ValueError(f"Invalid glTF parent on node {index}.")
            nodes[index] = node
            if node.is_renderable or node.is_skinned:
                result.runtime_indices.add(index)
            if node.is_skinned:
                result.skin_owner_indices.add(index)

        # A shared glTF subtree can be referenced in more than one scene.
        # Follow each joint's ancestors only within the selected scene.
        by_skin = result.skin_node_indices_by_skin
        for node in nodes.values():
            index = node.skin_index
            if index is None or index in by_skin:
                continue
            if not 0 <= index < len(self.skins):
                raise ValueError(
                    f"GLB node {node.name!r} references invalid skin "
                    f"index {index!r}."
                )
            skin = self.skins[index]
            indices = by_skin[index] = set()
            for joint in skin.joint_indices:
                parent = nodes.get(joint)
                if parent is None:
                    raise ValueError(
                        f"Skin {skin.name!r} joint {joint} is outside "
                        f"scene {glb_scene.name!r}."
                    )
                while parent is not None and parent.gltf_index not in indices:
                    indices.add(parent.gltf_index)
                    parent = parent.parent

        bones: set[int] = set().union(*by_skin.values())
        result.animated_skin_targets = result.animated_targets & bones
        result.animated_scene_targets = result.animated_targets - bones
        # Keep ancestors that also transform ordinary scene content. A rigid
        # flashlight parented to a hand needs the entire chain to the wrist.
        for index, node in nodes.items():
            if (node.is_renderable and not node.is_skinned) or (
                index in result.animated_scene_targets
            ):
                parent = node.parent
                while parent is not None:
                    result.runtime_indices.add(parent.gltf_index)
                    parent = parent.parent
        result.skin_only_indices = bones - result.runtime_indices
        return result

    # =================================== #
    # Lookup
    # =================================== #

    def find(
        self,
        name: str,
    ) -> GlbNode | None:
        return self.nodes_by_name.get(name)

    def require(
        self,
        name: str,
    ) -> GlbNode:
        node = self.find(name)

        if node is None:
            raise ValueError(f"GlbNode not found: {name!r}")

        return node

    # =================================== #
    # Traversal
    # =================================== #

    def walk(self) -> Iterator[GlbNode]:
        seen: set[int] = set()

        for scene in self.scenes:
            for root in scene.roots:
                for node in root.walk():
                    if node.gltf_index in seen:
                        continue

                    seen.add(node.gltf_index)
                    yield node

    def renderables(self) -> Iterator[GlbNode]:
        for node in self.walk():
            if node.is_renderable:
                yield node

    def _walk_scene(
        self,
        scene: GlbScene,
    ) -> Iterator[GlbNode]:
        for root in scene.roots:
            yield from root.walk()

    # =================================== #
    # Tags
    # =================================== #

    def tag(
        self,
        tag: str,
        *,
        include: GlbNodeFilter | None = None,
        exclude: GlbNodeFilter | None = None,
    ) -> None:
        for scene in self.scenes:
            for root in scene.roots:
                root.tag(
                    tag,
                    include=include,
                    exclude=exclude,
                )

    def untag(
        self,
        tag: str,
        *,
        include: GlbNodeFilter | None = None,
        exclude: GlbNodeFilter | None = None,
    ) -> None:
        for scene in self.scenes:
            for root in scene.roots:
                root.untag(
                    tag,
                    include=include,
                    exclude=exclude,
                )

    def clear_tags(
        self,
        *,
        include: GlbNodeFilter | None = None,
        exclude: GlbNodeFilter | None = None,
    ) -> None:
        for scene in self.scenes:
            for root in scene.roots:
                root.clear_tags(
                    include=include,
                    exclude=exclude,
                )

    def __repr__(self) -> str:
        try:
            default_scene_name = self.default_scene.name

        except AttributeError:
            default_scene_name = "<unset>"

        return (
            "GlbBlueprint(\n"
            f"  nodes={len(self.nodes_by_index)},\n"
            f"  scenes={len(self.scenes)},\n"
            f"  default_scene={default_scene_name!r}\n"
            ")"
        )


