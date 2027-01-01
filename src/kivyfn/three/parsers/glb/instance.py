"""Runtime GLB nodes and the bindings owned by one instance."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kivyfn.three.animations.controller import AnimationController
from kivyfn.three.graph.node import Node3D
from kivyfn.three.skinning.skinned_model import SkinnedModel3D


@dataclass(slots=True)
class GlbInstance:
    root: Node3D
    by_gltf_index: dict[int, Node3D]
    animations: AnimationController | None = None
    _attachments: tuple[tuple[Node3D, SkinnedModel3D, int], ...] = field(
        default=(), repr=False
    )

    def sync_attachments(self) -> None:
        """After posing bones directly, update rigid props on their nodes.

        Standard GLB animation playback already drives both bindings.
        For bones shared by multiple skins, pose those skins identically.
        """
        for node, model, index in self._attachments:
            source = model.skin.skeleton.bone_local_transforms[index]
            target = node.transform
            if np.array_equal(source.matrix.values, target.matrix.values):
                continue
            target.set_translation(source.translation)
            target._copy_rotation(source.rotation)
            target.set_scale(source.scale)
            node.mark_transform_dirty()
