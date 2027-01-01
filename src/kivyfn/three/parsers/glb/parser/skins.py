# kivyfn/three/parsers/glb/parser/skins.py

from __future__ import annotations

import numpy as np

from kivyfn.three.math.matrix import Matrix4
from kivyfn.three.parsers.glb.parser.accessors import GlbAccessor
from kivyfn.three.parsers.glb.parser.context import GlbContext
from kivyfn.three.parsers.glb.parser.data import GlbSkinData
from kivyfn.three.parsers.glb.skin import GlbSkin


class GlbSkins:
    def __init__(
        self,
        context: GlbContext,
        accessor: GlbAccessor,
    ) -> None:
        self.context = context
        self.accessor = accessor

    def load(
        self,
    ) -> list[GlbSkin]:
        gltf = self.context.gltf
        raw_skins = list(gltf.skins or [])

        if not raw_skins:
            return []

        skins: list[GlbSkin] = []

        for index, raw_skin in enumerate(raw_skins):
            data = GlbSkinData(
                raw_skin,
            )

            joints = data.joints
            if not joints:
                raise ValueError(f"GLB skin {index} has no joints.")
            if any(not 0 <= node < len(gltf.nodes) for node in joints):
                raise ValueError(f"Invalid joint index in GLB skin {index}.")
            if len(set(joints)) != len(joints):
                raise ValueError(f"Duplicate joints in GLB skin {index}.")

            skins.append(
                GlbSkin(
                    name=(
                        data.name
                        or f"skin_{index}"
                    ),
                    joint_indices=tuple(joints),
                    inverse_bind_matrices=tuple(
                        self.inverse_bind_matrices(
                            data=data,
                            index=index,
                        )
                    ),
                )
            )

        return skins

    def inverse_bind_matrices(
        self,
        *,
        data: GlbSkinData,
        index: int,
    ) -> list[Matrix4]:
        accessor_index = data.inverse_bind_matrices_index

        if accessor_index is None:
            return [
                Matrix4.identity()
                for _ in data.joints
            ]

        accessors = self.context.gltf.accessors
        if not 0 <= accessor_index < len(accessors):
            raise ValueError(f"Invalid accessor in GLB skin {index}.")
        accessor = accessors[accessor_index]
        if accessor.type != "MAT4" or accessor.componentType != 5126:
            raise ValueError("inverseBindMatrices requires MAT4 float data.")

        count = len(data.joints)
        values = self.accessor.read(accessor_index)
        if values is None or len(values) < count:
            raise ValueError(f"Missing inverseBindMatrices in skin {index}.")
        # An accessor can cover more than one skin's joint count.
        matrices = values[:count]
        if not np.isfinite(matrices).all() or not np.allclose(
            matrices[:, 3::4], (0, 0, 0, 1)
        ):
            raise ValueError(f"Invalid inverseBindMatrices in skin {index}.")
        return [self.accessor.matrix(row) for row in matrices]

    def validate(
        self,
    ) -> None:
        skin_count = len(
            self.context.blueprint.skins,
        )

        for node in self.context.blueprint.nodes_by_index.values():
            if node.skin_index is None:
                continue

            if node.skin_index < 0 or node.skin_index >= skin_count:
                raise ValueError(
                    f"GLB node {node.name!r} references invalid skin index "
                    f"{node.skin_index!r}."
                )



