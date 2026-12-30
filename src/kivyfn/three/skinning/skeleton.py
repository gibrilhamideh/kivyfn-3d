# kivyfn/three/skinning/skeleton.py

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kivyfn.three.math.matrix import Matrix4
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3
from kivyfn.three.skinning.hierarchy import BoneHierarchy


@dataclass(slots=True)
class Skeleton:
    name: str

    bone_names: tuple[str, ...]
    bone_indices: tuple[int, ...]
    parent_bone_indices: np.ndarray
    bone_local_transforms: tuple[Transform, ...]

    bone_index_by_gltf_index: dict[int, int] = field(
        init=False,
        repr=False,
    )
    bone_local_array: np.ndarray = field(
        init=False,
        repr=False,
    )
    bone_world_array: np.ndarray = field(
        init=False,
        repr=False,
    )
    _hierarchy: BoneHierarchy | None = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(
        self,
    ) -> None:
        bone_count = len(
            self.bone_names,
        )

        if len(self.bone_indices) != bone_count:
            raise ValueError(
                "Skeleton bone_indices must have the same length as bone_names. "
                f"Got {len(self.bone_indices)} bone indices and "
                f"{bone_count} bone names."
            )

        if len(self.parent_bone_indices) != bone_count:
            raise ValueError(
                "Skeleton parent_bone_indices must have the same length as "
                "bone_names. "
                f"Got {len(self.parent_bone_indices)} parent bone indices and "
                f"{bone_count} bone names."
            )

        if len(self.bone_local_transforms) != bone_count:
            raise ValueError(
                "Skeleton bone_local_transforms must have the same length as "
                "bone_names. "
                f"Got {len(self.bone_local_transforms)} bone transforms and "
                f"{bone_count} bone names."
            )

        self.bone_index_by_gltf_index = {
            gltf_index: index
            for index, gltf_index in enumerate(
                self.bone_indices,
            )
        }

        if len(self.bone_index_by_gltf_index) != bone_count:
            raise ValueError(
                "Skeleton bone_indices contains duplicate glTF node indices."
            )

        self.parent_bone_indices = np.asarray(
            self.parent_bone_indices,
            dtype=np.int32,
        )

        for bone_index, parent_bone_index in enumerate(
            self.parent_bone_indices,
        ):
            parent_bone_index = int(
                parent_bone_index,
            )

            if parent_bone_index < -1 or parent_bone_index >= bone_count:
                raise ValueError(
                    f"Skeleton {self.name!r} bone {bone_index} has invalid "
                    f"parent bone index {parent_bone_index}. Skeleton has "
                    f"{bone_count} bones."
                )

            if parent_bone_index >= bone_index:
                raise ValueError(
                    f"Skeleton {self.name!r} bone {bone_index} has parent "
                    f"{parent_bone_index}, but parent bones must appear before "
                    "child bones in the flat skeleton order."
                )

        self.bone_local_array = np.stack(
            [
                transform.matrix.values
                for transform in self.bone_local_transforms
            ],
            axis=0,
        ).astype(
            np.float32,
            copy=False,
        )

        self.bone_world_array = np.repeat(
            np.eye(
                4,
                dtype=np.float32,
            )[None, :, :],
            bone_count,
            axis=0,
        )

        self._hierarchy = BoneHierarchy.create(self.parent_bone_indices)

    @property
    def bone_count(
        self,
    ) -> int:
        return len(
            self.bone_names,
        )

    def index_of_bone(
        self,
        gltf_index: int,
    ) -> int | None:
        return self.bone_index_by_gltf_index.get(
            gltf_index,
        )

    def require_bone(
        self,
        gltf_index: int,
    ) -> int:
        index = self.index_of_bone(
            gltf_index,
        )

        if index is None:
            raise KeyError(
                f"Skeleton {self.name!r} has no bone for glTF node index "
                f"{gltf_index}."
            )

        return index

    def set_bone_translation(
        self,
        index: int,
        value: Vector3,
    ) -> None:
        transform = self.bone_local_transforms[index]

        transform.set_translation(
            value,
        )

        self.bone_local_array[index] = transform.matrix.values

    def set_bone_rotation(
        self,
        index: int,
        value: Quaternion,
    ) -> None:
        transform = self.bone_local_transforms[index]

        transform.set_rotation(
            value,
        )

        self.bone_local_array[index] = transform.matrix.values

    def set_bone_scale(
        self,
        index: int,
        value: Vector3,
    ) -> None:
        transform = self.bone_local_transforms[index]

        transform.set_scale(
            value,
        )

        self.bone_local_array[index] = transform.matrix.values

    def sync_bones(
        self,
        root_world_matrix: Matrix4,
    ) -> None:
        parents = self.parent_bone_indices
        local = self.bone_local_array
        world = self.bone_world_array
        root = root_world_matrix.values
        hierarchy = self._hierarchy

        # Public arrays can be replaced or edited in place. Only reuse the
        # original layout while its parent links and precision still match.
        if (
            hierarchy is not None
            and type(local) is np.ndarray
            and type(world) is np.ndarray
            and local.shape == world.shape == (self.bone_count, 4, 4)
            and local.dtype == world.dtype == np.float32
            and np.array_equal(parents, hierarchy.parents)
        ):
            hierarchy.sync(root, local, world)
            return

        for index in range(self.bone_count):
            parent = int(parents[index])
            source = root if parent < 0 else world[parent]
            world[index] = source @ local[index]
