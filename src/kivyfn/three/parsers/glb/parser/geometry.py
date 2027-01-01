# kivyfn/three/parsers/glb/parser/geometry.py

from __future__ import annotations

from itertools import count
from typing import ClassVar

import numpy as np

from kivyfn.three.assets.geometry import Geometry, MorphTarget
from kivyfn.three.parsers.glb.parser import mesh_parts
from kivyfn.three.parsers.glb.parser.accessors import GlbAccessor
from kivyfn.three.parsers.glb.parser.context import GlbContext
from kivyfn.three.parsers.glb.parser.data import (
    GlbMorphTargetData,
    GlbPrimitiveData,
)
from kivyfn.three.types import MeshMode


class GlbGeometry:
    mode_map: ClassVar[dict[int, MeshMode]] = {
        0: "points",
        1: "lines",
        2: "line_loop",
        3: "line_strip",
        4: "triangles",
        5: "triangle_strip",
        6: "triangle_fan",
    }

    def __init__(
        self,
        context: GlbContext,
        accessor: GlbAccessor,
    ) -> None:
        self.context = context
        self.accessor = accessor

    def load(self, primitive: GlbPrimitiveData) -> Geometry | None:
        """Single-mesh convenience for callers expecting one draw."""
        parts = self.load_parts(primitive)
        if len(parts) > 1:
            raise OverflowError("Use load_parts() for large GLB primitives.")
        return parts[0] if parts else None

    def load_parts(self, primitive: GlbPrimitiveData) -> list[Geometry]:
        mode = self.mode(primitive.mode)
        positions = self.positions(primitive)
        if positions is None:
            return []

        count = len(positions)
        indices = self.indices(primitive=primitive, vertex_count=count)
        if indices is None:
            return []
        if indices.size and (indices.min() < 0 or indices.max() >= count):
            raise ValueError("GLB index is outside the position accessor.")
        if mode == "triangles" and len(indices) % 3:
            raise ValueError("Incomplete triangle in GLB primitive.")

        normals = self.normals(primitive=primitive, positions=positions)
        uvs = self.uvs(primitive=primitive, vertex_count=count)
        columns = [positions, normals, uvs]
        fmt = [
            (b"v_pos", 3, "float"),
            (b"v_normal", 3, "float"),
            (b"v_uv", 2, "float"),
        ]
        has_tangents = self.tangents(
            primitive=primitive, columns=columns, fmt=fmt
        )
        has_colors = self.colors(primitive=primitive, columns=columns, fmt=fmt)
        has_skin = self.skin(primitive=primitive, columns=columns, fmt=fmt)
        targets = tuple(self.morphs(primitive))
        if any(len(column) != count for column in columns):
            raise ValueError("GLB vertex attribute counts must match.")
        for target in targets:
            for delta in (target.positions, target.normals, target.tangents):
                if delta is not None and len(delta) != count:
                    raise ValueError("GLB morph target count must match.")

        if mode == "triangles":
            if primitive.normal_index is None:
                # Shared corners can have different per-face normals.
                if primitive.indices_index is not None:
                    columns = [column[indices] for column in columns]
                    targets = mesh_parts.reindex(targets, indices)
                    indices = np.arange(len(indices))
                columns[1] = mesh_parts.face_normals(columns[0])

            if not has_tangents and self._normal_mapped(primitive):
                basis = mesh_parts.tangent_frame(*columns[:3], indices)
                if basis is not None:
                    columns.insert(3, basis)
                    fmt.insert(3, (b"v_tangent", 4, "float"))
                    has_tangents = True

            indices = self.winding(indices)

        return mesh_parts.partition(
            np.column_stack(columns),
            indices,
            targets,
            fmt=fmt,
            mode=mode,
            has_tangents=has_tangents,
            has_skin=has_skin,
            has_colors=has_colors,
        )

    def _normal_mapped(self, primitive: GlbPrimitiveData) -> bool:
        index = primitive.material_index
        if index is None or primitive.uv_index is None:
            return False
        mats = self.context.gltf.materials
        if not mats or not 0 <= index < len(mats):
            return False
        normal = mats[index].normalTexture
        return normal is not None and not normal.texCoord

    def mode(
        self,
        value: int,
    ) -> MeshMode:
        return self.mode_map.get(
            value,
            "triangles",
        )

    def positions(
        self,
        primitive: GlbPrimitiveData,
    ) -> np.ndarray | None:
        positions = self.accessor.read(
            primitive.position_index,
        )

        if positions is None:
            return None

        if positions.shape[1] < 3:
            return None

        return positions[:, :3].astype(
            np.float32,
            copy=False,
        )

    def indices(
        self,
        *,
        primitive: GlbPrimitiveData,
        vertex_count: int,
    ) -> np.ndarray | None:
        if primitive.indices_index is None:
            return np.arange(
                vertex_count,
                dtype=np.int64,
            )

        indices = self.accessor.read(
            primitive.indices_index,
        )

        if indices is None:
            return None

        if indices.shape[1] != 1 or indices.dtype.kind != "u":
            raise ValueError("GLB indices must be unsigned scalars.")
        return indices.ravel()

    def normals(
        self,
        *,
        primitive: GlbPrimitiveData,
        positions: np.ndarray,
    ) -> np.ndarray:
        normals = self.accessor.read(
            primitive.normal_index,
        )

        if normals is None or normals.shape[1] < 3:
            return np.zeros_like(
                positions,
                dtype=np.float32,
            )

        return normals[:, :3].astype(
            np.float32,
            copy=False,
        )

    def uvs(
        self,
        *,
        primitive: GlbPrimitiveData,
        vertex_count: int,
    ) -> np.ndarray:
        uvs = self.accessor.read(
            primitive.uv_index,
        )

        if uvs is None or uvs.shape[1] < 2:
            result = np.zeros(
                (vertex_count, 2),
                dtype=np.float32,
            )

        else:
            result = uvs[:, :2].astype(
                np.float32,
                copy=False,
            )

            if self.context.options.flip_v:
                result = result.copy()

        if self.context.options.flip_v:
            result[:, 1] = 1.0 - result[:, 1]

        return result

    def tangents(
        self,
        *,
        primitive: GlbPrimitiveData,
        columns: list[np.ndarray],
        fmt: list[tuple[bytes, int, str]],
    ) -> bool:
        tangents = self.accessor.read(
            primitive.tangent_index,
        )

        if tangents is None or tangents.shape[1] < 4:
            return False

        columns.append(
            tangents[:, :4].astype(
                np.float32,
                copy=False,
            )
        )

        fmt.append(
            (b"v_tangent", 4, "float"),
        )

        return True

    def colors(
        self,
        *,
        primitive: GlbPrimitiveData,
        columns: list[np.ndarray],
        fmt: list[tuple[bytes, int, str]],
    ) -> bool:
        colors = self.accessor.read(primitive.color_index)
        if colors is None:
            return False
        width = colors.shape[1]
        if width not in (3, 4):
            raise ValueError("GLB colors must be RGB or RGBA.")
        columns.append(colors.astype(np.float32, copy=False))
        fmt.append((b"v_color", width, "float"))
        return True

    def skin(
        self,
        *,
        primitive: GlbPrimitiveData,
        columns: list[np.ndarray],
        fmt: list[tuple[bytes, int, str]],
    ) -> bool:
        attrs = primitive.attributes
        joints = []
        weights = []
        for i in count():
            ids = self.accessor.read(getattr(attrs, f"JOINTS_{i}", None))
            w = self.accessor.read(getattr(attrs, f"WEIGHTS_{i}", None))
            if ids is None and w is None:
                break
            if ids is None or w is None:
                raise ValueError("Joints and weights must be paired.")
            if ids.shape[1] != 4 or w.shape[1] != 4:
                raise ValueError("Skinning requires VEC4 joints and weights.")
            if len(ids) != len(w) or not np.all(np.isfinite(w)):
                raise ValueError("Invalid GLB skin weights.")
            if np.any(w < 0):
                # Components computed as 1 - sum can round just below zero.
                if w.min() < -np.finfo(np.float32).eps:
                    raise ValueError("Invalid negative GLB skin weights.")
                w = np.maximum(w, 0)
            joints.append(ids.astype(np.float32, copy=False))
            weights.append(w.astype(np.float32, copy=False))

        if not joints:
            return False
        if len(joints) == 1:
            ids, w = joints[0], weights[0]
        else:
            # The engine's four-influence palette shader needs the
            # strongest four across sets, retaining file order on ties.
            w = np.hstack(weights)
            order = np.argsort(-w, axis=1, kind="stable")[:, :4]
            ids = np.take_along_axis(np.hstack(joints), order, axis=1)
            w = np.take_along_axis(w, order, axis=1)
            total = w.sum(axis=1, keepdims=True)
            np.divide(w, total, out=w, where=total > 0)
        columns.extend((ids, w))
        fmt.append((b"v_joints", 4, "float"))
        fmt.append((b"v_weights", 4, "float"))
        return True

    def morphs(
        self,
        primitive: GlbPrimitiveData,
    ) -> list[MorphTarget]:
        targets: list[MorphTarget] = []

        for raw_target in primitive.targets:
            target = GlbMorphTargetData(
                raw_target,
            )

            positions = self.morph_values(
                target.position_index,
            )

            normals = self.morph_values(
                target.normal_index,
            )

            tangents = self.morph_values(
                target.tangent_index,
            )

            targets.append(
                MorphTarget(
                    positions=positions,
                    normals=normals,
                    tangents=tangents,
                )
            )

        return targets

    def morph_values(
        self,
        index: int | None,
    ) -> np.ndarray | None:
        values = self.accessor.read(
            index,
        )

        if values is None:
            return None

        if values.shape[1] < 3:
            return None

        return values[:, :3].astype(
            np.float32,
            copy=False,
        )

    def winding(
        self,
        indices: np.ndarray,
    ) -> np.ndarray:
        if not self.context.options.flip_winding:
            return indices

        if len(indices) % 3 != 0:
            return indices

        result = indices.reshape(-1, 3).copy()
        result[:, [1, 2]] = result[:, [2, 1]]

        return result.reshape(-1)


__all__ = (
    "GlbGeometry",
)
