# kivyfn/three/parsers/glb/parser/accessors.py

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from kivyfn.three.math.matrix import Matrix4
from kivyfn.three.parsers.glb.parser.context import GlbContext


class GlbAccessor:
    dtype_map: ClassVar[dict[int, Any]] = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }

    component_count_map: ClassVar[dict[str, int]] = {
        "SCALAR": 1,
        "VEC2": 2,
        "VEC3": 3,
        "VEC4": 4,
        "MAT2": 4,
        "MAT3": 9,
        "MAT4": 16,
    }

    def __init__(
        self,
        context: GlbContext,
    ) -> None:
        self.context = context

    def _rows(self, index, offset, count, dtype, width):
        view = self.context.gltf.bufferViews[index]
        if view.buffer != 0:
            raise ValueError("GLB accessors require a single binary buffer.")
        item = np.dtype(dtype).newbyteorder("<")
        size = width * item.itemsize
        stride = view.byteStride or size
        end = offset + (count - 1) * stride + size
        if offset < 0 or count < 1 or stride < size or end > view.byteLength:
            raise ValueError("GLB accessor exceeds its buffer view.")
        return np.ndarray(
            shape=(count, width),
            dtype=item,
            buffer=self.context.buffer_bytes,
            offset=(view.byteOffset or 0) + offset,
            strides=(stride, item.itemsize),
        )

    def read(self, index: int | None) -> np.ndarray | None:
        if index is None:
            return None

        acc = self.context.gltf.accessors[index]
        dtype = self.dtype(acc.componentType)
        width = self.component_count(acc.type)
        if acc.bufferView is None:
            if acc.sparse is None:
                return None
            array = np.zeros((acc.count, width), dtype=dtype)
        else:
            array = self._rows(
                acc.bufferView, acc.byteOffset or 0, acc.count, dtype, width
            )
            if acc.sparse is not None:
                array = array.copy()

        sparse = acc.sparse
        if sparse is not None:
            source = sparse.indices
            if source.componentType not in (5121, 5123, 5125):
                raise ValueError("Sparse row indices must be unsigned.")
            ids = self._rows(
                source.bufferView,
                source.byteOffset or 0,
                sparse.count,
                self.dtype(source.componentType),
                1,
            ).ravel()
            if ids[-1] >= acc.count or np.any(ids[1:] <= ids[:-1]):
                raise ValueError("Invalid sparse accessor indices.")
            values = sparse.values
            array[ids] = self._rows(
                values.bufferView,
                values.byteOffset or 0,
                sparse.count,
                dtype,
                width,
            )

        if acc.normalized:
            if acc.componentType not in (5120, 5121, 5122, 5123):
                raise ValueError("Only byte and short data can be normalized.")
            array = array.astype(np.float32)
            array /= np.iinfo(dtype).max
            # Signed minima (-128 or -32768) also represent -1.0.
            if np.issubdtype(dtype, np.signedinteger):
                np.maximum(array, -1.0, out=array)
        return array

    def bytes(
        self,
        index: int,
    ) -> bytes:
        gltf = self.context.gltf
        view = gltf.bufferViews[index]

        byte_offset = view.byteOffset or 0
        byte_length = view.byteLength or 0

        return self.context.buffer_bytes[
            byte_offset : byte_offset + byte_length
        ]

    def matrix(
        self,
        values: np.ndarray | list[float],
    ) -> Matrix4:
        return Matrix4(
            np.array(
                values,
                dtype=np.float32,
            ).reshape((4, 4)).T
        )

    def dtype(
        self,
        value: int,
    ) -> Any:
        try:
            return self.dtype_map[value]

        except KeyError:
            raise ValueError(
                f"Unsupported GLB accessor component type: {value!r}"
            ) from None

    def component_count(
        self,
        value: str,
    ) -> int:
        return self.component_count_map.get(
            value,
            1,
        )


__all__ = (
    "GlbAccessor",
)
