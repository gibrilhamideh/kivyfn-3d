"""Shared geometry baking for static batches and rigid model parts."""

from __future__ import annotations

import numpy as np

from kivyfn.three.assets.geometry import Geometry

# Keep both the index buffer length and vertex offsets safe for Kivy Mesh.
BATCH_LIMIT = 65535
BAKE_FIELDS = {
    (b"v_pos", 3, "float"),
    (b"v_normal", 3, "float"),
    (b"v_tangent", 4, "float"),
    (b"v_uv", 2, "float"),
    (b"v_color", 3, "float"),
    (b"v_color", 4, "float"),
}


def _bake(
    vertices: np.ndarray, geometry: Geometry, matrix: np.ndarray
) -> None:
    """Transform a private copy of the source vertices."""
    linear = matrix[:3, :3]
    vertices[:, :3] = vertices[:, :3] @ linear.T + matrix[:3, 3]
    offset = 3
    for name, size, _ in geometry.fmt[1:]:
        if name in (b"v_normal", b"v_tangent"):
            xyz = vertices[:, offset : offset + 3]
            if name == b"v_normal":
                xyz[:] = xyz @ np.linalg.inv(linear)
            else:
                xyz[:] = xyz @ linear.T
                if np.linalg.det(linear) < 0:
                    vertices[:, offset + 3] *= -1
            length = np.linalg.norm(xyz, axis=1, keepdims=True)
            np.divide(xyz, length, out=xyz, where=length > 0)
        offset += size


def bake_geometry(sources: list[tuple[Geometry, np.ndarray]]) -> Geometry:
    """Copy a validated run of compatible triangles into a single mesh."""
    first = sources[0][0]
    rows = sum(g.vertex_count for g, _ in sources)
    count = sum(g.index_count for g, _ in sources)
    vertices = np.empty((rows, first.stride), dtype=np.float32)
    indices = np.empty(count, dtype=np.uint16)
    row = start = 0
    for g, matrix in sources:
        end = row + g.vertex_count
        stop = start + g.index_count
        vertices[row:end] = g.vertices.reshape(-1, first.stride)
        _bake(vertices[row:end], g, matrix)
        if g.index_count:
            np.add(g.indices, row, out=indices[start:stop])
        row, start = end, stop

    return Geometry(
        fmt=list(first.fmt),
        vertices=vertices.ravel(),
        indices=indices,
        has_tangents=first.has_tangents,
        has_colors=first.has_colors,
        texture=first.texture,
    )
