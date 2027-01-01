"""Build local GLB index buffers without separating vertex attributes."""

from __future__ import annotations

import numpy as np

from kivyfn.three.assets.bake import BATCH_LIMIT
from kivyfn.three.assets.geometry import Geometry, MorphTarget


def reindex(targets, rows):
    """Use the same rows for every delta stream, including sparse ones."""

    def subset(data):
        return None if data is None else data[rows]

    return tuple(
        MorphTarget(subset(t.positions), subset(t.normals), subset(t.tangents))
        for t in targets
    )


def partition(vertices, indices, targets, *, fmt, mode, **flags):
    """Keep triangle order and fit both Kivy Mesh buffers in 16 bits."""

    def mesh(data, ids, morphs):
        # A uint16 accessor can be a strided, read-only view into the GLB.
        return Geometry(
            fmt=fmt.copy(),
            vertices=data.ravel(),
            indices=np.require(ids, dtype=np.uint16, requirements=["C", "W"]),
            mode=mode,
            morph_targets=morphs,
            **flags,
        )

    if max(len(vertices), len(indices)) <= BATCH_LIMIT:
        return [mesh(vertices, indices, targets)]
    if mode != "triangles":
        raise OverflowError("Large GLB primitives require triangle lists.")

    parts = []
    # BATCH_LIMIT is divisible by three. At most this many distinct
    # vertices are needed, even if the source indices are far apart.
    for start in range(0, len(indices), BATCH_LIMIT):
        block = indices[start : start + BATCH_LIMIT]
        rows, local = np.unique(block, return_inverse=True)
        deltas = reindex(targets, rows)
        parts.append(mesh(vertices[rows], local.ravel(), deltas))
    return parts


def face_normals(points):
    """glTF without NORMAL requires a flat normal for each triangle."""
    a, b, c = points.reshape(-1, 3, 3).transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    np.divide(normals, length, out=normals, where=length > 0)
    return np.repeat(normals, 3, axis=0)


def tangent_frame(points, normals, uv, indices):
    """Accumulate a UV-derived basis before splitting, preserving seams."""
    triangles = indices.reshape(-1, 3)
    a, b, c = triangles.T
    e1, e2 = points[b] - points[a], points[c] - points[a]
    u1, v1 = (uv[b] - uv[a]).T
    u2, v2 = (uv[c] - uv[a]).T
    # Weight by UV area. This cancels the absolute denominator, while
    # retaining the handedness and giving degenerate islands zero weight.
    sign = np.sign(u1 * v2 - u2 * v1)[:, None]
    du = (e1 * v2[:, None] - e2 * v1[:, None]) * sign
    dv = (e2 * u1[:, None] - e1 * u2[:, None]) * sign
    tangent = np.zeros_like(points)
    bitangent = np.zeros_like(points)
    for corner in triangles.T:
        np.add.at(tangent, corner, du)
        np.add.at(bitangent, corner, dv)
    tangent -= normals * (normals * tangent).sum(axis=1, keepdims=True)
    length = np.linalg.norm(tangent, axis=1, keepdims=True)
    np.divide(tangent, length, out=tangent, where=length > 0)
    hand = np.sign((np.cross(normals, tangent) * bitangent).sum(axis=1))
    return np.column_stack((tangent, hand)) if np.any(hand) else None
