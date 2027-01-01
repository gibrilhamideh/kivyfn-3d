"""Conservative six-plane culling in instance-group local coordinates."""

from __future__ import annotations

import numpy as np

_ROUNDOFF = 8.0 * float(np.finfo(np.float32).eps)
_MAX_FLOAT = float(np.finfo(np.float32).max)


def clip_planes(clip: np.ndarray) -> np.ndarray:
    """Inward half-spaces for the homogeneous clip volume -w <= xyz <= w."""
    return np.concatenate((clip[3] + clip[:3], clip[3] - clip[:3]))


def _build_cells(centers, radii, magnitudes, size):
    """Partition by center, then enclose every member's full box."""
    with np.errstate(over="ignore", under="ignore"):
        keys = np.floor(centers / size)
    order = np.lexsort(keys.T)
    keys = keys[order]
    start = np.empty(len(keys), dtype=bool)
    start[0] = True
    start[1:] = np.any(keys[1:] != keys[:-1], axis=1)
    groups = np.empty(len(keys), dtype=np.intp)
    groups[order] = start.cumsum() - 1
    offsets = np.flatnonzero(start)
    low = np.minimum.reduceat((centers - radii)[order], offsets)
    high = np.maximum.reduceat((centers + radii)[order], offsets)
    scale = np.maximum.reduceat(magnitudes[order], offsets)
    return groups, ((low + high) * 0.5).T, ((high - low) * 0.5).T, scale.T


def _distances(planes, error, centers, magnitudes):
    distances = planes[:, :3] @ centers
    distances += planes[:, 3, None]
    padding = error[:, :3] @ magnitudes
    padding += error[:, 3, None]
    return distances, padding


class InstanceBounds:
    """Snapshot the transformed boxes for a committed instance stream."""

    def __init__(self, matrices, minimum, maximum, cell_size=None):
        self._count = len(matrices)
        self._cells = None
        self._invalid = None
        low = np.asarray(minimum, dtype=float)
        high = np.asarray(maximum, dtype=float)
        self._valid = (
            np.all(np.abs(low) <= _MAX_FLOAT)
            and np.all(np.abs(high) <= _MAX_FLOAT)
            and np.all(low <= high)
        )
        if not self._count or not self._valid:
            return

        rows = np.asarray(matrices, dtype=float)
        invalid = ~(np.abs(rows) <= _MAX_FLOAT).all(axis=(1, 2))
        if invalid.any():
            self._invalid = invalid
            rows = rows.copy()
            rows[invalid] = 0

        linear = rows[:, :, :3]
        translation = rows[:, :, 3]
        centers = linear @ ((low + high) * 0.5) + translation
        axes = linear * ((high - low) * 0.5)

        # Bound rounding before cancellation in the instance transform.
        extent = np.maximum(np.abs(low), np.abs(high))
        magnitudes = np.abs(linear) @ extent + np.abs(translation)
        self._centers = np.ascontiguousarray(centers.T)
        self._magnitudes = np.ascontiguousarray(magnitudes.T)
        # Scale and translation alone need only three radii per instance.
        if not linear[:, ~np.eye(3, dtype=bool)].any():
            radii = np.abs(axes.diagonal(axis1=1, axis2=2))
            self._axes = np.ascontiguousarray(radii.T)
        else:
            self._axes = np.ascontiguousarray(axes.transpose(2, 1, 0))
            if cell_size is None:
                return
            radii = np.abs(axes).sum(axis=2)
        if cell_size is not None:
            self._cells = _build_cells(centers, radii, magnitudes, cell_size)

    def projected_sizes(self, transforms, indices, eye=None):
        """Viewport fractions using the same half-axes as frustum tests.

        Use clip matrices for a planar view, or model matrices and the
        light position for a whole cubemap. Keep the largest projected size
        when parts of the same model have different transforms.
        """
        count = self._count if indices is None else len(indices)
        if not count or not self._valid:
            return np.full(count, np.inf)
        centers, axes = self._centers, self._axes
        if indices is not None:
            centers = centers.take(indices, axis=-1)
            axes = axes.take(indices, axis=-1)

        result = np.zeros(count)
        for transform in transforms:
            matrix = np.asarray(transform, dtype=float)
            if not np.isfinite(matrix).all():
                return np.full(count, np.inf)
            # Only clip y and w affect height. A cube uses world xyz.
            basis = matrix[1::2] if eye is None else matrix[:3]
            linear = basis[:, :3]
            middle = linear @ centers + basis[:, 3, None]
            if axes.ndim == 2:
                radii = np.abs(linear) @ axes
            else:
                radii = np.abs(linear @ axes).sum(axis=0)

            # A box crossing the eye plane gets full detail.
            size = np.full(count, np.inf)
            if eye is None:
                height, reach = radii
                depth = middle[1]
                np.divide(height, depth, out=size, where=depth > reach)
                size[depth < -reach] = 0.0
            else:
                offset = np.abs(middle - np.asarray(eye)[:, None])
                outside = (offset > radii).any(axis=0)
                depth = offset.max(axis=0)
                np.divide(radii.max(axis=0), depth, out=size, where=outside)
            np.maximum(result, size, out=result)
        if self._invalid is not None:
            invalid = self._invalid
            result[invalid if indices is None else invalid[indices]] = np.inf
        return result

    def _intersects(self, planes, error, indices=None):
        centers = self._centers
        magnitudes = self._magnitudes
        axes = self._axes
        if indices is not None:
            centers = centers.take(indices, axis=-1)
            magnitudes = magnitudes.take(indices, axis=-1)
            axes = axes.take(indices, axis=-1)

        # Each half-axis contributes its absolute projection. This is
        # equivalent to testing all eight corners, including under shear.
        distances, padding = _distances(planes, error, centers, magnitudes)
        distances += padding
        if axes.ndim == 2:
            distances += np.abs(planes[:, :3]) @ axes
        else:
            # Reuse the padding buffer for each of the three projections.
            for axis in axes:
                np.matmul(planes[:, :3], axis, out=padding)
                np.abs(padding, out=padding)
                distances += padding
        return (distances >= 0).all(axis=0)

    def _select_cells(self, planes, error):
        groups, centers, radii, magnitudes = self._cells
        distances, padding = _distances(planes, error, centers, magnitudes)
        # Leave additional room for rounding the union's center and radius.
        reach = np.abs(planes[:, :3]) @ radii + 2 * padding
        inside = (distances >= reach).all(axis=0)
        partial = (distances >= -reach).all(axis=0) & ~inside
        if partial.all():
            return self._intersects(planes, error)
        visible = inside[groups]
        if partial.any():
            indices = np.flatnonzero(partial[groups])
            visible[indices] = self._intersects(planes, error, indices)
        return visible

    def select(
        self,
        clip: np.ndarray,
        magnitude: np.ndarray | None = None,
        offsets: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Return ascending visible row indices, or None for the full draw."""
        if not self._count:
            return np.empty(0, dtype=np.intp)
        clip = np.asarray(clip, dtype=float)
        if magnitude is None:
            magnitude = np.abs(clip)
        if not self._valid or not np.all(magnitude <= _MAX_FLOAT):
            return None

        # OpenGL clips against -w <= x, y, z <= w. Estimate error before
        # adding the rows, especially when the far plane nearly cancels.
        planes = clip_planes(clip)
        if offsets is not None:
            planes[:, 3] += offsets
        scale = _ROUNDOFF * (magnitude[3] + magnitude[:3])
        error = np.concatenate((scale, scale))
        if self._cells is None:
            visible = self._intersects(planes, error)
        else:
            visible = self._select_cells(planes, error)
        if self._invalid is not None:
            visible |= self._invalid
        return None if visible.all() else np.flatnonzero(visible)
