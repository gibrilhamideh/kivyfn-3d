"""Vectorized screen-height selection for committed instance streams."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from kivyfn.three.assets.instances import InstanceCollection
    from kivyfn.three.render.frustum import InstanceBounds


class LODSelector:
    """Keep one detail history per camera, keyed by stable instance handles."""

    def __init__(
        self,
        thresholds: tuple[float, ...],
        hysteresis: float,
        fade_width: float = 0.0,
    ) -> None:
        # Negate the descending boundaries so searchsorted picks the first
        # matching level. The last level catches every remaining instance.
        self._limits = -np.asarray(thresholds[:-1], dtype=float)
        self._hysteresis = hysteresis
        self._lower = self._limits * (1.0 - hysteresis)
        self._upper = self._limits * (1.0 + hysteresis)
        self._handles = ()
        self._levels = np.empty(0, dtype=np.intp)
        self._hidden = {}
        self._bands = ()
        if fade_width:
            # Keep each band centred and disjoint even for close thresholds.
            heights = -self._limits
            widths = heights * fade_width
            gaps = np.diff(self._limits) * 0.5
            widths[:-1] = np.minimum(widths[:-1], gaps)
            widths[1:] = np.minimum(widths[1:], gaps)
            self._bands = tuple(zip(heights - widths, heights + widths))

    def select_faded(
        self,
        data: InstanceCollection,
        selected: np.ndarray | None,
        transforms: list[np.ndarray],
        bounds: InstanceBounds,
        bias: float,
    ) -> tuple[
        tuple[np.ndarray, ...], tuple[np.ndarray, ...], tuple[int, ...]
    ]:
        """Return rows, signed fine coverage and unique counts per level.

        A screen-space ramp replaces hysteresis. Opposite signs select
        complementary pixels of the same mask. Zero means fully opaque.
        """
        if not self._bands:
            rows = self.select(data, selected, transforms, bounds, bias)
            solid = tuple(np.zeros(len(r), np.float32) for r in rows)
            return rows, solid, tuple(map(len, rows))

        if selected is not None:
            selected = np.asarray(selected, dtype=np.intp)
            if np.any(selected[1:] <= selected[:-1]):
                selected = np.unique(selected)
        sizes = bounds.projected_sizes(transforms, selected)
        sizes *= bias
        primary = self._limits.searchsorted(-sizes)
        visible = np.bincount(primary, minlength=len(self._bands) + 1)
        levels, fades = [], []
        weights = np.zeros(len(sizes), np.float32)

        def emit(mask):
            ids = np.flatnonzero(mask)
            levels.append(ids if selected is None else selected[ids])
            fades.append(weights[ids])

        remaining = True
        for low, high in self._bands:
            fine = sizes > low if high > low else sizes >= low
            coarse = sizes < high
            overlap = fine & coarse
            weights[overlap] = (sizes[overlap] - low) / (high - low)
            emit(remaining & fine)
            # Keep only this edge's weights for the coarser draw.
            weights[~overlap] = 0
            weights *= -1
            remaining = coarse
        emit(remaining)
        return tuple(levels), tuple(fades), tuple(visible.tolist())

    def _history(self, data: InstanceCollection) -> np.ndarray:
        # Commits reuse the same tuple until the packed row order changes.
        handles = data.visible_instances
        if handles is self._handles and (handles or not self._hidden):
            return self._levels

        previous = self._hidden
        previous.update(zip(self._handles, self._levels))
        if previous:
            self._levels = np.fromiter(
                (previous.pop(h, -1) for h in handles), np.intp, len(handles)
            )
            if previous:
                self._hidden = {
                    h: previous[h] for h in data.instances if h in previous
                }
        else:
            self._levels = np.full(len(handles), -1, dtype=np.intp)
        self._handles = handles
        return self._levels

    def select(
        self,
        data: InstanceCollection,
        selected: np.ndarray | None,
        transforms: list[np.ndarray],
        bounds: InstanceBounds,
        bias: float,
        eye: np.ndarray | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Divide one stage's visible rows in stable insertion order."""
        if selected is not None:
            selected = np.asarray(selected, dtype=np.intp)
            if np.any(selected[1:] <= selected[:-1]):
                selected = np.unique(selected)
        if not self._limits.size:
            if selected is None:
                selected = np.arange(len(data.matrices), dtype=np.intp)
            return (selected,)

        history = self._history(data) if self._hysteresis else None
        count = len(self._limits) + 1
        indices = slice(None) if selected is None else selected
        if not len(data.matrices) or (
            selected is not None and not len(selected)
        ):
            return tuple(np.empty(0, dtype=np.intp) for _ in range(count))

        sizes = bounds.projected_sizes(transforms, selected, eye)
        sizes *= -bias
        if history is None:
            levels = self._limits.searchsorted(sizes)
        else:
            # Clamp to the levels allowed by hysteresis. A sudden
            # change in size can therefore skip any number of levels.
            previous = history[indices]
            best = self._lower.searchsorted(sizes)
            worst = self._upper.searchsorted(sizes)
            levels = np.clip(previous, best, worst)
            fresh = previous < 0
            if fresh.any():
                levels[fresh] = self._limits.searchsorted(sizes[fresh])
            history[indices] = levels
        if selected is None:
            return tuple(np.flatnonzero(levels == i) for i in range(count))
        return tuple(selected[levels == i] for i in range(count))
