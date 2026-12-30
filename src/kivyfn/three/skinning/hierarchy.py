"""Evaluate independent bones together without changing skeleton order."""

from __future__ import annotations

import numpy as np


class BoneHierarchy:
    """One skeleton owns the level layout and any matrix workspace."""

    @classmethod
    def create(cls, parents: np.ndarray) -> BoneHierarchy | None:
        # Packing and checking the topology costs more on tiny skeletons.
        if len(parents) < 8 or parents.ndim != 1:
            return None

        depths = []
        levels = []
        for index, parent in enumerate(parents.tolist()):
            depth = 0 if parent < 0 else depths[parent] + 1
            depths.append(depth)
            if depth == len(levels):
                levels.append([])
            levels[depth].append(index)

        # Long chains have too few independent products to amortize gathers.
        if 2 * len(levels) > len(parents):
            return None
        return cls(parents, levels)

    def __init__(self, parents: np.ndarray, levels: list[list[int]]) -> None:
        self.parents = parents.copy()
        order = np.array([i for level in levels for i in level], dtype=np.intp)
        positions = np.arange(len(order), dtype=np.intp)
        self.packed = not np.array_equal(order, positions)
        if self.packed:
            # A depth-first import can put siblings far apart. Gather once
            # per pose and restore the original order after the last level.
            self.order = order
            self.inverse = np.empty_like(order)
            self.inverse[order] = positions
            positions = self.inverse
            self.local = np.empty((len(order), 4, 4), dtype=np.float32)
            self.world = np.empty_like(self.local)

        self.roots = slice(0, len(levels[0]))
        self.levels = []
        capacity = 0
        for level in levels[1:]:
            start = int(positions[level[0]])
            target = slice(start, start + len(level))
            indices = positions[parents[level]]
            first = int(indices[0])
            # A shared parent broadcasts. Consecutive parents need only a
            # view. Irregular branches share one reusable gather buffer.
            if np.all(indices == first):
                self.levels.append((target, first, None))
            elif np.all(np.diff(indices) == 1):
                source = slice(first, first + len(level))
                self.levels.append((target, source, None))
            else:
                capacity = max(capacity, len(level))
                self.levels.append((target, slice(0, len(level)), indices))
        self.scratch = np.empty((capacity, 4, 4), dtype=np.float32)

    def sync(
        self, root: np.ndarray, local: np.ndarray, world: np.ndarray
    ) -> None:
        # All indices are prevalidated. "clip" lets take write directly
        # into the supplied buffers without an extra temporary array.
        output = world
        if self.packed:
            local.take(self.order, axis=0, out=self.local, mode="clip")
            local, world = self.local, self.world

        matmul = np.matmul
        matmul(root, local[self.roots], out=world[self.roots])
        for target, source, indices in self.levels:
            if indices is None:
                parent = world[source]
            else:
                parent = self.scratch[source]
                world.take(indices, axis=0, out=parent, mode="clip")
            matmul(parent, local[target], out=world[target])

        if self.packed:
            world.take(self.inverse, axis=0, out=output, mode="clip")
