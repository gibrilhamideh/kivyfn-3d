from __future__ import annotations

from collections.abc import Iterable
from math import isfinite

from kivyfn.three.graph.node import Node3D


class StaticBatch3D(Node3D):
    """Combine adjacent, compatible rigid children into fewer stage draws.

    Share a Material between direct Object3D children. Their local transforms
    are baked into a separate mesh. Moving this node or its ancestors only
    changes draw transforms. Local edits are coalesced at the next flush.

    Pass stage names to restrict batching to shaders that work in batch
    space. Object-ID passes always keep individual draws. Optional cell_size
    separates children by the grid cell containing their local origin.
    """

    def __init__(
        self,
        name: str = "",
        *,
        cell_size: float | None = None,
        stages: Iterable[str] | None = None,
        **kwargs,
    ) -> None:
        if cell_size is not None and (
            not isfinite(cell_size) or cell_size <= 0
        ):
            raise ValueError("cell_size must be finite and positive.")
        if isinstance(stages, str):
            stages = (stages,)
        self._stages = None if stages is None else frozenset(stages)
        self._cell_size = cell_size
        super().__init__(name=name, **kwargs)

    @property
    def cell_size(self) -> float | None:
        return self._cell_size

    @property
    def stages(self) -> frozenset[str] | None:
        return self._stages

    def rebuild(self) -> None:
        """Queue a fresh bake after editing source buffers in place."""
        if self.scene is not None:
            self.scene.renderer.queue_static_batch(self)
