"""Screen-space submission of transparent, depth-tested particle quads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .frustum import clip_planes

if TYPE_CHECKING:
    from kivyfn.three.assets.particles import ParticleEmitter3D

    from .stage import RenderStage


@dataclass(frozen=True, slots=True)
class ParticleStats:
    """Last submitted frame. Memory figures exclude caller-owned textures."""

    visible: int = 0
    culled: int = 0
    draw_calls: int = 0
    instanced: bool = False
    buffer_bytes: int = 0
    gpu_bytes: int = 0
    error: str | None = None


def _bounds(rows, streak):
    # Strided column reductions avoid copying a full Nx3 position array.
    xyz = rows[:, :3].T
    lo = np.min(xyz, axis=1).astype(float)
    hi = np.max(xyz, axis=1).astype(float)
    # A rotated square's half-diagonal is smaller than its full width.
    extent = (hi - lo) * 0.5 + float(rows[:, 3].max())
    if any(streak):
        extent += 0.5 * np.abs(streak)
    return (lo + hi) * 0.5, extent


class ParticlePass:
    """One shared draw backend per screen, independent of the mesh shader."""

    def __init__(self, stage: RenderStage):
        from .particle_draw import ParticleDraw

        self.stage = stage
        self.backend = ParticleDraw(stage)
        self.emitters: dict[int, ParticleEmitter3D] = {}
        self.stats = ParticleStats()
        self._projection = self._view = None

    def _camera(self):
        uniforms = self.stage.uniforms
        proj = uniforms["projection_mat"]
        view = uniforms["view_mat"]
        if self._projection is proj and self._view is view:
            return
        self._projection, self._view = proj, view
        camera = np.asarray(view.tolist()).T
        self._depth = camera[2, :3]
        planes = clip_planes(np.asarray(proj.tolist()).T @ camera)
        self._normals = planes[:, :3]
        self._offsets = planes[:, 3]
        self._radii = np.abs(self._normals)

    def _outside(self, center, extent):
        distance = self._normals @ center + self._offsets
        radius = self._radii @ extent
        return bool(np.any(distance + radius < 0))

    def draw(self) -> None:
        visible = culled = calls = 0
        error = None
        all_instanced = True
        queue = []
        for emitter in self.emitters.values():
            if not emitter.particle_count or not emitter.visible_in_tree:
                continue
            additive = emitter.effect.blend_mode == "additive"
            depth = 0.0
            sort = not additive and len(self.emitters) > 1
            if emitter.frustum_culling or sort:
                self._camera()
                rows = emitter.render_data()
                center, extent = _bounds(rows, emitter.effect.streak)
                if emitter.frustum_culling and self._outside(center, extent):
                    culled += emitter.particle_count
                    continue
                if sort:
                    depth = float(self._depth @ center)
            queue.append((additive, depth, emitter))

        # Negative view Z faces forward. Resolve alpha before adding light.
        queue.sort(key=lambda item: item[:2])
        draw = self.backend
        for _, _, emitter in queue:
            count = draw.draw(emitter)
            if count:
                visible += emitter.particle_count
                calls += count
                all_instanced = all_instanced and draw.instanced
            if draw.error:
                error = str(draw.error)
        self.stats = ParticleStats(
            visible,
            culled,
            calls,
            bool(calls) and all_instanced,
            draw.buffer_bytes,
            draw.gpu_bytes,
            error,
        )

    def close(self) -> None:
        self.emitters.clear()
        self.backend.close()
        self.stats = ParticleStats()
