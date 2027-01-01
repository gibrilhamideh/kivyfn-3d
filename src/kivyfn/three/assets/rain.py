"""World-space rain and impact spray for an observer on a height field."""

from __future__ import annotations

from collections.abc import Callable
from math import ceil
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from kivyfn.three.assets.particles import ParticleEffect, ParticleEmitter3D
from kivyfn.three.assets.terrain import Terrain3D
from kivyfn.three.graph.node import Node3D
from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.vector import Vector3
from kivyfn.three.render.weather import Weather
from kivyfn.three.render.wind import WindZone

Cover: TypeAlias = Callable[[NDArray, NDArray], NDArray]
ImpactHandler: TypeAlias = Callable[[NDArray], None]


class _Drops(ParticleEmitter3D):
    """Fade streaks near the observer and at the edges of the spawn box."""

    eye = (0.0, 0.0, 0.0)
    _fade_key = None

    def positions(self):
        """Borrow the current centres without evaluating the camera fade."""
        return super().render_data()[:, :3]

    def render_data(self):
        rows = super().render_data()
        key = self.revision, self.eye
        if self._fade_key != key:
            a, b, c = self.eye
            x, y, z = rows[:, :3].T
            radial = (x - a) ** 2 + (z - c) ** 2
            distance = radial + (y - b) ** 2
            radius = self.dimensions[0] * 0.5
            near = np.clip((distance - 0.25) / 1.2, 0, 1)
            edge = np.clip((1.0 - radial / radius**2) * 2.5, 0, 1)
            rows[:, 8] = self.effect.color[3] * near * edge
            self._fade_key = key
        return rows


class Rain3D(Node3D):
    """Two bounded particle pools, driven explicitly in world coordinates.

    Attach to an untransformed root. Supply a Terrain3D or a flat world Y.
    A cover callback receives arrays of world X and Z and supplies the
    blocking height at each point, using -inf under open sky.
    Optional on_impact receives one N by 3 array of world XYZ ground
    contacts per nonempty substep, independent of the spray budget.
    """

    def __init__(
        self,
        terrain: Terrain3D | float = 0.0,
        *,
        cover: Cover | None = None,
        on_impact: ImpactHandler | None = None,
        rate: float = 3600.0,
        radius: float = 12.0,
        max_drops: int = 4096,
        max_splashes: int = 1024,
        seed: int | None = None,
        instancing: bool = True,
        tags: set[str] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._ground = (
            terrain if isinstance(terrain, Terrain3D) else number(terrain)
        )
        if cover is not None and not callable(cover):
            raise TypeError("Expected a cover sampler or None.")
        self._cover = cover
        self.on_impact = on_impact
        self._rate = number(rate)
        radius = number(radius)
        if radius <= 0 or self._rate < 0:
            raise ValueError("Expected positive radius and nonnegative rate.")
        drops = ParticleEffect(
            rate=0,
            speed=13.5,
            direction=(0, -1, 0),
            lifetime=1.5,
            wind_influence=2.1,
            size=(0.009, 0.016),
            color=(0.78, 0.86, 0.95, 0.43),
        )
        spray = ParticleEffect(
            speed=(0.7, 1.4),
            spread=54,
            lifetime=(0.08, 0.16),
            gravity=(0, -12, 0),
            size=(0.018, 0.038),
            color=(0.78, 0.87, 0.96, 0.76),
            size_over_lifetime=((0, 0.6), (0.3, 1), (1, 0.42)),
            opacity_over_lifetime=((0, 1), (0.36, 0.85), (1, 0)),
        )
        self.drops = _Drops(
            drops,
            shape="box",
            dimensions=(2 * radius, 0, 2 * radius),
            max_particles=max_drops,
            seed=seed,
            instancing=instancing,
            tags=tags,
        )
        self.splashes = ParticleEmitter3D(
            spray,
            max_particles=max_splashes,
            seed=seed,
            instancing=instancing,
            tags=tags,
        )
        self.add_child(self.drops)
        self.add_child(self.splashes)
        self._colors = (drops.color, spray.color)
        self.drops.play()
        self.impacts = 0

    @property
    def on_impact(self) -> ImpactHandler | None:
        return self._on_impact

    @on_impact.setter
    def on_impact(self, handler: ImpactHandler | None) -> None:
        if handler is not None and not callable(handler):
            raise TypeError("Expected a ground impact handler or None.")
        self._on_impact = handler

    def clear(self, *, reset_seed: bool = False) -> None:
        """Clear the volume and its cumulative ground impact counter."""
        self.drops.clear(reset_seed=reset_seed)
        self.splashes.clear(reset_seed=reset_seed)
        self.impacts = 0

    def _heights(self, x, z):
        if isinstance(self._ground, Terrain3D):
            return self._ground.sample_heights(x, z, outside=np.nan)
        return np.full_like(x, self._ground)

    def _collide(self, dt, velocity):
        # Read centres before applying the camera fade. A drop is consumed
        # once, either by cover, the terrain boundary or its first impact.
        rows = self.drops.positions()
        if not len(rows):
            return
        x, y, z = rows.T
        ground = self._heights(x, z)
        blocked = np.isnan(ground)
        if self._cover is not None:
            blocked |= y <= self._cover(x, z)
        landed = (y <= ground) & ~blocked
        hits = None
        if landed.any():
            # Backtrack the overshoot along the actual wind direction.
            # Re-sample the triangle under the corrected impact, so spray
            # always starts on the surface even on a steep bank.
            vx, vy, vz = velocity
            delay = np.minimum((y[landed] - ground[landed]) / vy, dt)
            u, v = x[landed] - vx * delay, z[landed] - vz * delay
            h = self._heights(u, v)
            valid = np.isfinite(h)
            if self._cover is not None:
                valid &= h > self._cover(u, v)
            hits = np.column_stack((u[valid], h[valid], v[valid]))
            self.impacts += len(hits)
            self.splashes.emit_at(hits.repeat(2, axis=0))
        self.drops.discard(landed | blocked)
        if self._on_impact is not None and hits is not None and len(hits):
            self._on_impact(hits)

    def tick(
        self,
        dt: float,
        weather: Weather,
        center: Vector3,
        wind: WindZone | None = None,
    ) -> None:
        """Follow center with new births only. dt is in seconds."""
        dt = number(dt)
        if dt < 0:
            raise ValueError("Elapsed seconds must be nonnegative.")
        if not isinstance(weather, Weather):
            raise TypeError("Expected Weather.")
        if wind is not None and not isinstance(wind, WindZone):
            raise TypeError("Expected a WindZone or None.")
        self.drops.eye = vector(center)
        x, y, z = self.drops.eye
        level = weather.rain
        effect = self.drops.effect
        if not level or not self._rate:
            if effect.rate or self.impacts:
                self.clear()
                effect.rate = 0
            return
        vx = vz = 0.0
        if wind is not None:
            speed = wind.strength * wind.speed * effect.wind_influence
            vx, vz = (d * speed for d in wind.direction)
        velocity = vx, -effect.speed[0], vz
        streak = tuple(speed * 0.017 for speed in velocity)
        if effect.streak != streak:
            effect.streak = streak
        if effect.rate != self._rate * level:
            effect.rate = self._rate * level
            # Remaining drops can live beyond the emission ramp. Blend them
            # away as the weather reaches clear instead of popping them off.
            fade = min(1.0, level * 6.0)
            for pool, color in zip((self.drops, self.splashes), self._colors):
                alpha = color[3] * fade
                if pool.effect.color[3] != alpha:
                    pool.effect.color = (*color[:3], alpha)
        # Move the birth plane upwind. Existing drops keep world positions.
        anchor = Vector3(x - vx * 0.5, y + 7.0, z - vz * 0.5)
        if self.drops.translation != anchor:
            self.drops.set_translation(anchor)
        if not dt:
            return
        # Bound work after suspension. Only the most recent drop lifetime
        # plus the spray lifetime can contribute to the current frame.
        dt = min(dt, effect.lifetime[1] + self.splashes.effect.lifetime[1])
        steps = ceil(dt * 30)
        step = dt / steps
        for _ in range(steps):
            self.splashes.tick(step)
            self.drops.tick(step, wind)
            self._collide(step, velocity)
