"""Rain-driven surface films, retained water and world-space ripple events."""

from __future__ import annotations

from collections import deque
from math import floor
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike

from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.vector import Vector3


def _seconds(value):
    value = number(value)
    if value <= 0 or np.float32(value) == 0:
        raise ValueError("Expected a positive duration in seconds.")
    return value


def _elapsed(value):
    value = number(value)
    if value < 0:
        raise ValueError("Elapsed seconds must be nonnegative.")
    return value


def _level(value):
    value = number(value)
    if not 0 <= value <= 1:
        raise ValueError("Expected a level between 0 and 1.")
    return value


def _clamp(value):
    # Avoid retaining a reflection pass for roundoff after the last dry step.
    if value <= 1e-12:
        return 0.0
    if value >= 1 - 1e-12:
        return 1.0
    return value


class WetSurface:
    """Independent film and pool levels for materials sharing an exposure.

    Full rain saturates the film in wet_time seconds, then fills puddles
    in fill_time more seconds. In clear weather the two levels recede
    concurrently. Partial rain mixes rainfall and evaporation rates.
    """

    def __init__(
        self,
        *,
        wet_time: float = 4.0,
        fill_time: float = 9.0,
        dry_time: float = 18.0,
        drain_time: float = 12.0,
    ):
        self._wet = 1 / _seconds(wet_time)
        self._fill = 1 / _seconds(fill_time)
        self._dry = 1 / _seconds(dry_time)
        self._drain = 1 / _seconds(drain_time)
        self._wetness = self._puddles = 0.0

    @property
    def wetness(self) -> float:
        return self._wetness

    @property
    def puddles(self) -> float:
        return self._puddles

    def set_levels(self, wetness: float, puddles: float) -> None:
        """Set both normalized levels instantly, e.g. to restore a snapshot."""
        self._wetness, self._puddles = _level(wetness), _level(puddles)

    def tick(self, dt: float, rain: float) -> None:
        """Advance by dt seconds at constant normalized rain intensity."""
        dt, rain = _elapsed(dt), _level(rain)
        if not dt:
            return
        film = rain * self._wet - (1 - rain) * self._dry
        pool = rain * self._fill - (1 - rain) * self._drain
        # Count only the portion of a step after saturation for filling.
        # Drainage continues even if the film is already gone.
        if pool <= 0:
            self._puddles = _clamp(self._puddles + dt * pool)
        elif film > 0:
            remaining = max(0.0, dt - (1 - self._wetness) / film)
            self._puddles = _clamp(self._puddles + remaining * pool)
        self._wetness = _clamp(self._wetness + dt * film)

    def apply(self, stage, ripples: RippleField | None = None, *, pooling=0.0):
        """Bind a snapshot to an opt-in PBR stage without changing materials.

        Pooling is the default retention mask on upward-facing surfaces.
        Custom shaders may provide a spatially varying mask instead.
        """
        if not getattr(stage.shader, "wet_surfaces", False):
            raise ValueError("Enable wet_surfaces on the PBR shader first.")
        pooling = _level(pooling)
        frequency = 0.0
        if ripples is not None:
            if not isinstance(ripples, RippleField):
                raise TypeError("Expected a RippleField or None.")
            if ripples.capacity > 8:
                raise ValueError("The PBR shader supports up to 8 ripples.")
            if self._puddles and ripples.active_count:
                frequency = 1.0 / ripples.lifetime
                rows = ripples.uniforms()
                rows.extend([0.0] * 4 for _ in range(8 - len(rows)))
                if stage.uniforms.get("kfn_waves") != rows:
                    stage.apply_uniform("kfn_waves", rows)
        levels = [self._wetness, self._puddles, pooling, frequency]
        if stage.uniforms.get("kfn_water") != levels:
            stage.apply_uniform("kfn_water", levels)


def _contacts(points):
    hits = np.asarray(points)
    if hits.shape == (0,):
        return hits
    if hits.ndim != 2 or hits.shape[1] != 3:
        raise ValueError("Expected an N by 3 array of world positions.")
    if hits.dtype.kind not in "iuf":
        raise TypeError("Positions must be real numbers.")
    hits = hits.astype(float, copy=False)
    if not (np.abs(hits) <= np.finfo(np.float32).max).all():
        raise ValueError("Expected finite float32 world positions.")
    return hits


class RippleField:
    """Select actual impacts near an observer within a fixed shader budget.

    Tick once before adding this step's batches. The first contact appears
    immediately. Each following time interval retains the nearest candidate.
    Emitted rings keep their original coordinates and contact time.
    """

    def __init__(self, capacity: int = 8, lifetime: float = 0.65):
        if isinstance(capacity, bool) or not isinstance(capacity, Integral):
            raise TypeError("Expected an integer ripple capacity.")
        if capacity <= 0:
            raise ValueError("Ripple capacity must be positive.")
        self._lifetime = _seconds(lifetime)
        self._interval = self._lifetime / int(capacity)
        self._rings = deque(maxlen=int(capacity))
        self.clear()

    @property
    def capacity(self) -> int:
        return self._rings.maxlen

    @property
    def lifetime(self) -> float:
        return self._lifetime

    @property
    def active_count(self) -> int:
        return len(self._rings)

    @property
    def impacts(self) -> int:
        """Ground contacts received since clear, including unsampled hits."""
        return self._impacts

    def clear(self) -> None:
        """Discard waves, pending candidates and the impact counter."""
        self._rings.clear()
        self._impacts = 0
        self._now = self._next = 0.0
        self._pending = None

    def tick(self, dt: float) -> None:
        """Advance wave ages, dropping expired impacts after a long pause."""
        self._now += _elapsed(dt)
        cutoff = self._now - self._lifetime
        while self._rings and self._rings[0][0] <= cutoff:
            self._rings.popleft()
        if self._pending is not None and self._now >= self._next:
            _, ring = self._pending
            self._pending = None
            if ring[0] > cutoff:
                self._rings.append(ring)
            # Keep fractional time across frames without queuing old waves.
            self._next = max(self._now, self._next + self._interval)
        if not self._rings:
            self._now = self._next = 0.0

    def impulse(self, point: Vector3, *, strength: float = 1.0) -> None:
        """Immediately admit one contact, even during a burst of rain."""
        x, _, z = vector(point)
        strength = number(strength)
        if not 0 < strength <= 4:
            raise ValueError("Expected strength in (0, 4].")
        self._rings.append((self._now, x, z, strength))
        self._impacts += 1
        self._next = self._now + self._interval

    def add(self, points: ArrayLike, center: Vector3) -> None:
        """Offer world XYZ contacts. Distance is measured in the XZ plane."""
        x, _, z = vector(center)
        hits = _contacts(points)
        if not len(hits):
            return
        distance = (hits[:, 0] - x) ** 2 + (hits[:, 2] - z) ** 2
        i = distance.argmin()
        self._impacts += len(hits)
        ring = self._now, float(hits[i, 0]), float(hits[i, 2]), 1.0
        if self._now >= self._next:
            self._rings.append(ring)
            self._next = self._now + self._interval
        elif self._pending is None or distance[i] < self._pending[0]:
            self._pending = distance[i], ring

    def uniforms(self) -> list[list[float]]:
        """Snapshot capacity vectors of X, Z, age in seconds and amplitude."""
        rows = [[x, z, self._now - t, a] for t, x, z, a in self._rings]
        rows.extend([0.0] * 4 for _ in range(self.capacity - len(rows)))
        return rows


class RainRings:
    """A moving window of rain contacts, separate from larger wakes.

    Preserve a complete wave cycle per square metre. Overlapping impacts
    in a busy cell still count as hits but cannot reset an expanding ring.
    """

    size = 32
    lifetime = 0.58

    def __init__(self):
        shape = self.size, self.size
        self._age = np.empty(shape, np.float32)
        self._pixels = np.zeros((*shape, 4), np.uint8)
        self.clear()

    def clear(self):
        self._age.fill(1.0)
        self.origin = (0, 0)
        self.impacts = self.active_count = 0

    def _move(self, origin):
        if origin == self.origin:
            return
        dx = self.origin[0] - origin[0]
        dz = self.origin[1] - origin[1]
        self.origin = origin
        if not self.active_count:
            return
        if max(abs(dx), abs(dz)) >= self.size:
            self._age.fill(1.0)
            self.active_count = 0
            return
        self._pixels = np.roll(self._pixels, (dz, dx), axis=(0, 1))
        self._age = np.roll(self._age, (dz, dx), axis=(0, 1))
        # Invalidate wrapped cells so contacts never jump across the view.
        if dx > 0:
            self._age[:, :dx] = 1
        elif dx < 0:
            self._age[:, dx:] = 1
        if dz > 0:
            self._age[:dz] = 1
        elif dz < 0:
            self._age[dz:] = 1

    def tick(self, dt):
        dt = _elapsed(dt)
        if self.active_count:
            self._age += min(1, dt / self.lifetime)
            np.minimum(self._age, 1, out=self._age)
            self.active_count = int(np.count_nonzero(self._age < 1))

    def add(self, points: ArrayLike, center: Vector3) -> None:
        """Accept an N by 3 array of world contacts on the open surface."""
        x, _, z = vector(center)
        hits = _contacts(points)
        half = self.size // 2
        if not len(hits):
            return
        self._move((floor(x) - half, floor(z) - half))
        self.impacts += len(hits)
        p = hits[:, ::2] - self.origin
        p = p[((p >= 0) & (p < self.size)).all(axis=1)]
        i, j = p.astype(np.intp).T
        free = self._age[j, i] >= 1
        i, j = i[free], j[free]
        self._age[j, i] = 0
        p = p[free]
        self._pixels[j, i, :2] = np.rint((p - np.floor(p)) * 255)
        self.active_count = int(np.count_nonzero(self._age < 1))

    def texture_pixels(self):
        """RGBA8 subcell XZ offsets and normalized age. Blue 255 is dry."""
        self._pixels[:, :, 2] = np.rint(self._age * 255)
        return self._pixels
