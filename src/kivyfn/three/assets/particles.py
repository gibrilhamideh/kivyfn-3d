"""Pooled billboard simulation. The scene or game owns the simulation clock."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import cos, floor, hypot, radians, tau
from numbers import Integral, Real
from typing import Literal
from weakref import WeakSet

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kivyfn.three.graph.node import Node3D
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.math._validation import number
from kivyfn.three.render.wind import WindZone

Range = float | tuple[float, float]
XYZ = tuple[float, float, float]
Color = tuple[float, float, float, float]
Curve = Sequence[tuple[float, float]]
ColorCurve = Sequence[tuple[float, XYZ | Color]]


def _count(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("Expected an integer particle count.")
    if value < 0:
        raise ValueError("Particle counts must be nonnegative.")
    return int(value)


def _vector(value, length):
    result = tuple(number(v) for v in value)
    if len(result) != length:
        raise ValueError(f"Expected {length} components.")
    return result


def _color(value):
    rgba = tuple(number(v) for v in value)
    if len(rgba) == 3:
        rgba += (1.0,)
    if len(rgba) != 4 or not all(0 <= c <= 1 for c in rgba):
        raise ValueError("Expected RGB or RGBA components from 0 to 1.")
    return rgba


def _interval(name, value):
    if isinstance(value, Real):
        value = value, value
    low, high = _vector(value, 2)
    if high < low or (name != "rotation" and low < 0):
        raise ValueError(f"Invalid {name} range.")
    if name == "lifetime" and np.float32(low) == 0:
        raise ValueError("Lifetime must be positive.")
    return low, high


def _curve(name, keys):
    result = []
    for t, value in keys:
        t = number(t)
        if not 0 <= t <= 1 or (result and t <= result[-1][0]):
            raise ValueError("Curve times must increase within [0, 1].")
        if name == "color_over_lifetime":
            value = _color(value)
        else:
            value = number(value)
            if name != "rotation_over_lifetime" and value < 0:
                raise ValueError("Curve factors must be nonnegative.")
            if name == "opacity_over_lifetime" and value > 1:
                raise ValueError("Opacity cannot exceed 1.")
        result.append((t, value))
    if result and result[0][0] > 0:
        result.insert(0, (0.0, result[0][1]))
    if result and result[-1][0] < 1:
        result.append((1.0, result[-1][1]))
    return tuple(result)


def _cone_basis(direction):
    # Build the launch frame once per direction edit, even for tiny bursts.
    x, y, z = direction
    right = (z, 0, -x) if abs(y) < 0.9 else (0, -z, y)
    right = np.asarray(right, dtype=np.float32) / hypot(*right)
    axis = np.asarray(direction, dtype=np.float32)
    return np.stack((right, np.cross(axis, right), axis), axis=1)


@dataclass(slots=True, kw_only=True, eq=False)
class ParticleEffect:
    """Shared settings in metres, seconds and degrees.

    Lifetime, initial speed, size and rotation are sampled once per birth.
    Curves use normalized age and linear interpolation. Color, opacity,
    size and launch speed are factors. Rotation adds an angle in degrees.
    A nonzero streak extends each quad along a world vector in metres
    and overrides rotation. Size still controls the width.
    """

    texture: Texture2D | None = None
    rate: float = 10.0
    lifetime: Range = 1.0
    speed: Range = 1.0
    direction: XYZ = (0.0, 1.0, 0.0)
    spread: float = 0.0
    gravity: XYZ = (0.0, 0.0, 0.0)
    wind_influence: float = 0.0
    size: Range = 0.1
    streak: XYZ = (0.0, 0.0, 0.0)
    rotation: Range = 0.0
    color: Color = (1.0, 1.0, 1.0, 1.0)
    blend_mode: Literal["alpha", "additive"] = "alpha"
    opacity_over_lifetime: Curve = ()
    size_over_lifetime: Curve = ()
    speed_over_lifetime: Curve = ()
    rotation_over_lifetime: Curve = ()
    color_over_lifetime: ColorCurve = ()
    _basis: NDArray[np.float32] = field(init=False, repr=False)
    _emitters: WeakSet = field(default_factory=WeakSet, init=False, repr=False)

    def __setattr__(self, name, value):
        # Validate edits as well as initial values, before notifying users
        # of a shared effect. Keep copied settings immutable between edits.
        if name in ("lifetime", "speed", "size", "rotation"):
            value = _interval(name, value)
        elif name.endswith("_over_lifetime"):
            value = _curve(name, value)
        elif name in ("rate", "wind_influence", "spread"):
            value = number(value)
            if value < 0 or (name == "spread" and value > 180):
                raise ValueError(f"Invalid {name}.")
        elif name in ("gravity", "direction", "streak"):
            value = _vector(value, 3)
            if name == "direction":
                length = hypot(*value)
                if not length:
                    raise ValueError("Direction must be nonzero.")
                value = tuple(v / length for v in value)
                object.__setattr__(self, "_basis", _cone_basis(value))
        elif name == "color":
            value = _color(value)
        elif name == "blend_mode" and value not in ("alpha", "additive"):
            raise ValueError("Expected alpha or additive blending.")
        elif name == "texture" and value is not None:
            if not isinstance(value, Texture2D):
                raise TypeError("Expected a Texture2D or None.")
        object.__setattr__(self, name, value)
        for emitter in getattr(self, "_emitters", ()):
            emitter._changed()


def _matrix(node):
    # Birth can precede the renderer's next transform flush. Read pending
    # transforms without changing dirty flags, including detached parents.
    result = None
    while node is not None:
        matrix = node.local_matrix
        if node._local_matrix_dirty:
            matrix = node.transform.to_matrix4(origin=node.origin)
        values = matrix.values
        result = values if result is None else values @ result
        node = node.parent
    return result


def _sample(interval, random):
    lo, hi = interval
    return lo + random * (hi - lo)


def _directions(u, v, spread):
    # Uniform solid angle in a cone about the local Z axis.
    z = 1 - u * (1 - cos(radians(spread)))
    phi = tau * v
    width = np.sqrt(np.maximum(0, 1 - z * z))
    return np.array([width * np.cos(phi), width * np.sin(phi), z])


def _velocity(effect, random):
    speed = _sample(effect.speed, random[5])
    if not effect.spread:
        return effect._basis[:, 2:3] * speed
    rays = _directions(random[3], random[4], effect.spread)
    return (effect._basis @ rays) * speed


def _distance(curve, fraction):
    # Exact integral of the speed multiplier, even when one frame crosses
    # several keys. This avoids jumps and frame-rate-dependent displacement.
    result = np.zeros_like(fraction)
    for (a, start), (b, end) in pairwise(curve):
        dt = np.clip(fraction - a, 0.0, b - a)
        result += dt * (start + dt * (0.5 * (end - start) / (b - a)))
    return result


def _appearance(effect, rows, age, life):
    rows[:, 5:] = effect.color
    if not (
        effect.size_over_lifetime
        or effect.rotation_over_lifetime
        or effect.color_over_lifetime
        or effect.opacity_over_lifetime
    ):
        return
    # Motion is finished. Reuse the age scratch row for normalized age.
    fraction = np.divide(age, life, out=age)
    if effect.size_over_lifetime:
        times, values = zip(*effect.size_over_lifetime)
        rows[:, 3] *= np.interp(fraction, times, values)
    if effect.rotation_over_lifetime:
        times, values = zip(*effect.rotation_over_lifetime)
        rows[:, 4] += np.radians(np.interp(fraction, times, values))
    if effect.color_over_lifetime:
        times, colors = zip(*effect.color_over_lifetime)
        for index, values in enumerate(zip(*colors), start=5):
            rows[:, index] *= np.interp(fraction, times, values)
    if effect.opacity_over_lifetime:
        times, values = zip(*effect.opacity_over_lifetime)
        rows[:, 8] *= np.interp(fraction, times, values)


class ParticleEmitter3D(Node3D):
    """A fixed-capacity billboard pool. Call tick once per simulation step.

    Box and sphere dimensions are full extents about the emitter origin.
    World-space births capture the current transform. Local births follow
    the emitter. Diameter is always in world units. Gravity acts in the
    chosen simulation space and wind adds world-space horizontal drift.
    """

    def __init__(
        self,
        effect: ParticleEffect,
        *,
        max_particles: int = 1000,
        shape: Literal["point", "box", "sphere"] = "point",
        dimensions: XYZ = (1, 1, 1),
        simulation_space: Literal["world", "local"] = "world",
        seed: int | None = None,
        instancing: bool = True,
        frustum_culling: bool = True,
        tags: set[str] | None = None,
        **kwargs,
    ):
        if not isinstance(effect, ParticleEffect):
            raise TypeError("Expected a ParticleEffect.")
        limit = _count(max_particles)
        if limit == 0:
            raise ValueError("Particle capacity must be positive.")
        if shape not in ("point", "box", "sphere"):
            raise ValueError("Expected point, box or sphere.")
        dimensions = _vector(dimensions, 3)
        if min(dimensions) < 0:
            raise ValueError("Dimensions cannot be negative.")
        if simulation_space not in ("world", "local"):
            raise ValueError("Expected world or local space.")
        if not isinstance(instancing, bool) or not isinstance(
            frustum_culling, bool
        ):
            raise TypeError("Instancing and frustum culling must be bools.")
        super().__init__(**kwargs)
        self._effect = effect
        self._shape = shape
        self._dimensions = dimensions
        self._space = simulation_space
        self._tags = frozenset({"world"} if tags is None else tags)
        self.instancing = instancing
        self.frustum_culling = frustum_culling
        self._seed = np.random.SeedSequence(seed)
        self._rng = np.random.default_rng(self._seed)
        self._playing = self._paused = False
        self._carry = 0.0
        self._count = self._revision = 0
        self._cached = -1
        self._matrix_cache = None

        # Active particles form a dense prefix of every buffer. Double
        # precision ages avoid drifting past a lifetime after many ticks.
        self._state = np.empty((11, limit), np.float32)
        self._origin = self._state[:3]
        self._velocity = self._state[3:6]
        self._life, self._size, self._angle = self._state[6:9]
        self._drift = self._state[9:11]
        self._ages = np.empty(limit, np.float64)
        self._dead = np.empty(limit, bool)
        self._work = np.empty((4, limit), np.float32)
        self._rows = np.empty((limit, 9), np.float32)
        effect._emitters.add(self)

    @property
    def effect(self) -> ParticleEffect:
        return self._effect

    @property
    def tags(self) -> frozenset[str]:
        return self._tags

    @property
    def shape(self) -> str:
        return self._shape

    @property
    def dimensions(self) -> XYZ:
        return self._dimensions

    @property
    def simulation_space(self) -> str:
        return self._space

    @property
    def particle_count(self) -> int:
        return self._count

    @property
    def max_particles(self) -> int:
        return len(self._rows)

    @property
    def buffer_bytes(self) -> int:
        """Resident NumPy simulation, scratch and output storage."""
        buffers = self._state, self._ages, self._dead, self._work, self._rows
        return sum(array.nbytes for array in buffers)

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def playing(self) -> bool:
        return self._playing and not self._paused

    @property
    def paused(self) -> bool:
        return self._paused

    def _changed(self):
        self._revision += 1
        if self.scene is not None:
            self.scene.renderer.queue_particles(self)

    def play(self) -> None:
        """Start or resume continuous emission."""
        self._playing, self._paused = True, False

    def pause(self) -> None:
        """Freeze the simulation and continuous emission."""
        self._paused = True

    def stop(self) -> None:
        """Stop new births but let live particles finish."""
        self._playing = self._paused = False
        self._carry = 0.0

    def clear(self, *, reset_seed: bool = False) -> None:
        """Discard particles without changing playback or capacity.

        By default the random stream continues. Pass reset_seed=True to
        reproduce the initial stream on the next burst or tick.
        """
        if not isinstance(reset_seed, bool):
            raise TypeError("reset_seed must be a bool.")
        if reset_seed:
            self._rng = np.random.default_rng(self._seed)
        self._carry = 0.0
        if self._count:
            self._count = 0
            self._changed()

    def emit(self, count: int) -> int:
        """Emit an immediate burst and return the number that fit."""
        count = min(_count(count), self.max_particles - self._count)
        if count:
            self._spawn(count)
            self._changed()
        return count

    def emit_at(self, positions: ArrayLike) -> int:
        """Burst once per world XYZ point, in order up to pool capacity.

        Positions replace the spawn shape. Launch velocities still use the
        emitter transform. Requires world-space simulation.
        """
        if self._space != "world":
            raise ValueError("emit_at requires world-space simulation.")
        points = np.asarray(positions)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Expected an N by 3 array of world positions.")
        if points.dtype.kind not in "iuf":
            raise TypeError("Positions must be real numbers.")
        with np.errstate(over="ignore"):
            points = points.astype(np.float32, copy=False)
        if not np.isfinite(points).all():
            raise ValueError("Expected finite world positions.")
        count = min(len(points), self.max_particles - self._count)
        if count:
            self._spawn(count, points[:count])
            self._changed()
        return count

    def discard(self, mask: ArrayLike) -> int:
        """Remove selected live rows. Surviving particles may change order."""
        mask = np.asarray(mask)
        if mask.dtype.kind != "b" or mask.shape != (self._count,):
            raise ValueError("Expected one boolean per live particle.")
        before = self._count
        self._compact(mask)
        if before != self._count:
            self._changed()
        return before - self._count

    def _spawn(self, count, positions=None):
        start, end = self._count, self._count + count
        born = slice(start, end)
        effect = self.effect
        # Keep each particle's random draws together so splitting a burst
        # into multiple calls yields exactly the same seeded population.
        random = self._rng.random((count, 9), dtype=np.float32).T
        xyz = self._origin[:, born]
        if positions is not None:
            xyz[:] = positions.T
        elif self._shape == "point":
            xyz.fill(0)
        else:
            extent = np.asarray(self._dimensions, dtype=np.float32)[:, None]
            if self._shape == "box":
                xyz[:] = (random[:3] - 0.5) * extent
            else:
                rays = _directions(random[0], random[1], 180)
                xyz[:] = rays * np.cbrt(random[2]) * (extent * 0.5)
        velocity = _velocity(effect, random)
        if self._space == "world":
            matrix = _matrix(self)
            linear = matrix[:3, :3]
            if positions is None:
                xyz[:] = linear @ xyz + matrix[:3, 3:4]
            velocity = linear @ velocity
        self._velocity[:, born] = velocity
        self._life[born] = _sample(effect.lifetime, random[6])
        self._size[born] = _sample(effect.size, random[7])
        self._angle[born] = np.radians(_sample(effect.rotation, random[8]))
        self._drift[:, born] = 0
        self._ages[born] = 0
        self._count = end

    def _expire(self):
        n = self._count
        age = self._work[0, :n]
        age[:] = self._ages[:n]
        dead = self._dead[:n]
        np.greater_equal(age, self._life[:n], out=dead)
        self._compact(dead)

    def _compact(self, dead):
        n = self._count
        keep = n - int(np.count_nonzero(dead))
        if 0 < keep < n:
            # Fill only holes in the prefix, using live rows from the tail.
            holes = np.flatnonzero(dead[:keep])
            donors = keep + np.flatnonzero(~dead[keep:])
            self._state[:, holes] = self._state[:, donors]
            self._ages[holes] = self._ages[donors]
        self._count = keep

    def tick(self, dt: float, wind: WindZone | None = None) -> None:
        """Advance once, dropping excess emissions without building a queue."""
        dt = number(dt)
        if dt < 0:
            raise ValueError("Elapsed seconds must be nonnegative.")
        if wind is not None and not isinstance(wind, WindZone):
            raise TypeError("Expected a WindZone or None.")
        if self._paused or not dt:
            return
        before = self._count
        if before:
            self._ages[:before] += dt
            self._expire()
        existing = self._count
        rate = self.effect.rate
        if self._playing and rate:
            due = self._carry + dt * rate
            births = floor(due + 1e-12)
            self._carry = max(0.0, due - births)
            count = min(births, self.max_particles - existing)
            if count:
                self._spawn(count)
                # Stagger births within a frame instead of emitting clumps.
                steps = np.arange(count - 1, -1, -1, dtype=np.float64)
                self._ages[existing : self._count] = (
                    steps + self._carry
                ) / rate
                # Only a long frame can outlive a birth. Check the oldest
                # newborn before rescanning the entire pool.
                oldest = np.float32(self._ages[existing])
                if oldest >= np.float32(self.effect.lifetime[0]):
                    self._expire()
        if self._count and wind is not None and self.effect.wind_influence:
            gain = wind.strength * wind.speed * self.effect.wind_influence
            for axis, direction in enumerate(wind.direction):
                speed = direction * gain
                self._drift[axis, :existing] += speed * dt
                born = slice(existing, self._count)
                self._drift[axis, born] += speed * self._ages[born]
        if before or self._count:
            self._changed()

    def render_data(self) -> NDArray[np.float32]:
        """Borrow live float32 rows of world XYZ, diameter, radians and RGBA.

        The next update may reuse this buffer. Copy it to keep a snapshot.
        """
        n = self._count
        rows = self._rows[:n]
        if not n:
            return rows
        matrix = _matrix(self) if self._space == "local" else None
        if self._cached == self._revision:
            if matrix is None or np.array_equal(matrix, self._matrix_cache):
                return rows

        effect = self.effect
        xyz = self._work[:3, :n]
        age = self._work[3, :n]
        age[:] = self._ages[:n]
        life = self._life[:n]
        elapsed = age
        if effect.speed_over_lifetime:
            fraction = np.divide(age, life, out=xyz[0])
            elapsed = life * _distance(effect.speed_over_lifetime, fraction)
        np.multiply(self._velocity[:, :n], elapsed, out=xyz)
        xyz += self._origin[:, :n]
        for i, acceleration in enumerate(effect.gravity):
            if acceleration:
                xyz[i] += (0.5 * acceleration) * age * age
        if matrix is not None:
            self._matrix_cache = matrix.copy()
            xyz[:] = matrix[:3, :3] @ xyz + matrix[:3, 3:4]
        xyz[::2] += self._drift[:, :n]
        rows[:, :3] = xyz.T
        rows[:, 3] = self._size[:n]
        rows[:, 4] = self._angle[:n]
        _appearance(effect, rows, age, life)
        self._cached = self._revision
        return rows
