"""Opt-in, immediate collision queries in world coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, inf
from numbers import Real
from typing import TypeVar

from kivyfn.three.math._validation import vector
from kivyfn.three.math.vector import Vector3

from .grid import SpatialHash
from .raycast import intersect_ray
from .shapes import (
    BoxCollider,
    CapsuleCollider,
    ShapeCollider,
    SphereCollider,
    positive,
)
from .sweep import contact_point, penetration, sweep
from .terrain import TerrainCollider

_PRIMITIVES = (BoxCollider, CapsuleCollider, SphereCollider)
_TARGETS = (*_PRIMITIVES, TerrainCollider)
_Shape = TypeVar("_Shape", bound=ShapeCollider)


def _unit(direction: Vector3):
    axis = vector(direction)
    length = hypot(*axis)
    if not length:
        raise ValueError("Cast direction cannot be zero.")
    return tuple(v / length for v in axis)


def _distance(value: float) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError("max_distance must be a real number.")
    if not value >= 0:
        raise ValueError("max_distance must be nonnegative.")
    return float(value)


@dataclass(frozen=True, slots=True)
class RaycastHit:
    collider: ShapeCollider
    distance: float
    point: Vector3
    normal: Vector3


class CollisionWorld3D:
    """Index explicit world-space shapes independently of camera visibility."""

    def __init__(self, cell_size: float = 2.0) -> None:
        self._grid = SpatialHash(positive(cell_size))
        self._order: dict[ShapeCollider, int] = {}
        self._next = 0
        self._candidates = 0
        self._revision = 0

    def __len__(self) -> int:
        return len(self._order)

    @property
    def colliders(self) -> tuple[ShapeCollider, ...]:
        """Snapshot registration order. Shapes themselves remain live."""
        return tuple(self._order)

    @property
    def cell_size(self) -> float:
        return self._grid.size

    @property
    def last_candidate_count(self) -> int:
        """Distinct broad-phase candidates before filters and exact tests."""
        return self._candidates

    def add(self, collider: _Shape) -> _Shape:
        if not isinstance(collider, _TARGETS):
            raise TypeError("Expected a primitive or terrain collider.")
        if collider._world is not None:
            raise ValueError("Collider already belongs to a world.")
        self._grid.add(collider)
        self._order[collider] = self._next
        self._next += 1
        collider._world = self
        self._revision += 1
        return collider

    def remove(self, collider: ShapeCollider) -> None:
        if collider not in self._order:
            raise ValueError("Collider does not belong to this world.")
        self._grid.discard(collider)
        del self._order[collider]
        collider._world = None
        self._revision += 1

    def clear(self) -> None:
        for collider in self._order:
            collider._world = None
        self._order.clear()
        self._grid = SpatialHash(self.cell_size)
        self._next = self._candidates = 0
        self._revision += 1

    def _move(self, collider, bounds):
        self._grid.move(collider, bounds)
        self._revision += 1

    def _filter(self, candidates, layer_mask, include_triggers, ignore):
        if isinstance(layer_mask, bool) or not isinstance(layer_mask, int):
            raise TypeError("layer_mask must be an integer mask.")
        if not isinstance(include_triggers, bool):
            raise TypeError("include_triggers must be a bool.")
        if ignore is not None and not isinstance(ignore, ShapeCollider):
            raise TypeError("ignore must be one collider or None.")
        # Scanning registered shapes bounds the cost of oversized queries.
        if candidates is None:
            candidates = self._order
        self._candidates = len(candidates)
        for item in candidates:
            if item is ignore or not item._enabled:
                continue
            if not include_triggers and item._is_trigger:
                continue
            if layer_mask & (1 << item._layer):
                yield item

    def _nearby(self, body, layer_mask, include_triggers, ignore):
        """Filtered broad phase. Callers order hits after exact tests."""
        candidates = self._grid.overlap(body._bounds)
        return self._filter(candidates, layer_mask, include_triggers, ignore)

    def _deepest(self, body, *, layer_mask, include_triggers, ignore):
        # Combine overlap and recovery so each triangle is tested once.
        items = self._nearby(body, layer_mask, include_triggers, ignore)
        best = None
        for item in items:
            pair = penetration(body, item)
            if pair is not None:
                depth, normal = pair
                candidate = depth, -self._order[item], normal
                if best is None or candidate > best:
                    best = candidate
        if best is not None:
            return best[0], best[2]
        return None

    def overlap(
        self,
        collider: ShapeCollider,
        *,
        layer_mask: int = -1,
        include_triggers: bool = True,
        ignore: ShapeCollider | None = None,
    ) -> tuple[ShapeCollider, ...]:
        """Return touching shapes in registration order, excluding self."""
        if not isinstance(collider, _PRIMITIVES):
            raise TypeError("Query with a box, sphere or capsule.")
        items = self._nearby(collider, layer_mask, include_triggers, ignore)
        hits = [
            item
            for item in items
            if item is not collider and item._overlaps(collider)
        ]
        hits.sort(key=self._order.__getitem__)
        return tuple(hits)

    def overlap_box(self, center: Vector3, size: Vector3, **filters):
        return self.overlap(BoxCollider(center, size), **filters)

    def overlap_sphere(self, center: Vector3, radius: float, **filters):
        return self.overlap(SphereCollider(center, radius), **filters)

    def overlap_capsule(
        self, center: Vector3, radius: float, height: float, **filters
    ):
        query = CapsuleCollider(center, radius, height)
        return self.overlap(query, **filters)

    def raycast(
        self,
        origin: Vector3,
        direction: Vector3,
        max_distance: float = inf,
        *,
        layer_mask: int = -1,
        include_triggers: bool = True,
        ignore: ShapeCollider | None = None,
    ) -> RaycastHit | None:
        """Return the nearest hit. Distances are measured in world units."""
        point = vector(origin)
        unit = _unit(direction)
        limit = _distance(max_distance)
        candidates = self._grid.ray(point, unit, limit)
        items = self._filter(candidates, layer_mask, include_triggers, ignore)
        best = None
        for item in items:
            if isinstance(item, TerrainCollider):
                hit = item._ray(point, unit, limit)
            else:
                hit = intersect_ray(item, point, unit, limit)
            if hit is None:
                continue
            distance, normal = hit
            # Registered order breaks ties regardless of grid traversal.
            candidate = distance, self._order[item], item, normal
            if best is None or candidate < best:
                best = candidate
        if best is None:
            return None
        distance, _, shape, normal = best
        position = Vector3(*point) + Vector3(*unit) * distance
        return RaycastHit(shape, distance, position, Vector3(*normal))

    def sphere_cast(
        self,
        center: Vector3,
        radius: float,
        direction: Vector3,
        max_distance: float = inf,
        **filters,
    ) -> RaycastHit | None:
        """Sweep a sphere and return the first contact on a target."""
        shape = SphereCollider(center, radius)
        return self._cast(shape, direction, max_distance, **filters)

    def capsule_cast(
        self,
        center: Vector3,
        radius: float,
        height: float,
        direction: Vector3,
        max_distance: float = inf,
        **filters,
    ) -> RaycastHit | None:
        """Sweep an upright capsule. Height includes both caps."""
        shape = CapsuleCollider(center, radius, height)
        return self._cast(shape, direction, max_distance, **filters)

    def _cast(
        self,
        shape,
        direction,
        max_distance,
        accept=None,
        /,
        *,
        layer_mask=-1,
        include_triggers=True,
        ignore=None,
    ):
        unit = _unit(direction)
        limit = _distance(max_distance)
        r = shape._radius
        extents = r, r + shape._core[1], r
        point = shape._center
        candidates = self._grid.ray(point, unit, limit, extents)
        items = self._filter(candidates, layer_mask, include_triggers, ignore)
        best = None
        for item in items:
            if isinstance(item, TerrainCollider):
                result = item._query(
                    point, unit, limit, r, shape._core[1], accept
                )
                if result is None:
                    continue
                travel, normal, surface = result
                distance = max(0.0, travel)
            else:
                hit = sweep(shape, item, unit, limit)
                if hit is None:
                    continue
                distance, normal = hit
                if accept is not None and not accept(unit, normal):
                    continue
                surface = None
            candidate = distance, self._order[item], item, normal, surface
            if best is None or candidate < best:
                best = candidate
        if best is None:
            return None
        distance, _, target, normal, surface = best
        if surface is None:
            center = tuple(p + d * distance for p, d in zip(point, unit))
            contact = contact_point(target, center, normal)
        else:
            contact = Vector3(*surface)
        return RaycastHit(target, distance, contact, Vector3(*normal))
