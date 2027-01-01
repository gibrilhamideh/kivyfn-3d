"""Kinematic movement of an upright capsule in a collision world."""

from __future__ import annotations

from math import cos, hypot, radians, ulp

from kivyfn.three.collision import (
    BoxCollider,
    CapsuleCollider,
    CollisionWorld3D,
    RaycastHit,
)
from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.vector import Vector3

_DOWN = Vector3(0, -1, 0)
_UP = Vector3(0, 1, 0)


def _blocking(direction, normal):
    # Touching the floor must not hide a wall further along the path.
    x, y, z = direction
    a, b, c = normal
    return x * a + y * b + z * c < -8 * ulp(1.0)


def _slide(motion, normal, wall, lift):
    slide = motion - normal * motion.dot(normal)
    if not wall:
        return slide
    y = min(lift, max(0, motion.y))
    if slide.y > y:
        # Cancel uphill travel without converting it into vertical speed.
        # A jump keeps its own lift. Gravity can still slide us downhill.
        scale = normal.y * (slide.y - y) / (normal.x**2 + normal.z**2)
        slide += normal * scale
        slide.y = y
    return slide


class CharacterController3D:
    """Move a capsule by a world displacement. The caller owns velocity."""

    def __init__(
        self,
        world: CollisionWorld3D,
        collider: CapsuleCollider,
        *,
        layer_mask: int = -1,
        skin_width: float = 0.0,
        max_iterations: int = 6,
        slope_limit: float = 45.0,
        step_offset: float = 0.0,
        ground_snap_distance: float = 0.0,
    ) -> None:
        if not isinstance(world, CollisionWorld3D):
            raise TypeError("Expected a CollisionWorld3D.")
        if not isinstance(collider, CapsuleCollider):
            raise TypeError("Expected a CapsuleCollider.")
        if isinstance(layer_mask, bool) or not isinstance(layer_mask, int):
            raise TypeError("layer_mask must be an integer mask.")
        if type(max_iterations) is not int or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer.")
        skin_width = number(skin_width)
        if not 0 <= skin_width < collider.radius:
            raise ValueError("skin_width must be in [0, radius).")
        slope_limit = number(slope_limit)
        step_offset = number(step_offset)
        ground_snap_distance = number(ground_snap_distance)
        if not 0 <= slope_limit <= 90:
            raise ValueError("slope_limit must be in [0, 90] degrees.")
        if step_offset < 0:
            raise ValueError("step_offset must be nonnegative.")
        if ground_snap_distance < 0:
            raise ValueError("ground_snap_distance must be nonnegative.")
        self._slope_limit = slope_limit
        # Include slopes at the limit despite rounding. Walls never support.
        cosine = cos(radians(slope_limit))
        self._ground_y = max(ulp(1.0), cosine - 8 * ulp(1.0))
        self._step = step_offset
        self._snap = ground_snap_distance
        self._ledge = None
        self.world = world
        self.collider = collider
        self.layer_mask = layer_mask
        self._skin = skin_width
        self._iterations = max_iterations
        self.is_grounded = False
        self.stuck = False
        self.contacts: tuple[RaycastHit, ...] = ()

    @property
    def skin_width(self) -> float:
        return self._skin

    @property
    def max_iterations(self) -> int:
        return self._iterations

    @property
    def slope_limit(self) -> float:
        """Steepest walkable inclination in degrees from horizontal."""
        return self._slope_limit

    @property
    def step_offset(self) -> float:
        """Maximum height of a box ledge the capsule may step onto."""
        return self._step

    @property
    def ground_snap_distance(self) -> float:
        """Maximum extra downward travel while following the ground."""
        return self._snap

    def _support(self, direction, normal):
        return normal[1] >= self._ground_y

    def _ground(self, body, filters, epsilon, snap=0.0):
        cast = self.world._cast
        limit = self._skin + epsilon
        if snap or self._ledge is not None:
            # A steeper surface between us and the floor must stop a snap.
            hit = cast(body, _DOWN, limit + snap, _blocking, **filters)
            if hit is None:
                return None
            if hit.normal.y >= self._ground_y or hit.collider is self._ledge:
                if hit.distance > limit:
                    body.center += _DOWN * (hit.distance - self._skin)
                return hit
        # At a seam, a simultaneous wall hit must not obscure real support.
        return cast(body, _DOWN, limit, self._support, **filters)

    def _step_up(self, body, box, motion, floor, filters, epsilon):
        top = box._bounds[1][1]
        rise = top - (body.center.y - 0.5 * body.height)
        if rise + floor.distance > self._step + epsilon:
            return False
        lift = max(0, rise) + self._skin + epsilon
        cast = self.world._cast
        ceiling = cast(body, _UP, lift, _blocking, **filters)
        if ceiling is not None:
            if ceiling.distance < rise - epsilon:
                return False
            lift = ceiling.distance

        # Use a separate capsule so a failed attempt cannot move the player.
        center = body.center + _UP * lift
        trial = CapsuleCollider(center, body.radius, body.height)
        across = Vector3(motion.x, 0, motion.z)
        length = hypot(across.x, across.z)
        obstruction = cast(trial, across, length, _blocking, **filters)
        if obstruction is not None:
            travel = obstruction.distance - self._skin
            if travel <= epsilon:
                return False
            across *= travel / length
        trial.center += across
        drop = lift + floor.distance + epsilon
        landing = cast(trial, _DOWN, drop, _blocking, **filters)
        if landing is None:
            return False
        # Short simulation ticks can leave the rounded foot on the edge
        # until enough horizontal movement puts it on the flat top.
        if landing.normal.y < self._ground_y and landing.collider is not box:
            return False
        self._ledge = box if landing.collider is box else None
        travel = max(0, landing.distance - self._skin)
        body.center = trial.center + _DOWN * travel
        return True

    def _recover(self, body, filters, epsilon):
        # Requery after each correction. A push out of a wall can reach
        # another cell. Never commit a partial recovery from a tight gap.
        for step in range(self._iterations + 1):
            pair = self.world._deepest(body, **filters)
            if pair is None or pair[0] <= epsilon:
                return True
            if step == self._iterations:
                return False
            depth, normal = pair
            body.center += Vector3(*normal) * depth

    def try_restore(self, center: Vector3) -> bool:
        """Teleport to a checkpoint only if still clear and grounded.

        Checks the destination, not the route. The caller owns velocity.
        """
        body = self.collider
        target = Vector3(*vector(center))
        probe = CapsuleCollider(target, body.radius, body.height)
        filters = dict(
            layer_mask=self.layer_mask, include_triggers=False, ignore=body
        )
        epsilon = 32 * ulp(max(body.radius, *map(abs, probe.center)))
        pair = self.world._deepest(probe, **filters)
        if pair is not None and pair[0] > epsilon:
            return False
        floor = self.world._cast(
            probe, _DOWN, self._skin + epsilon, self._support, **filters
        )
        if floor is None:
            return False
        body.center = probe.center
        self.is_grounded = True
        self.stuck = False
        self._ledge = None
        self.contacts = ()
        return True

    def move(self, displacement: Vector3) -> Vector3:
        """Apply a displacement and return actual travel including recovery."""
        motion = Vector3(*vector(displacement))
        collider = self.collider
        if collider._world is not None and collider._world is not self.world:
            raise ValueError("The capsule belongs to a different world.")
        start = collider.center
        # Work on a separate query shape. Reindex the live body only once.
        body = CapsuleCollider(start, collider.radius, collider.height)
        filters = {
            "layer_mask": self.layer_mask,
            "include_triggers": False,
            "ignore": collider,
        }
        epsilon = 32 * ulp(max(collider.radius, *map(abs, start)))
        if not self._recover(body, filters, epsilon):
            self.stuck = True
            self._ledge = None
            self.is_grounded = False
            self.contacts = ()
            return Vector3.zero()

        floor = None
        lift = max(0, motion.y)
        if (self._step or self._snap) and not lift and (motion.x or motion.z):
            floor = self._ground(body, filters, epsilon)
        contacts = []
        cast = self.world._cast
        for _ in range(self._iterations):
            length = hypot(*motion)
            if length <= epsilon:
                break
            hit = cast(body, motion, length, _blocking, **filters)
            if hit is None:
                body.center += motion
                break
            contacts.append(hit)
            travel = max(0.0, hit.distance - self._skin)
            step = motion * (travel / length)
            normal = hit.normal
            # Anchor the capsule to the contact plane. Adding a long fall
            # to a high origin can otherwise leave a gap above the floor.
            center = body.center + step
            support = body.radius + body._core[1] * abs(normal.y)
            gap = min(hit.distance, self._skin) * -motion.dot(normal) / length
            error = support + gap - (center - hit.point).dot(normal)
            # Re-anchoring an existing touch for sub-ULP differences can
            # twist edge normals and block the next tangent at large offsets.
            if travel or abs(error) > epsilon:
                body.center = center + normal * error
            remaining = motion - step
            wall = 0 < normal.y < self._ground_y
            if (
                floor is not None
                and self._step
                and isinstance(hit.collider, BoxCollider)
                and 0 <= normal.y < 1
                and remaining.x * normal.x + remaining.z * normal.z < 0
            ):
                box = hit.collider
                if self._step_up(
                    body, box, remaining, floor, filters, epsilon
                ):
                    break
                wall = True
            motion = _slide(remaining, normal, wall, lift)

        # Test support at the destination so walking off a ledge takes
        # effect this move. A nearby wall cannot mask a floor underneath.
        tolerance = 32 * ulp(max(collider.radius, *map(abs, body.center)))
        snap = self._snap if floor is not None else 0.0
        support = self._ground(body, filters, tolerance, snap)
        if support is None or support.normal.y >= self._ground_y:
            self._ledge = None
        end = body.center
        collider.center = end
        self.is_grounded = support is not None
        self.stuck = False
        self.contacts = tuple(contacts)
        return end - start
