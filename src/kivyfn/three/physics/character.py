"""Kinematic movement of an upright capsule in a collision world."""

from __future__ import annotations

from math import hypot, sqrt, ulp

from kivyfn.three.collision import (
    CapsuleCollider,
    CollisionWorld3D,
    RaycastHit,
)
from kivyfn.three.collision.sweep import penetration
from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.vector import Vector3

_DOWN = Vector3(0, -1, 0)
_GROUND_Y = sqrt(0.5)


def _blocking(direction, normal):
    # Touching the floor must not hide a wall further along the path.
    x, y, z = direction
    a, b, c = normal
    return x * a + y * b + z * c < -8 * ulp(1.0)


def _support(direction, normal):
    return normal[1] >= _GROUND_Y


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

    def _recover(self, body, filters, epsilon):
        # Requery after each correction. A push out of a wall can reach
        # another cell. Never commit a partial recovery from a tight gap.
        for step in range(self._iterations + 1):
            depth = epsilon
            normal = None
            for other in self.world.overlap(body, **filters):
                pair = penetration(body, other)
                if pair is not None and pair[0] > depth:
                    depth, normal = pair
            if normal is None:
                return True
            if step == self._iterations:
                return False
            body.center += Vector3(*normal) * depth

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
            self.is_grounded = False
            self.contacts = ()
            return Vector3.zero()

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
            body.center = center + normal * error
            remaining = motion - step
            motion = remaining - normal * remaining.dot(normal)

        # Test support at the destination so walking off a ledge takes
        # effect this move. A nearby wall cannot mask a floor underneath.
        tolerance = 32 * ulp(max(collider.radius, *map(abs, body.center)))
        support = cast(
            body, _DOWN, self._skin + tolerance, _support, **filters
        )
        end = body.center
        collider.center = end
        self.is_grounded = support is not None
        self.stuck = False
        self.contacts = tuple(contacts)
        return end - start
