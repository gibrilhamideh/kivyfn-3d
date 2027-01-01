"""Settle connected groups together and watch for changes in support."""

from __future__ import annotations

from kivyfn.three.math.vector import Vector3


def support_state(world, body):
    """Track edits to the shared collision index without owning its statics."""
    state = []
    for part in body.colliders:
        state.append((part.enabled, part.is_trigger, part.layer))
        if not part.enabled or part.is_trigger:
            continue
        hits = world.collisions.overlap(
            part, layer_mask=body.layer_mask, include_triggers=False
        )
        for hit in hits:
            if hit not in world._owners:
                state.append((hit, hit._center))
    return tuple(state)


def _groups(neighbors):
    seen = set()
    for root in neighbors:
        if root in seen:
            continue
        group = [root]
        seen.add(root)
        for body in group:
            for other in neighbors[body]:
                if other not in seen:
                    seen.add(other)
                    group.append(other)
        yield tuple(group)


def settle(world, contacts):
    """Count quiet fixed ticks, independent of solver passes and substeps."""
    neighbors = {}
    supported = set()
    for joint in world._joints:
        a, b = joint.body_a, joint.body_b
        if a.sleeping:
            continue
        if b is None:
            supported.add(a)
        else:
            neighbors.setdefault(a, []).append(b)
            neighbors.setdefault(b, []).append(a)
    for hit in contacts:
        a = world._owners[hit.collider]
        b = world._owners.get(hit.other)
        if b is not None:
            neighbors.setdefault(a, []).append(b)
            neighbors.setdefault(b, []).append(a)
        elif hit.normal.dot(world._gravity) < 0:
            supported.add(a)

    for body in world._order:
        if body.sleeping:
            continue
        if (
            not body.allow_sleep
            or body._velocity.length_sq > world._linear_limit_sq
            or body.angular_velocity.length_sq > world._angular_limit_sq
        ):
            body._quiet_ticks = 0
        else:
            body._quiet_ticks += 1
            neighbors.setdefault(body, [])

    for group in _groups(neighbors):
        if world._gravity.length_sq and supported.isdisjoint(group):
            for body in group:
                body._quiet_ticks = 0
            continue
        if any(body._quiet_ticks < world._sleep_ticks for body in group):
            continue
        for body in group:
            body._velocity = Vector3.zero()
            body._momentum = Vector3.zero()
            body._island = group
            body._support = support_state(world, body)
