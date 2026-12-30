# Collision queries in world space

Create one `CollisionWorld3D` for the objects that can interact. The world
is a CPU spatial index that you own. It has no render stages, global
registry or automatic scene traversal. A tree can block a query even when
it is behind the camera. Changing its mesh detail never changes its trunk.

## A tree, a pickup and a player

```python
from kivyfn.three import (
    CapsuleCollider,
    CollisionWorld3D,
    SphereCollider,
)
from kivyfn.three.math.vector import Vector3

world = CollisionWorld3D(cell_size=2)
tree = CapsuleCollider(Vector3(0, 2, -3), 0.3, 4, owner="pine")
world.add(tree)
loot = SphereCollider(
    Vector3(0, 0.5, -1), 0.2, layer=1, is_trigger=True, owner="rope"
)
world.add(loot)

player = world.add(CapsuleCollider(Vector3(0, 0.9, 0), 0.35, 1.8))
nearby = world.overlap_sphere(player.center, 1.5, layer_mask=1 << 1)
assert [item.owner for item in nearby] == ["rope"]

forward = Vector3(0, 0, -1)
hit = world.raycast(
    player.center, forward, 5, ignore=player, include_triggers=False
)
assert hit.collider is tree
print(hit.distance, hit.point, hit.normal)

player.center = Vector3(0, 0.9, -1)
assert world.overlap(player) == (loot,)
world.remove(loot)
assert not world.overlap(player)
```

Use the optional `owner` to retain a game object, node, instance handle or
stable item ID. The application decides when to collect an item or change
inventory. A trigger is a query filter. It emits no events on its own.

## Shape conventions

All positions and lengths are in world units. Use positive dimensions.

| Primitive | Dimensions |
| --- | --- |
| `BoxCollider(center, size)` | Axis-aligned, full lengths in a `Vector3` |
| `SphereCollider(center, radius)` | Radius from the center |
| `CapsuleCollider(center, radius, height)` | Y axis, height includes caps |

A capsule as tall as its diameter is a sphere. Shorter capsules are
invalid. The center and box size are copied from your vectors. Assign a
new `collider.center` to move it immediately. Editing the vector returned
by the getter has no effect. Dimensions are fixed for the shape's lifetime.

A collider belongs to at most one world. `add` returns the same collider.
Use `remove` to unregister one or `clear` to release the whole set. Moving,
hiding or deleting a render object does not modify its gameplay collider.
Update the center from your simulation and remove the collider when the
owner leaves the world. You can temporarily set `collider.enabled = False`.

## Queries

- `overlap_box(center, size)`, `overlap_sphere(center, radius)` and
  `overlap_capsule(center, radius, height)` return matching colliders as a
  tuple in registration order. Touching counts. Each shape appears once.
- `overlap(collider)` reuses a shape as the query volume and skips itself.
  The query shape can be unregistered. Its own flags do not filter targets.
- `raycast(origin, direction, max_distance)` takes a nonzero direction and
  normalizes it. The distance limit is inclusive and defaults to infinity.
  The nearest `RaycastHit` has `collider`, `point`, `distance` and `normal`.
  Exact ties use registration order. A miss returns `None`. Starting inside
  or on a surface gives distance zero and a normal opposite the ray.
- All queries accept `layer_mask=-1`, `include_triggers=True` and
  `ignore=None` as keyword arguments. Each collider has a layer index
  from 0 through 31, default 0. Use `(1 << 2) | (1 << 5)` for layers 2 and 5.
  Pass one collider to `ignore`. Disabled targets are always skipped.

These tests sample the current positions. They do not sweep a moving
character, resolve penetration, apply forces or guarantee that fast motion
cannot pass through a thin wall. Keep using the existing mesh picker for
triangle-level rendering queries.

## Choosing a cell size

Start near the spacing of nearby obstacles. A sparse grid stores a shape
in every cell its bounds touch. Small cells use more entries. Large cells
increase the number of candidates tested. After a query, inspect
`world.last_candidate_count` for the distinct candidates before filtering
and compare it with `len(world)`.

Large shapes such as a single terrain floor can span too many cells.
Those shapes are always considered. Huge queries and very long rays can
fall back to a scan of all registered colliders to bound grid traversal.
Set a finite interaction distance when you only need nearby objects.

Run `uv run playground benchmarks collision` in KivyFN Playground to compare
a seeded forest route against exhaustive checks. Index construction and
query times are reported separately.
