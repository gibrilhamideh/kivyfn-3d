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

For stationary heightmaps, see [Terrain3D and TerrainCollider](terrain.md).
The center and dimensions below apply to the three primitive shapes.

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

## Sweeping a shape

Use `sphere_cast(center, radius, direction, max_distance)` to move a
camera volume or `capsule_cast(center, radius, height, direction,
max_distance)` to test an upright player. Both return the first
`RaycastHit` or `None`. Ray filters, direction normalization, travel
limits and registration order apply. These casts test the entire path
against stationary boxes, spheres, vertical capsules and terrain. No
shape moves during the query. Use the picker for other render meshes.

`distance` measures travel of the center. `point` lies on the target.
When the cast starts touching or inside a target the distance is zero,
even for outward motion. The normal points along a minimum separation
direction for primitives. Inside a primitive core the nearest face wins, with
X, Y, Z breaking ties.

Use the world and player from the first example. A short camera arm
keeps the view in front of the trunk. Start the arm at a clear pivot.

```python
pivot = player.center + Vector3(0, 0.6, 0)
back = Vector3(0, 0, -1)
reach = 4.0
hit = world.sphere_cast(
    pivot, 0.2, back, reach, ignore=player, include_triggers=False
)
arm = reach if hit is None else max(0, hit.distance - 0.02)
camera_position = pivot + back * arm
assert arm < reach
```

## Moving a character

```python
from kivyfn.three import BoxCollider, CharacterController3D

ground = BoxCollider(Vector3(0, -0.5, 0), Vector3(20, 1, 20))
world.add(ground)
controller = CharacterController3D(world, player)
travel = controller.move(Vector3(0, -0.1, -10))
assert controller.is_grounded
assert -2 < travel.z < 0
assert controller.contacts[-1].collider is tree
```

Pass a world displacement each simulation step, usually velocity times
elapsed seconds. The game supplies gravity, jump velocity and input.
`move` updates the capsule center and returns the actual movement including
any initial correction. Synchronize your visual node with the center or
subtract half the capsule height for a character with a pivot at its feet.

The capsule may be unregistered or registered in this world. The controller
ignores itself and triggers, and uses the selected `layer_mask` (all by
default). During a move, it sweeps up to each obstacle, then slides the
remaining motion along the surface. Moving away from a wall is allowed.
`contacts` records blocking hits from the last move in order. Their
distances are relative to each segment. The optional `skin_width` leaves
up to that distance along the approach. It defaults to zero and must be
smaller than the capsule radius.

`is_grounded` checks support at the final position, including the skin
margin, on walkable surfaces. Call
`move(Vector3.zero())` to refresh after a teleport. The controller handles
initial overlaps by pushing out of the deepest contact first. If recovery
fails, `stuck` is true and the position stays unchanged. Recovery and
sliding each take up to `max_iterations` passes (default 6). At the slide
limit the controller drops any remaining motion. The caller handles moving
platforms and forces.

Set the following keywords on construction. All lengths are world units.

| Option | Default | Effect |
| --- | --- | --- |
| `slope_limit` | 45 | Maximum walkable angle in degrees, from 0 to 90 |
| `step_offset` | 0 | Maximum height of a box step, zero disables stepping |
| `ground_snap_distance` | 0 | Extra downward reach, zero disables snapping |

A steep slope blocks uphill walking and still allows downhill sliding.
Vertical walls never count as support. For a low box ledge, the controller
checks overhead clearance, forward travel and landing before stepping up.
Short movements can rest on the rounded contact near the lip. Ground
snapping follows walkable slopes and small drops. Both options require
horizontal travel from support and skip upward jumps and airborne moves.
See the [terrain example](terrain.md) for a complete configuration.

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
query times are reported separately. Add `--sweeps` for a player capsule
and a camera sphere. The benchmark checks the two casts independently of
controller movement and rendering.
