# Terrain from a heightmap

Use one `Terrain3D` to generate geometry, place scenery and register a
collision surface. You can use any of those features independently. For
example, the following code builds a ramp and drops a capsule onto it.

```python
from kivyfn.three import (
    CapsuleCollider,
    CharacterController3D,
    CollisionWorld3D,
    Material,
    Object3D,
    Terrain3D,
    TerrainCollider,
)
from kivyfn.three.math.vector import Vector3

terrain = Terrain3D(
    [[0, 0, 0], [0, 0, 0], [1, 1, 1]],
    cell_size=2,
    origin=Vector3(-2, 0, -2),
)
ground = Object3D(terrain.geometry(), Material(), tags={"world"})
world = CollisionWorld3D()
world.add(TerrainCollider(terrain))

body = world.add(CapsuleCollider(Vector3(0, 3, 1), 0.34, 1.8))
player = CharacterController3D(
    world, body, slope_limit=45, step_offset=0.24, ground_snap_distance=0.1
)
player.move(Vector3(0, -5, 0))
assert player.is_grounded
assert terrain.sample_height(0, 1) == 0.5
```

Add `ground` to your scene root with an identity transform. Use a stage
whose tags include `world`. The terrain already includes its origin.
Changing a render transform or editing a mesh never moves the collider.

## Coordinates and mesh size

- Supply a finite two-dimensional array of Y offsets in world units,
  with at least two rows and columns. Increasing row indices move along
  +Z and columns along +X. Sample `heights[j, i]` sits at
  `origin + Vector3(i * cell_size, heights[j, i], j * cell_size)`.
- `cell_size` is the horizontal spacing along both axes. It defaults to 1.
  The default origin is zero. The grid spans `columns - 1` cells by
  `rows - 1` cells. Its spacing is independent of the collision world grid.
- The terrain owns a read-only snapshot. To change the shape or location,
  build a new terrain and replace its geometry and collider together.
- `sample_height(x, z)` uses the triangle beneath the point. The cell
  diagonal joins its +X and +Z corners. `sample_normal(x, z)` returns the
  upward geometric face normal. On the diagonal, the triangle containing
  the cell's minimum X/Z corner wins. Both queries include the outer edges
  and raise `ValueError` outside the map.
- `geometry()` generates a single indexed mesh with smooth lighting normals
  and UVs covering the entire map. Above 10,922 cells, use `geometries()`
  to stay within the 65,535 index budget per mesh. Tiled geometry shares
  positions, normals and UVs at borders. One collider still covers all tiles.

```python
material = Material()
for tile in terrain.geometries():
    scene.root.add_child(Object3D(tile, material, tags={"world"}))
```

## Collision and motion

`TerrainCollider(terrain)` is a stationary, two-sided surface with an open
perimeter. Space below the surface is empty. Add walls if the player
should stay within the map. A heightmap represents one height per (X, Z).
Use separate objects and colliders for bridges, overhangs or caves.

A terrain is a target for box, capsule and sphere overlaps, rays, sphere
casts and upright capsule casts. Use a primitive as the moving or query
shape. The same layer, trigger and owner options apply as for other
[world colliders](collision-world.md). A large terrain occupies one
registration. For sweeps, the narrow phase clips the path to the grid
and considers cells in the swept strip before testing faces, edges and
vertices. Movement and camera tests are independent of rendering.

To spawn a capsule on a hill, start above the surface and sweep down as
in the example. Simply placing the bottom at the sampled center height
can leave the rounded foot intersecting the uphill side. The simulation
owns gravity and jumping. Keep displacements small relative to the grid
spacing to follow bends smoothly. A walkable slope can be followed down
by enabling `ground_snap_distance`. Set this to cover the expected drop
per tick while keeping larger ledges free for falls.
