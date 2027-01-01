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

## Optional chunk level of detail

`terrain.subdivided()` returns a new grid with half the cell spacing. The
midpoint of each original diagonal keeps the surface on its two planes.
Subdivision alone adds no relief. To add detail, combine the new heights
with an offset field, then create one new `Terrain3D` for both the meshes
and the collider. Halving the spacing quadruples the cell count.

Use `terrain.chunks()` for explicit control over tile size and draw detail.
The example below builds the meshes once. Call `update_ground(camera.position)`
after moving the camera.

```python
tiles = []
for chunk in terrain.chunks(64, lod_distances=(16, 48), hysteresis=2):
    nodes = []
    for i, mesh in enumerate(chunk.levels):
        node = Object3D(mesh, material, tags={"world"})
        node.visible = i == 0
        scene.root.add_child(node)
        nodes.append(node)
    tiles.append((chunk, nodes))

active = [None] * len(tiles)


def update_ground(eye):
    for i, (chunk, nodes) in enumerate(tiles):
        level = chunk.level_at(eye.x, eye.z, previous=active[i])
        if level != active[i]:
            for j, node in enumerate(nodes):
                node.visible = j == level
            active[i] = level
```

- `chunk_cells` is an integer from 1 to 104 along each axis. Clipped
  edge chunks retain their actual extent. With no distances each
  `TerrainChunk` has just its full mesh.
- Each positive, increasing distance doubles the interior sampling step.
  The example uses steps 1, 2 and 4. The largest step must fit the nominal
  chunk size. The boundary keeps every sample, including its normal and
  global UV, even beside another level. Narrow tiles can save little work.
- Distance is horizontal to the closest point of the chunk rectangle.
  Passing the previous index delays an outward switch by `hysteresis`
  world units. Approaching the tile restores detail at the stated cut.
- Selection is per viewer. Levels remain resident and add memory cost.
  The engine does no automatic streaming. Each active tile costs a draw
  per material pass. Reuse the nodes and measure on your target devices.
- Only level zero follows every collision triangle. Keep the first cut
  beyond the camera offset and interaction range, or explicitly choose
  zero for tiles near other actors. A coarse interior can change visibly
  on rugged terrain. The collider never switches with the camera.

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
