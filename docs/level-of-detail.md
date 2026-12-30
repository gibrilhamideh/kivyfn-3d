# LODGroup3D

Use one group to display rigid, repeated objects at several levels of
detail (LOD). Give each level the same scale, origin and orientation so a
tree stays rooted when the camera moves. The Playground forest provides
four procedural examples. The last one uses two fixed crossed cards and
a flat turf tile. You can supply any number of levels starting at two.

## Create a group

This example assumes four rigid GLB files, an existing scene and an
(N, 3) array of local tree positions. Create the group on Kivy's graphics
thread after the window opens. It requires the same
[hardware instancing](hardware-instancing.md) as
[InstancedModel3D](instanced-model.md). Unsupported contexts raise
`GraphicsCapabilityError` so the application can choose an alternative.

```python
from pathlib import Path

from kivyfn.three import LOD, LODGroup3D
from kivyfn.three.parsers.glb import GlbParser


def tree_level(height, name):
    return LOD(height, GlbParser.parse(Path("assets") / name))


forest = LODGroup3D(
    levels=[
        tree_level(0.085, "pine.glb"),
        tree_level(0.070, "pine-medium.glb"),
        tree_level(0.055, "pine-low.glb"),
        tree_level(0.0, "pine-cards.glb"),
    ],
    name="Pines",
    tags={"world", "shadow"},
    pickable=True,
    hysteresis=0.08,
    stage_lod_bias={"shadow": 0.5},
    frustum_culling=True,
    cell_size=4,
)
trees = forest.add_instances(tree_positions)
scene.root.add_child(forest)
```

An `LOD` also accepts an OBJ blueprint. For a GLB with multiple scenes,
pass `scene=0` or a scene from the blueprint. For a single mesh use
`LOD.from_mesh(height, geometry, material)`. Each level is baked once
from the geometry you supply. All levels use rigid instancing rules.
There is no automatic mesh reduction, camera-facing rotation or blending
between meshes.

## Tune transitions

- Set `screen_height` to the minimum fraction of viewport height for each
  level. Values must decrease strictly from at most 1 to exactly 0.
  At first sight the finest matching level wins, including at equality.
- The estimate uses the vertical span of the transformed box enclosing
  all levels at its center depth. This accounts for projection, instance
  scale, rotation and parent transforms. It stays stable across mesh swaps.
  The estimate can differ from the visible silhouette.
- By default, an 8% margin on each side of the threshold prevents repeated
  switching. At a threshold of 0.10, a fine tree becomes coarse below
  0.092 and returns to fine at 0.108. Use `hysteresis=0` for exact switches.
- Bias keys are stage names. Each positive multiplier scales the estimate
  before selection. A tree covering 12% of a shadow view with bias 0.5
  selects as if it covered 6%. Unlisted stages use 1. Each stage keeps its
  own history. A point shadow uses the largest world half-extent divided
  by dominant-axis distance to select one level across all six faces.
- [Frustum culling](frustum-culling.md) is optional. It runs first and
  tests each cube face separately. The renderer caches the shared bounds
  and reuses each level's transform stream while its selection is unchanged.
  A camera change alone does not rebuild the spatial index.

## Picking and visibility

A tree keeps its `Instance3D` handle across all levels and passes.
`RaycastPicker` and `RenderIdPicker` test their stage's selected mesh.
The hit returns the group in `target`, the handle in `instance` and the
mesh in `part`. Read `part.lod_level` for its zero-based level. Keep an
ID pass aligned with the camera and bias of the corresponding color pass.
For camera-independent world queries, `forest.raycast_instance()` always
tests the finest level, including offscreen copies. Flush pending edits
before querying.

Use `trees[0].hide()` to hide one tree across every view and query.
`forest.parts` contains all baked mesh parts in level order. Access
`forest.level_parts(1)` to change a particular level's materials or tags.
If a stage has no visible parts at a selected level, it uses the nearest
available level, preferring finer detail in a tie. Hiding or untagging
only part of a level leaves its remaining parts active.

## Check the cost

```python
scene.renderer.flush()
stats = scene.renderer.get_stats("main")
print(stats.lod_instances, stats.lod_triangles)
print(stats.estimated_draw_calls, stats.triangles)
```

`lod_instances` counts whole copies per level once per stage, even when a
tree has several parts or crosses a cube seam. `lod_triangles` includes
all submitted parts and faces. Both tuples combine groups by level index
and exclude objects outside LOD groups. Omitting the stage name sums all
active passes.

`visible_instances` counts mesh copies at the chosen detail.
`culled_instances` counts skipped copies in units of the finest active
level's mesh parts. Manually hidden handles contribute to neither count.
Empty levels issue no instanced draws. Each occupied level adds a draw
per part per active face. Measure the same moving camera with and without
LOD, especially when the original mesh is already cheap to draw.
