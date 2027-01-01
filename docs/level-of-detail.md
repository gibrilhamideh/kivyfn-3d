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
The group does not reduce meshes or rotate them to face the camera.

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

## Fade between levels

Set `fade_width` when creating an opaque or alpha-tested group. The default
of zero retains the original switching behavior. A value of 0.13 means a
transition extending 13% either side of each threshold, after bias.

```python
trees = LODGroup3D(levels, fade_width=0.13, frustum_culling=True)
trees.add_instances(tree_positions)
scene.root.add_child(trees)
scene.renderer.flush()
print(stage.lod_fade_active)
```

For a threshold of 0.10, only the coarse mesh draws at or below 0.087
and only the fine one at or above 0.113. In between, both draw with
complementary pixel masks. The fine mesh covers half the common pixels
at 0.10. Reversing the camera retraces the same fade. The pattern stays
fixed on screen. Fine grain can be visible where silhouettes differ.
Use matching pivots and similar silhouettes across levels.

Choose a finite width in `[0, 1)`. Close thresholds automatically narrow
the bands to prevent triple draws. A fade replaces hysteresis on eligible
screen stages. Shadow, reflection, render ID and other offscreen passes
retain their own hard selection. If a level is absent, the group uses
ordinary selection with the nearest available substitute.

The screen shader needs one extra vertex attribute and one scalar varying.
The engine wraps standard GLSL main functions and keeps the previous
instancing path if the variant cannot link. `stage.lod_fade_active` reports
the stage capability in use. Only opted-in groups send a signed cutoff,
using 52 bytes per submitted transform instead of 48. No transparency
sorting or extra render pass is required.

## Picking and visibility

A tree keeps its `Instance3D` handle across all levels and passes.
`RaycastPicker` uses the dominant mesh during a screen fade, preferring
the finer mesh at the midpoint. `RenderIdPicker` uses its ID pass selection.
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
print(stats.lod_transitions)
print(stats.estimated_draw_calls, stats.triangles)
```

`lod_instances` counts whole copies per level once per stage, even when a
tree has several parts or crosses a cube seam. `lod_triangles` includes
all submitted parts and faces. Both tuples combine groups by level index
and exclude objects outside LOD groups. Omitting the stage name sums all
active passes. During fades, `lod_instances` counts the dominant level
and `lod_transitions` counts each overlapping model once. Triangles
and estimated draw calls include both submissions. In an occupied
batch, extra triangles can cost GPU time even if draw counts stay flat.

`visible_instances` counts mesh copies at the chosen detail.
`culled_instances` counts skipped copies in units of the finest active
level's mesh parts. Manually hidden handles contribute to neither count.
Empty levels issue no instanced draws. Each occupied level adds a draw
per part per active face. Measure the same moving camera with and without
LOD, especially when the original mesh is already cheap to draw.
