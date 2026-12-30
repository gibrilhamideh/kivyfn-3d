# Frustum culling for rigid instances

For a forest or a large field of rocks, enable culling on the group when
you create it. The default is off. Each view then draws only the copies
whose bounds may intersect its viewing volume.

```python
from kivyfn.three import InstancedMesh3D, InstancedModel3D

trees = InstancedModel3D(
    tree_blueprint, tags={"world", "shadow"}, frustum_culling=True, cell_size=4
)
rocks = InstancedMesh3D(
    rock_geometry, rock_material, tags={"world"}, frustum_culling=True
)
trees.add_instances(tree_positions)
rocks.add_instances(rock_positions)
scene.root.add_child(trees)
scene.root.add_child(rocks)
```

The example assumes a rigid blueprint, mesh data and two arrays with one
local translation per row. Both classes still require
[hardware instancing](hardware-instancing.md). The constructor settings
are available as read-only properties on the group and its mesh parts.

## What stays visible

The renderer tests each transformed box against all six clipping planes.
A box touching a plane stays in the draw. A model uses a box enclosing
all its baked parts, so a visible crown keeps the tree even when the
trunk is outside the view. Large coordinates can increase the rounding
margin. Keep your world near the origin for the best precision.

Each camera, shadow map and picking stage has its own selection. A tree
behind the camera can still cast a shadow. A point light tests each cube
face independently. A tree along a seam can appear on two faces.

Culling preserves insertion order, handles, manual visibility, picking and
group bounds. An offscreen tree still participates in CPU ray queries.
Use `handle.hide()` to hide a tree across all views and exclude it from
queries. Use `handle.remove()` to retire its handle.

This test assumes the stage's standard projection, view and model matrices
and fixed mesh bounds. Leave it off for custom shaders that move vertices
outside those bounds, such as strong wind deformation. Objects hidden
behind other objects can still be submitted. Ordinary meshes, skinned
objects and static batches keep their existing behavior.

## Choosing a cell size

Start with `frustum_culling=True` alone. This uses a vectorized test of
the committed rows. For large, mostly stationary groups, try a positive
finite `cell_size` in group-local units. For example, four units works
well as a starting point for trees spaced roughly one unit apart. Each
cell encloses its members' full boxes even if they cross cell boundaries.
The renderer accepts or rejects whole cells where possible and tests
individual copies along the edges. Cells add no draw calls.

The renderer shares the spatial index across views. Moving a camera or
the group reuses the index. Editing the copies rebuilds it on demand.
Each view caches its selection and shares one transform stream across
parts. Each submitted row uses 48 bytes of GPU transform storage. More
views and cube faces can require additional buffers. An unchanged view
and group reuse their prior selection without another upload.

For small groups, frequently edited copies or a camera that sees almost
everything, culling may cost more CPU time than it saves in drawing.
Compare the same camera path and frame count with culling off and on.
The Playground forest benchmark supports both fixed and orbiting views.

## Reading the counters

```python
scene.renderer.flush()
stats = scene.renderer.get_stats("main")
print(stats.visible_instances, stats.culled_instances, stats.triangles)
```

Use the stage's name or omit it for all active stages. The counters use
committed instance data and current view matrices. Reading them can
compute a pending selection. It does not draw or read back pixels.

- `trees.visible_instance_count` counts manually enabled trees.
- `visible_instances` counts submitted mesh copies per stage.
- `culled_instances` counts enabled mesh copies rejected by that stage.
  Hidden groups, manually hidden copies and failed draws are excluded.
- `estimated_draw_calls` excludes empty draws. `triangles` counts submitted
  triangles. Both account for every cubemap face, while a mesh copy counts
  once in the stage if any face sees it.

If a three-part grove has 100 enabled trees and only 20 pass the test,
a single camera with all parts attached reports 60 visible mesh instances,
240 culled mesh instances and three draws.
