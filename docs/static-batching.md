# StaticBatch3D

Use a static batch for stationary props that can share a draw. For
example, these stones use one material and share a stage tagged `world`.

```python
from kivyfn.three import Material, StaticBatch3D
from kivyfn.three.math.vector import Vector3
from kivyfn.three.primitives import Cube

stone = Material(base_color=[0.38, 0.42, 0.35, 1.0])
wall = StaticBatch3D(name="Stone wall")
for x in range(12):
    block = Cube(material=stone, tags={"world"}, pickable=True)
    block.set_translation(Vector3(x, 0, 0))
    wall.add_child(block)
scene.root.add_child(wall)
```

The renderer builds the mesh on its next flush. Each block keeps its
name, transform, collider, tags and render ID. An ID pass draws each
object individually. Use `scene.renderer.get_stats("main")` after the
flush to compare source counts and draw estimates for a stage named
`main`. A single draw can represent all 12 visible blocks.

## Choosing a batch

- Place rigid, opaque meshes directly under the batch. Reuse the same
  `Material` object. Different geometries can share a draw if their
  formats, flags and geometry texture agree.
- Batching keeps the stage's existing draw order. A material change,
  an unrelated draw or a custom instruction separates runs. The renderer
  splits runs before they exceed 65,535 vertices or 65,535 indices.
- Indexed triangles support float32 positions, normals, tangents, UVs and
  colors with uint16 indices. Skinned meshes, morph targets, active morph
  weights, custom attributes, and material or vertex alpha below one
  keep separate draws.
- Use `StaticBatch3D(stages={"main", "depth"})` to select stages by name.
  The default includes all eligible stages. Merging changes object space
  to batch space. Exclude passes that depend on each object's origin or
  model matrix, such as object-local wind or displacement shaders.
  Keep blended objects outside the batch when transparency comes from
  a texture or custom shader. The engine does not inspect texture pixels
  or infer shader behavior.
- Use `cell_size=16` to split runs at 16-unit grid boundaries in batch
  space. The transformed local origin determines the cell on each axis.
  Keep objects from each cell together in draw order. Cell boundaries
  limit mesh size and do not enable culling.

## Editing the scene

Moving or rotating the whole wall updates its draw transform and keeps
the baked vertex data. Changing the shared tint also keeps the mesh.
Changing a child's local transform, visibility, stage membership or
material can rebuild the affected batch. Several edits in the same
frame are processed together. Keep moving characters, loot that changes
frequently, and animated foliage outside static batches.

After editing source vertex or index buffers in place, call
`wall.rebuild()` once. At the next flush the renderer recomputes source
bounds, refreshes picking draws, and updates other objects sharing those
geometries in the same scene. Request a rebuild in each affected scene.
If code needs immediate results before the next frame, call
`scene.renderer.flush()` after making the changes.

Static batching trades extra mesh memory and initial build time for
fewer draw calls. It uses ordinary Kivy meshes and works on GLES 2.0.
The Playground static benchmark excludes setup from frame timings.
