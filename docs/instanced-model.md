# InstancedModel3D

Use a single handle for each copy of a rigid model. All the model's parts
move, hide and disappear together. A group can contain different materials,
such as bark and needles, and a hierarchy of source nodes.

For separate meshes at different viewing sizes, use
[LODGroup3D](level-of-detail.md) with the same instance handles.

## Place a forest

Create the model on Kivy's graphics thread after the window opens. This
example assumes a stage tagged `world` and a local rigid GLB file.

```python
from pathlib import Path

from kivyfn.three import InstancedModel3D
from kivyfn.three.math.vector import Vector3
from kivyfn.three.parsers.glb import GlbParser

tree_blueprint = GlbParser.parse(Path("assets/pine.glb"))
forest = InstancedModel3D(
    name="Forest", blueprint=tree_blueprint, tags={"world"}, pickable=True
)
pine = forest.add_instance(translation=Vector3(5, 0, -2))
pine.rotate_by(45, Vector3(0, 1, 0))
pine.set_scale(Vector3(1, 1.25, 1))
scene.root.add_child(forest)
```

The GLB default scene is used unless you pass `scene=0` or a `GlbScene`
from the blueprint. An `ObjBlueprint` works too and uses all its assets.
The model stores a snapshot of the geometry in model space. Construct a
new model after changing the source hierarchy or mesh data.

Use `forest.instances`, `forest.remove_instance(pine)` or `pine.remove()`.
Hiding a copy with `pine.hide()` preserves its handle for `pine.show()`.
For large sets, `add_instances(translations)` and `set_translations(rows)`
accept numeric arrays shaped `(N, 3)`. When updating, supply one row per
live copy in insertion order, including hidden copies. A removed handle
stays invalid, even if a new copy occupies the same buffer row.

The group and each part use the same collection. Add, remove and move
copies through the model or a handle. Translate or rotate the model to
move the whole forest without changing any per-copy transforms.

## Materials and passes

The renderer bakes the source node transforms once. It walks the selected
scene in order and combines adjacent compatible primitives. Material,
vertex layout, geometry texture, tags, indexing and 16-bit limits can
separate draws. Positions, normals, tangents, UVs and colors are supported.
Source geometry stays unchanged.

- `forest.parts` is the ordered tuple of mesh groups. Each part has its own
  material, tags and render ID and remains attached to the model. A merged
  part takes the first primitive's name. Use `part.set_material(material)`
  to change the whole part across every copy.
- By default the model copies materials and shares texture resources.
  Matching adjacent GLB materials with the same source index can share a
  copy. Differences in standard uniforms or texture bindings prevent this.
  Pass `new_material=False` to keep the original material objects. Only
  identical material objects can then share a draw.
- Constructor tags extend each part's blueprint tags. `forest.tag("shadow")`
  and `forest.untag("shadow")` apply to every part. `forest.set_tags(tags)`
  replaces all part tags. For selective stages, tag individual parts.
- By default the parts share one GPU transform buffer across all stages.
  With [frustum culling](frustum-culling.md), they share one stream per
  view. Each copy uses 48 bytes per stream regardless of the part count.

In a single pass with three visible parts and 1,000 trees,
`forest.visible_instance_count` is 1,000. The renderer reports 3,000
visible mesh instances and estimates three draws. Additional passes such
as shadows repeat the relevant draws. Triangle work still scales with
the visible copies. Set `frustum_culling=True` to skip trees outside each
view. Level of detail stays unchanged.

## Pick one tree

Both `RaycastPicker` and `RenderIdPicker` return the model in `event.target`,
the selected handle in `event.instance` and the hit mesh group in
`event.part`. They keep the original selection through drag and release.
An ID pass uses one render ID per part and refines the selected part with
a CPU ray. Store persistent game IDs separately from scene render IDs.

```python
def collect_tree(model, event):
    if event.target is model and event.instance is not None:
        event.instance.hide()


forest.bind(on_press=collect_tree)
```

For direct queries use `forest.raycast_instance(origin, direction)` for
the nearest distance, world point and handle, or `None` on a miss.
`intersects_ray()` returns the ordinary distance and point pair. Queries
and bounds use the most recent renderer flush. Call `scene.renderer.flush()`
before a query that needs pending changes immediately.

## Limits and failures

Use rigid triangles with invertible node transforms. A selected scene
with skinned meshes, morph targets or animated nodes is rejected. The
copies themselves can still move independently. Prefer opaque or
alpha-tested assets. There is no per-tree transparency sorting. Custom
shaders see baked model-space vertices, so shaders that depend on original
part-local coordinates may need adjustment.

The [mesh shader requirements](instanced-mesh.md) and
[hardware checks](hardware-instancing.md) apply. Construction raises
`GraphicsCapabilityError` on unsupported contexts. A failed part pauses
in its affected stage and reports `on_render_error(model, stage_name, error)`.
Check `forest.render_error` for the first error or inspect each part.
Call `forest.retry_render()` after fixing the issue.
