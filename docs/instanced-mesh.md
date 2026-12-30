# InstancedMesh3D

Use one scene node for many copies of a rigid mesh. All copies share the
same geometry, material, tags and render ID. Each visible copy has its own
position, rotation and scale relative to the node. For a tree with
multiple materials, see [InstancedModel3D](instanced-model.md).

## Placing and moving copies

Create the mesh on Kivy's graphics thread after the window opens. This
example uses a stage tagged `world` and a cube as a stand-in for a rock.

```python
from kivyfn.three import InstancedMesh3D, Material
from kivyfn.three.math.vector import Vector3
from kivyfn.three.primitives import Cube

rocks = InstancedMesh3D(
    name="Rocks",
    geometry=Cube().geometry,
    material=Material(base_color=[0.38, 0.42, 0.35, 1.0]),
    tags={"world"},
    pickable=True,
)
for x in range(12):
    rocks.add_instance(translation=Vector3(x * 2, 0, 0))
scene.root.add_child(rocks)

first, second = rocks.instances[:2]
first.hide()
second.rotate_by(30, Vector3(0, 1, 0))
second.set_scale(Vector3(1.3, 0.8, 1))
second.translate_by(Vector3(0, 0, 2))
first.remove()
```

An `Instance3D` handle remains valid when other copies are removed or
hidden. Its `id` is unique within the group and is never recycled during
the group's lifetime. Treat it as a runtime ID. Use your own game data
key for saved items. A removed handle rejects further changes.

Use `hide()` and `show()` for temporary visibility changes. The mesh's
`instances` tuple is in insertion order, including hidden copies.
`instance_count` and `visible_instance_count` track membership and local
visibility immediately. Hiding the node hides the entire group and
preserves each copy's visibility. Use `clear_instances()` to remove all.

Transform properties return snapshots. Use `set_translation(Vector3(...))`,
`set_rotation(quaternion)` and `set_scale(Vector3(...))` for absolute edits.
Use nonzero scale on every axis. The group's own transform moves all
copies. With [frustum culling](frustum-culling.md) enabled, a move can
change which rows the renderer uploads for each view.

## Updating many translations

For an animated grid, allocate positions once and update the existing
handles together. Both calls take a real numeric array of shape `(N, 3)`.
The engine copies translations into its own float32 storage.

```python
import numpy as np

positions = np.zeros((10000, 3), dtype=np.float32)
rows, columns = np.divmod(np.arange(10000), 100)
positions[:, 0] = columns * 2
positions[:, 2] = rows * 2
rocks.clear_instances()
handles = rocks.add_instances(positions)


def animate(seconds):
    positions[:, 1] = np.sin(positions[:, 0] * 0.1 + seconds)
    rocks.set_translations(positions)
```

After removing a copy, remove its row from your input array too. Keep
rows for hidden copies. Insertions and removals can require repacking.
The renderer coalesces edits at flush time. By default it shares GPU
buffers across passes and uploads only the span of changed visible rows
when possible.
Each visible row occupies 48 bytes. A gap of several undrawn revisions
requires uploading all visible rows once.

## Picking a single copy

Set `pickable=True` on the group. Both pickers set `event.target` to the
group and `event.instance` to the selected handle. Ordinary objects leave
`event.instance` unset. The ID picker reads one group ID and refines that
group with a CPU ray. A ray tests visible bounding boxes before checking
triangles. The result describes the mesh surface before any custom
vertex displacement or fragment alpha test.

```python
scene.renderer.flush()
hit = rocks.raycast_instance(Vector3(0, 5, 0), Vector3(0, -1, 0))
if hit is not None:
    distance, world_point, rock = hit
    rock.hide()
```

Direct queries use the last flushed transforms and visible rows. Flush
explicitly only when the caller needs a pending edit immediately.
`intersects_ray()` keeps the ordinary distance and point pair.
`get_geometry_bounds()` returns the combined local bounds of visible
copies, or `None` for an empty group. These queries do no simulation.

## Rendering and errors

- The constructor requires [hardware instancing](hardware-instancing.md).
  Catch `GraphicsCapabilityError` around construction to offer a different
  scene on unsupported systems. Ordinary objects and static batches work
  independently. There is no automatic emulation.
- Supply rigid triangles with a flat float32 vertex buffer starting with
  `(b"v_pos", 3, "float")`. Optional indices use uint16. Use separate
  groups or InstancedModel3D for multiple primitives. Keep geometry fixed.
  Skinning and morph targets are unsupported for these copies.
- The stage's vertex shader must use `v_pos` and declare and use
  `uniform mat4 model_mat;`. For normals use `uniform mat4 normal_mat;`.
  The engine adds three vec4 attributes for the affine transform and
  reserves identifiers beginning with `kfn_`. Leave three attribute
  slots available. Ordinary meshes can share this stage. The original
  shader returns when the last instanced mesh leaves.
- A failed stage pauses that mesh. Inspect `mesh.render_error` or bind
  `mesh.bind(on_render_error=handler)`. The handler receives
  `(mesh, stage_name, error)` on a later Kivy clock tick. After correcting
  the shader or restoring graphics support, call `mesh.retry_render()`.
- Prefer opaque or alpha-tested geometry. Instances draw in insertion
  order with no per-copy transparency sorting. Place objects that need
  interleaved ordering in separate draws. Enable `frustum_culling=True`
  at construction to skip copies outside each view.
- After a flush, `scene.renderer.get_stats("main")` counts visible copies
  and estimates one draw per nonempty group per pass. A cubemap draws
  on each nonempty face. Instancing reduces submissions and keeps one
  copy of the geometry. Triangle and pixel work still depend on the scene.
