# Wind and plant contact

Use a wind-enabled PBR stage for grass, branches or any mesh with fixed
and flexible parts. The vertex shader moves the flexible vertices after
skinning and instance transforms. One call updates a stage and its
directional shadows, regardless of how many plants it draws.

## Paint the mesh

Set `has_colors=True` and supply `(b"v_color", 4, "float")` in the vertex
format. Give roots a fourth component of 0, tips 1 and stems intermediate
values. Keep weights consistent at shared edges and across levels of
detail. Use `vertex_colors=True` if you also want the RGB tint. Texture
alpha still controls cutouts. Geometry without four color components stays
rigid, even when it shares a material with a moving plant.

## Drive the stage

This example assumes a mounted scene, a camera and a weighted mesh.
The two material properties give the maximum displacements in world
units. Both default to zero.

```python
from kivyfn.three import Material, Object3D, PBRShader, WindZone
from kivyfn.three.math.vector import Vector3

shader = PBRShader(wind=True, vertex_colors=True)
main = scene.create_screen_stage("main", shader, camera=camera, tags={"world"})
leaf = Material(wind_strength=0.10, bend_strength=0.25)
plant = Object3D(mesh, leaf, tags={"world", "shadow_caster"})
scene.root.add_child(plant)

breeze = WindZone(direction=(1, -0.5), strength=0.8, speed=1.2)


def update(seconds, feet):
    center = feet + Vector3(0, 0.4, 0)
    breeze.apply(main, seconds, center=center, radius=0.75)
```

Pass absolute simulation seconds each frame. The zone normalizes the
horizontal (X, Z) direction. Strength ranges from 0 to 1. A speed of
zero freezes the waves. Set strength to zero for contact alone. Pausing
the clock and holding the contact position freezes the pose. Apply the
same inputs to each camera stage that should share the motion.

The optional center is a world-space point. Vertices within the radius
bend outward and down. Pass `trail` as a second point trailing the center
to ease the pressure along a short segment. Omit both points to clear
contact. The stage retains only the latest sample, so the caller controls
recovery and can clear the trail on teleports.

## Rendering limits

Keep material bindings enabled. Wind uses the existing color attribute,
three stage vectors and one material vector. With 128 vertex uniform
vectors the joint budget is 26 with wind enabled and 27 otherwise.
The shader moves positions only. Lighting uses the original surface
normals and tangents after any skinning. Picking and physics still see
the rest geometry. Use modest displacements for close-up detail.

For instanced frustum culling, set the [culling margin](culling-margin.md)
to at least the maximum sum of both displacements across all materials
and detail levels. The example above needs 0.35 world units. Include any
increases you plan to make at runtime.
