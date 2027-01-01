# Culling animated vertices

A vertex shader can bend foliage into the frame while its rest geometry
lies outside. Set `culling_margin` to the largest distance a vertex can
move in world space. Include all directions and simultaneous effects.
For example, allow 0.35 units for a gust of up to 0.10 units and a brush
of up to 0.25 units.

```python
grass = InstancedMesh3D(
    geometry,
    material,
    frustum_culling=True,
    cell_size=7.0,
    culling_margin=0.35,
)
```

`InstancedMesh3D`, `InstancedModel3D` and `LODGroup3D` accept this option
at construction. The default is zero. A positive margin requires
`frustum_culling=True`. Each camera and shadow view extends its frustum
planes by the same world distance for both cells and individual instances.
Parent and instance scaling leave this distance unchanged.

A larger margin can submit more geometry. Detail selection still measures
the original mesh. Collision bounds and raycasts stay at the rest pose.
