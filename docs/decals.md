# World-space decals

Create the receiving stage with `PBRShader(decals=True)`. The default
shader projects a soft, dark circular mark onto opaque or masked surfaces.
The feature is off by default. No new draw, mesh or sampler is required.

```python
from kivyfn.three import DecalField, PBRShader

shader = PBRShader(decals=True)
marks = DecalField(capacity=16, lifetime=12, fade=4)


def impact(hit):
    marks.add(hit.point, normal=hit.normal, width=0.3, length=0.3)


def update(dt, stage):
    marks.tick(dt)
    marks.apply(stage)
```

Apply one field per stage after advancing it once per simulation tick.
Call `clear()` and apply again when resetting. The oldest mark is evicted
at capacity. Lifetime includes the final smooth fade, in seconds.
Use `fade=0` for abrupt removal. Inspect `active_count` for diagnostics.

Width and length are full world distances. Forward sets the increasing
V direction projected onto the contact plane. Depth extends on each side
of the center. The default normal points up. Marks stay fixed in world
space when objects move. Nearby receivers facing within 60 degrees can
share a mark. Restrict receivers by stage or material in custom shaders.

For custom PBR fragments define `KIVYFN_CUSTOM_DECAL` before
`fragment_library`, implement `float decalMask(vec2 st, float kind)`
and use `decalCoverage(world, normalize(normal))` before lighting.
UV ranges from zero to one. The integer kind (0 to 255) selects a mask.
Overlaps use maximum coverage. The stock shader darkens albedo and
adjusts roughness. Marks do not displace terrain or affect collisions.

The shader uses 64 fragment uniform vectors for projection data plus
bounds, count and time. Budget for the rest of the material too. Keep
decals disabled on constrained hardware. Each covered fragment can
test up to 16 projectors, regardless of the number of draw calls.
