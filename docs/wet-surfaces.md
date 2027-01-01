# Wet surfaces and reflections

Use `PBRShader(wet_surfaces=True)` for a stage that responds to rain.
The default shader omits the extra functions, uniforms and sampler. The
opt-in shader starts dry. It adjusts diffuse color and roughness during
shading, leaving shared material instances and imported maps unchanged.

## Surface state

This example extends the [weather example](weather.md) with a level,
water-retaining floor. Use the opt-in shader when creating `stage`.
The existing `rain` node continues to simulate drops and spray.

```python
from kivyfn.three import RippleField, WetSurface

water = WetSurface(wet_time=4, fill_time=9, dry_time=18, drain_time=12)
rings = RippleField(capacity=8, lifetime=0.65)


def impact(points):
    if water.puddles:
        rings.add(points, camera.position)


rain.on_impact = impact


def update(dt):
    state = conditions.tick(dt)
    water.tick(dt, state.rain)
    rings.tick(dt)
    rain.tick(dt, state, camera.position, wind)
    water.apply(stage, rings, pooling=1)
```

Tick each clock once per simulation step. Stop all four during a pause.
At constant full rain, the film reaches 1 after four seconds. Pools
then fill for nine more seconds. From saturation in clear weather,
pools drain over 12 seconds while the film dries over 18 seconds.
Partial rain mixes wetting and drying rates. Use
`water.set_levels(wetness, puddles)` to restore two levels in [0, 1].

The default `pooling=0` leaves only a film. Larger values allow pools on
nearly horizontal surfaces. In a custom fragment shader using
`PBRShader.fragment_library`, call `wetMaterial(base, rm, exposure)`
before lighting and `wetReflection(color, pool, normal)` in linear space
before emission and display conversion. Compute `pool` with
`wetCoverage(retention)` from a normalized mask. Set exposure to zero
and skip pooling on sheltered objects. Wilderness uses the alpha
channel of the light map for terrain retention.

`Rain3D.on_impact` receives an N × 3 array of world XYZ ground contacts
for each substep with hits. It runs independently of spray capacity.
Set it to `None` to disconnect. On patchy ground, filter the points
against the same retention field before offering them to the rings.
The field favors hits near the supplied XZ position and keeps each
ring fixed at its actual contact. The PBR path accepts up to eight
slots. `rings.impacts` counts all offered hits, including those omitted
from display. Use `rings.clear()` on a reset or teleport.

## Optional local reflections

For an environment or sky reflection, the wet shader needs no extra
pass. Set the screen stage environment or its ambient and sky colors.
For a projected local reflection, also enable `planar_reflections=True`
on that shader. Give selected objects the `reflection` tag in addition
to their regular tags. Keep the water receiver out of the capture.

```python
from kivyfn.three import GraphicsCapabilityError, PlanarReflection

try:
    mirror = PlanarReflection(scene, stage, resolution=512, height=0.0)
except GraphicsCapabilityError:
    mirror = None
```

Create the pass on the graphics thread after configuring other textures
and lights. Allocate it when pools appear. If setup fails, continue with
the environment or sky and avoid retrying every frame. After moving the
camera or updating wind and lighting, call `mirror.update(height)` while
`mirror` and `mirror.stage` are available. A failed graphics context
reload disables the pass. Call `mirror.close()` when pools drain or the
scene closes. This also restores the receiver to its cheaper path.

One square color and depth target, a free texture unit and a separate
draw pass are required per active mirror. Select a smaller resolution
or fewer tags to reduce work. The mirror clips below a single world Y
plane, uses simplified lighting and supports alpha masks and wind.
It fades to the distant reflection at the edges and on uneven ground.
Pooling changes shading only. It adds no fluid volume or collision.
