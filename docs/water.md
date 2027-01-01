# Water surfaces and swimming

A `WaterBody` stores signed bed depth in metres and a horizontal current
in metres per second. The first array index increases along +Z and the
second along +X. Use a common water level for connected lakes and rivers.
Positive depth is wet. Preserve negative depths on the shore so the
waterline can cross between samples.

## Add water to a screen stage

The example assumes a screen stage and an existing terrain covering the
specified grid-aligned bounds. Draw the terrain and other opaque objects
with depth testing enabled. Keep the surface out of the opaque mesh list.

```python
from kivyfn.three import FXAA, WaterBody, WaterSurface
from kivyfn.three.math.vector import Vector3

body = WaterBody.from_terrain(
    terrain, level=0, bounds=(0, 0, 20, 30), flow=lambda x, z: (0, 0.4)
)
surface = WaterSurface(body, quality="high", waves=0.065, foam=1.0)
stage.set_post_processing(surface, FXAA())


def update(dt, splash=None):
    surface.state.tick(dt)
    if splash is not None:
        x, z = splash
        if body.sample(x, z) is not None:
            surface.state.ripples.impulse(Vector3(x, body.level, z))
```

Supply an optional `mask(x, z)` when other hollows must remain dry.
Mask and flow callbacks receive NumPy coordinates. The field is a
snapshot. Bake a replacement if terrain heights or flow change.
`body.sample(x, z)` interpolates along the terrain triangle diagonal.
It returns a `WaterSample` with level, depth and flow, or `None` on land
and outside the field. Rendering interpolates a compact RGBA8 texture,
so edges can differ slightly between rendering and collision.

## Rain on open water

Sample rain against the surface elevation over the water and against
the terrain elsewhere. After filtering the contacts by water body,
pass each batch of world XYZ positions and the camera position to
`surface.state.rain.add(points, eye)`. The eye must be a `Vector3`.
The usual `surface.state.tick(dt)` ages the rings. Call
`surface.state.rain.clear()` on reset or teleport.

Each accepted contact sends an expanding crest across the water, changing
the normal and catching light. A 32 × 32 m grid follows the camera and
keeps one active contact per square metre for 0.58 s. Rings stay anchored
in world coordinates and fade by 15 m. `rain.impacts` counts all submitted
contacts, while `rain.active_count` counts occupied cells. The eight wake
slots remain available for strokes and larger splashes during a storm.

The surface pass samples up to four nearby cells per fragment. It uses
a fifth texture unit for the 4 KiB grid, skipping rain rings if that
unit is unavailable. A dry frame skips the upload and the rain samples.

## Rendering and compatibility

Install one surface per screen stage, after SSAO and TAA and before
motion blur, depth of field, Bloom and FXAA. The surface intersects
camera rays with a level plane and perturbs that intersection with waves.
It reads the opaque depth buffer. Subsequent filters still see the
original opaque depths. Refraction can only use visible scene pixels.

- Low uses fewer waves and omits refraction and caustics. Medium, High
  and Ultra add progressively finer detail. `waves`, `foam`, `absorption`
  and `refraction` are independent controls.
- Tick `surface.state` once per simulation frame. Reuse this state when
  changing tiers. Its `sun` points toward the light and `overcast` spans
  zero to one. It keeps up to eight live ripple impulses.
- Sky reflections work without another stage. For local geometry, assign
  a live `PlanarReflection` for this stage to `surface.state.reflection`.
  Use the same plane height. Update the mirror with the camera, clear the
  reference and close the mirror when finished.
- The pass needs GL 3 or GLES 3, sampled depth, four texture units and
  a supported field texture size. Catch `GraphicsCapabilityError` during
  setup. A failed resize can also remove depth effects. Wilderness uses
  `body.surface_grid()` as a fallback with a double-sided material.
  It returns XYZ vertices and flat uint32 indices. Split large meshes
  before converting to 16-bit indices. Use stride 1 for narrow streams.
- Underwater color depends on camera position, view distance and depth.
  There is no fluid solver or displacement of collision by visual waves.

## Connect a character

Keep one `SwimmingController` per player. At each fixed physics step,
sample at the feet. Pass a world-space input vector and a signed vertical
axis in the range −1 to 1. Call `swimmer.reset()` after a teleport.

```python
from kivyfn.three import SwimmingController

swimmer = SwimmingController()


def step(dt, feet, direction, lift, fast):
    water = body.sample(feet.x, feet.z)
    delta = swimmer.update(
        dt, feet.y, water, direction, vertical=lift, running=fast
    )
    if swimmer.swimming:
        return controller.move(delta)
    return walk_on_land(dt, direction, fast, swimmer.wade_scale)
```

Here `controller` handles collision and `walk_on_land` applies your
usual gravity, gait and jump logic with the speed multiplier. Stop foot
IK when swimming. For a basic stroke, construct `SwimPose` in the rest
pose with direct three-bone chains for the available arms and legs.
Pass an optional rest-space basis and head index. Its
`sample(phase, swimmer.effort, diving=swimmer.diving)` returns a reused
local pose. Blend it into your actor and pitch the root for forward
motion. The Wilderness example handles joint discovery outside the engine.
