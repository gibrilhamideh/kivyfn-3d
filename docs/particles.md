# Billboard particles

One `ParticleEffect` describes an effect. Multiple `ParticleEmitter3D`
nodes can share it. Each emitter owns a bounded NumPy pool, transform,
random generator and playback state. Use a screen stage with a matching
tag. By default, emitters use the `world` tag.

```python
from kivyfn.three import ParticleEffect, ParticleEmitter3D, WindZone

dust = ParticleEffect(
    rate=80,
    lifetime=(3.0, 6.0),
    speed=(0.1, 0.4),
    direction=(0, 1, 0),
    spread=45,
    gravity=(0, -0.02, 0),
    wind_influence=0.7,
    size=(0.015, 0.04),
    rotation=(0, 360),
    color=(1.0, 0.92, 0.75, 0.6),
    blend_mode="alpha",
)
dust.opacity_over_lifetime = [(0, 0), (0.2, 1), (0.8, 1), (1, 0)]

emitter = ParticleEmitter3D(
    dust,
    max_particles=1000,
    shape="box",
    dimensions=(12, 5, 12),
    simulation_space="world",
    seed=17,
)
scene.root.add_child(emitter)
emitter.play()
wind = WindZone(direction=(1, -0.45), speed=1.42)


def update(dt):
    emitter.tick(dt, wind)
```

Call `update` from your simulation loop once per time step. The renderer
can draw the same simulation from multiple cameras without advancing it.
A fixed step and a fixed seed make a run reproducible.

## Playback and motion

- `play()` starts or resumes emission in particles per second. Rates
  accumulate fractional births. Birth times are staggered within a tick.
- `emit(100)` requests an immediate burst and returns the number that fit.
  This works before playback starts. Excess births are dropped.
- `emit_at(points)` emits one particle per row of an N × 3 array of world
  positions until capacity is full. This requires world-space simulation.
  The emitter transform still sets the launch orientation and scale.
- `discard(mask)` removes rows selected by one boolean per live particle.
  The return value is the number removed. Compaction can reorder the rows.
  Use this after sampling terrain, as in [Rain3D](weather.md).
- `pause()` freezes time and automatic births. `stop()` stops new births
  and lets existing particles finish as you keep calling `tick`.
- `clear()` removes all live particles and resets the emission accumulator
  while preserving playback state. Pass `reset_seed=True` to rewind an
  explicitly seeded stream. `particle_count` reports the live population.
- Use `shape="point"`, `"box"` or `"sphere"`. The latter two use full
  XYZ dimensions about the origin. Different sphere dimensions make an
  ellipsoid. Direction is a nonzero local vector. Spread is the cone
  half-angle in degrees, from 0 to 180.
- Lifetime (seconds), initial speed (m/s), billboard diameter (m) and
  rotation (degrees) accept a scalar or a low/high pair. The emitter
  samples these at birth. Shared effect edits affect all its emitters.
- In `world` space, new particles inherit the current world transform,
  including its scale on initial velocity. Existing particles stay
  behind as the emitter moves. In `local` space, the particles move with
  their parent. Diameter always uses world units. Gravity is acceleration
  in the selected space. Optional wind adds world XZ drift in m/s, using
  normalized direction × strength × speed × wind influence.
- Lifetime curves use increasing normalized ages from 0 to 1 and linear
  interpolation. The first and last values extend to the endpoints.
  `opacity_over_lifetime`, `size_over_lifetime`, `color_over_lifetime` and
  `speed_over_lifetime` multiply opacity, diameter, RGB(A) and launch
  speed. Speed integrates over the elapsed lifetime. Wind and gravity
  are independent. `rotation_over_lifetime` adds degrees.

## Drawing and resource lifetime

Particles face the current camera and draw after opaque geometry, before
post-processing. Depth testing stays on, depth writes stay off. Supply a
straight-alpha engine `Texture2D` or leave `texture=None` for a soft disc.
The caller owns supplied textures, including replacement on context
reload. Particle drawing uses its own shader. Picking, shadow and
offscreen texture stages exclude these emitters.

Set `effect.streak = (0.03, -0.19, 0.0)` for an elongated particle.
This vector adds length in world metres, centered on each particle.
For constant-velocity rain, use velocity in m/s times exposure in
seconds. Size controls the width and adds half a width at each end.
The streak faces each camera around its long axis, projects its ends
at their respective depths and appears as a billboard when seen end-on.
An active streak overrides particle rotation and applies to every
particle sharing the effect. Set it to `(0, 0, 0)` to resume ordinary
billboards. Streaks change drawing and culling only.

Alpha particles sort back to front inside each emitter. The renderer
orders alpha emitters by the depth of their bounds centers. Interleaved
clouds can therefore show ordering artifacts. Additive particles draw last.
The base emitter provides no automatic collision, shadow casting or
depth-based softening. A hidden emitter can still simulate if you tick it.

Instancing uses one quad draw per visible emitter. Unsupported contexts
use indexed Kivy meshes of up to 10,922 quads per draw. Set
`instancing=False` to exercise this path. Set `frustum_culling=False` to
skip the conservative whole-emitter bounds test. There are no per-particle
scene nodes. CPU simulation and camera sorting still cost time.

`emitter.render_data()` borrows live float32 rows of world XYZ, diameter,
angle in radians and RGBA. Copy before retaining or editing. The same
storage can change at the next update. `emitter.buffer_bytes` counts the
fixed simulation and output arrays. `stage.particle_stats` reports submitted
quads, culled particles, draw count, whether all draws used instancing,
CPU drawing workspace, directly managed GPU buffers and any draw error.
A submitted quad contributes one instance and two triangles to
`scene.renderer.get_stats()`. These are submission counts before rasterization.

Remove the emitter from its parent and allow the renderer to flush. The
last removal releases stage-owned particle buffers and reload observers.
Removing the stage also releases its resources. Drop unused emitter
references to free the simulation arrays.
