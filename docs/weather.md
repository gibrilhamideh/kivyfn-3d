# Weather and rain

`Weather` is an immutable combination of rain intensity, mist density and
cloud cover. Each value is independent and runs from 0 to 1. A
`WeatherController` samples these values using your simulation clock.
The application chooses how to light the scene. Weather never replaces
an existing material, sky or environment.

```python
from kivyfn.three import Rain3D, Weather, WeatherController, WindZone

conditions = WeatherController()
wind = WindZone(direction=(1, -0.45), speed=1.42)
rain = Rain3D(terrain, rate=3600, radius=12, seed=453)
scene.root.add_child(rain)
conditions.transition_to(Weather(rain=1, mist=0.6, overcast=1), duration=3)


def update(dt):
    state = conditions.tick(dt)
    rain.tick(dt, state, camera.position, wind)
    # Example for a custom shader that declares these uniforms.
    stage.apply_uniform("mist", state.mist)
    stage.apply_uniform("cloud_cover", state.overcast)
```

Use an existing `Terrain3D` as `terrain` or pass a constant ground Y.
The default is a flat plane at zero. Place the rain node under an
untransformed scene root with a screen stage that uses the same tag.
The default tag is `world`. The Wilderness demo in Playground shows
how to drive fog, the sky, sun shafts and lighting with these samples.

## Playback

- `transition_to(target, duration)` takes seconds. Zero or omitted
  duration switches immediately. A new transition starts at the current
  sample, including mid-fade. The cubic smoothstep eases in and out.
  `current` and `target` expose the two conditions.
- Tick the controller and the rain node once per simulation step. Skip
  both when paused. The rain node owns its two particle clocks. Only
  new drops follow the moving spawn plane above the supplied world
  position. Use one node per independent region of precipitation.
- A direct change from clear to rain begins with an empty volume. For
  steady rain before the first frame, advance only the rain node with
  `rain.tick(1.0, conditions.current, camera.position, wind)`. At zero
  rain intensity, the next tick clears drops, spray and the impact count.
  `rain.clear(reset_seed=True)` restarts a seeded stream.
- The optional `WindZone` supplies horizontal drift. The same velocity
  orients [streaks](particles.md) using a 17 ms exposure. Calm or omitted
  wind makes rain fall vertically. The camera fade is specific to the
  observer position you supply.

## Impacts and shelter

The renderer depth-tests particles against scene geometry. The rain
simulation only queries the ground and an optional cover sampler.
For a simple roof over the middle of a flat scene, use

```python
import numpy as np


def roof(x, z):
    covered = (abs(x) < 3) & (abs(z) < 2)
    return np.where(covered, 4.0, -np.inf)


rain = Rain3D(0.0, cover=roof, seed=21)
```

The sampler receives vectors of world X and Z. Return the blocking
world Y at each point or negative infinity for open sky. A sample at
or below cover removes the drop without ground spray. This represents
shelter as a height field and ignores individual triangles of props.

`Terrain3D.sample_heights(x, z)` broadcasts coordinates and follows the
same triangle split as `sample_height`. Points outside the grid raise by
default. Pass `outside=np.nan` to identify misses. Rain discards those
drops, estimates where the centre crossed the surface and resamples
ground height at that point. It checks at intervals up to 1/30 s.
Very thin shelter can be missed between samples. After a long stall
only the most recent drop and spray lifetimes are simulated.

## Costs and controls

`rate` is drops per second at full rain. `radius` controls the half-width
of the square birth plane in metres, with a radial edge fade. Reduce both
for smaller scenes. The default caps are `max_drops=4096` and
`max_splashes=1024`. Excess births are dropped. Each impact requests
two spray particles. The spray follows a short gravity arc and expires
without a second collision. The `impacts` count measures ground contacts,
including those that find a full spray pool.

Use `rain.drops.particle_count` and `rain.splashes.particle_count` for live
populations. Both emitters use the shared particle pass, normally one
draw each with no shadow draws. Set `instancing=False` to use Kivy mesh
batches. Unsupported hardware falls back automatically. Hiding the node
suppresses drawing. Stop ticking it to suspend simulation as well.

## Surface response

Use [wet surfaces and reflections](wet-surfaces.md) to drive a film
and pooling from the same rain sample. The optional `on_impact` callback
on `Rain3D` supplies actual ground contacts for ripple placement.
