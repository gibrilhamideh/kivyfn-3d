# Quality settings

Use a separate immutable policy for each scene. Creating one requires no
graphics context and changes no global rendering state.

```python
from kivyfn.three import QualitySettings

policy = QualitySettings.preset("medium", shadow_size=2048, decals=False)
capacity = policy.particle_budget(1024)
sizes = policy.shadow_sizes(1536)  # (1024, 512)
```

| Preset | Shadow map edge | LOD bias | Particle scale | FXAA | Planar reflections | Decals |
|---|---:|---:|---:|---|---|---|
| low | 0 | 0.55 | 0.35 | off | off | off |
| medium | 1024 | 0.8 | 0.65 | on | off | on |
| high (default) | 2048 | 1 | 1 | on | on | on |
| ultra | 4096 | 1.35 | 1.5 | on | on | on |

Override shadow_size with 0 (disabled), 512, 1024, 2048 or 4096.
lod_bias and particle_scale accept 0.25 through 2. Set fxaa,
planar_reflections and decals with booleans. Higher LOD bias retains
detail farther away. Scale emission rates and capacities together.
particle_budget preserves zero and rounds positive counts to at least one.

The scene applies these values. For shadows, pass the smaller of the
texture and renderbuffer limits to shadow_sizes. Try the returned edges
in order, handling GraphicsCapabilityError and skipping the shadow pass
if none succeeds. Check capabilities before enabling optional shader
features. Report actual choices separately from requested values.

Wilderness demonstrates startup selection and individual feature switches.
It keeps terrain and collision data independent of visual quality.

## Live detail changes

Assign a finite positive value to LODGroup3D.lod_bias to scale all stage
biases on the next draw, including when the camera is stationary. The
default multiplier is 1. A changed bias resets the selector history for
that stage while retaining instance data and transforms.

```python
settings = QualitySettings.preset("medium")
for group in foliage_groups:
    group.lod_bias = settings.lod_bias
```
