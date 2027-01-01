# Screen-stage post-processing

Enable fast approximate anti-aliasing on one screen stage after you
create it. The effect sees that stage's 3D output. Kivy overlays, text,
other stages and the window's global settings stay independent.

```python
from kivyfn.three import FXAA, GraphicsCapabilityError

stage = scene.create_screen_stage("main", shader, camera=camera)
try:
    stage.set_post_processing(FXAA())
except GraphicsCapabilityError as error:
    print(error.reason)
```

Use `stage.set_post_processing()` to return to direct rendering. Read
`stage.post_processing` for the active tuple in execution order. Passing
the same effects again keeps the allocated targets. Stages start with
no effects and allocate no post-processing buffers until requested.
Texture and cube stages reject this API with `TypeError`.

## Screen-space ambient occlusion (7J.2)

An SSAO pass adds contact shading around nearby surfaces. Put it first
on a depth-tested screen stage. Enable it explicitly and keep the
existing filters if the driver cannot provide a sampleable depth buffer.

```python
from kivyfn.three import FXAA, SSAO, GraphicsCapabilityError

stage.set_post_processing(FXAA())
try:
    stage.set_post_processing(SSAO(quality="high"), FXAA())
except GraphicsCapabilityError as error:
    print(error.reason)
```

Use `stage.set_post_processing(SSAO())` for occlusion alone. Pass
`FXAA()` alone to turn off occlusion and retain anti-aliasing.
A second SSAO effect or a color pass before SSAO raises `ValueError`.
The immutable effect can be shared between stages.

| Parameter | Default | Meaning |
|---|---:|---|
| `radius` | 0.65 | Positive range in scene units. A surface farther away than this contributes nothing. |
| `intensity` | 1.25 | Nonnegative strength. Zero preserves the captured color. |
| `bias` | 0.035 | Cosine threshold in [0, 1). Increase it to suppress self-shading at grazing angles. |
| `quality` | `"high"` | Selects a fixed sample count and whether to filter occlusion. |

### Choosing a quality level

| Quality | Occlusion samples | Extra passes | Depth-aware filtering |
|---|---:|---:|---|
| `low` | 8 | 1 | No |
| `medium` | 12 | 1 | No |
| `high` | 16 | 2 | Yes |
| `ultra` | 24 | 2 | Yes |

Read `effect.samples` and `effect.passes` to inspect the chosen cost.
The existing positional radius, intensity and bias arguments still work.
An unqualified `SSAO()` now uses two passes. Choose `"medium"` to keep
a single pass with fewer taps, or `"low"` for the smallest sample budget.

The effect reconstructs positions from perspective or orthographic
depth and estimates a surface normal from nearby pixels. Each pair of
opposite samples tests for geometry above that surface. More samples
fall near the contact. Occlusion fades across large depth gaps and
when the radius becomes too small to resolve. This reduces dark bands
from foreground foliage. It can weaken some genuine occlusion, too.

High and Ultra alternate two perpendicular sample patterns across
neighboring pixels. They store occlusion and the depth continuity
toward the left and bottom neighbors in a temporary mask. A 3 × 3
filter combines connected samples and rejects contributions across
sharp depth edges. It filters only the mask, leaving color detail
intact. Projection changes take effect on the next draw.

The pass attenuates the final scene RGB by at most 55% and preserves
alpha. Direct lighting, emissive surfaces and blended particles can
therefore be darkened too. Only visible depth-writing geometry can act
as an occluder. Thin foliage, very small features and screen edges can
show discontinuities as the camera moves. The effect assumes standard
OpenGL depth with far clear at 1 and the supplied projection matrix.
It does not simulate indirect light or use temporal history.

### Cost and fallback

- Each pass adds one full-resolution quad. The sample counts above
  exclude the center and four normal taps. The scene renders once.
  The 24-bit depth texture replaces the ordinary depth attachment.
  FXAA after SSAO needs the second full-resolution color buffer.
- High and Ultra also reuse one full-resolution RGBA8 mask, about
  7.9 MiB at 1080p or 31.6 MiB at 4K before driver overhead. The
  filter reads up to nine mask texels and one scene color per pixel.
  Low and Medium allocate no mask. All tiers use the same two sampler
  slots and need no motion vectors or previous frames.
- The effect requests OpenGL 3.0 or GLES 3.0 and a complete sampleable
  depth target. A rejected shader or framebuffer raises
  `GraphicsCapabilityError`. The previous effect chain stays active.
  Ordinary FXAA still works on GL 2 and GLES 2.
- Replacing the chain or deleting its stage releases the depth texture.
  Replacing it mid-draw defers cleanup to the end of that draw. After
  context loss the next draw requests a fresh texture. If a resize
  fails, the stage retries the remaining color filters without SSAO,
  then falls back to direct rendering if necessary.
- Run `uv run playground benchmarks ssao --ssao-quality high --profile`
  in kivyfn-playground. Compare with `--ssao-quality low` while keeping
  the overall preset, camera and resolution fixed.

## Bloom (7K.1)

Bloom spreads the color of bright pixels into their surroundings. The
filter sees the stage's display-range color after its materials have been
shaded. It leaves Kivy overlays and other stages alone. It starts off.

```python
from kivyfn.three import FXAA, Bloom, GraphicsCapabilityError

stage.set_post_processing(FXAA())
effect = Bloom(intensity=0.8, threshold=0.8, radius=1.0, quality="high")
try:
    stage.set_post_processing(effect, FXAA())
except GraphicsCapabilityError as error:
    print(error.reason)
```

Supply at most one Bloom effect. With ambient occlusion, put SSAO first
and use `stage.set_post_processing(SSAO(), effect, FXAA())`. The image
supplied to Bloom includes all preceding filters. FXAA then smooths
the result. To remove Bloom, pass only the other effects. Reusing an
equal chain keeps its programs and targets.

| Setting | Default | Range and effect |
|---|---:|---|
| `intensity` | 0.8 | 0–4. Scales the glow. Zero preserves the input and still runs the passes. |
| `threshold` | 0.8 | 0–1. Lower values include dimmer surfaces. One suppresses all highlights. |
| `radius` | 1.0 | 0.25–3. Larger values give more weight to broader scales and widen the final filter. |
| `quality` | high | Sets the number of scales. More levels extend the outer halo. |

The first pass takes four samples per half-resolution pixel. Each
sample uses 65% peak channel and 35% display-space luma to retain the
color of saturated lights. A smooth transition from the threshold to
0.12 above it reduces flicker when a highlight crosses the cutoff.
Subsequent passes halve the dimensions, rounding up to at least one
pixel. A tent filter combines each coarse result with the finer image.
The last pass blends this glow into the captured color while preserving
premultiplied alpha. Empty pixels stay transparent.

| Quality | `effect.levels` | `effect.passes` | Pyramid memory at 1080p |
|---|---:|---:|---:|
| low | 2 | 4 | 4.45 MiB |
| medium | 3 | 6 | 5.07 MiB |
| high | 4 | 8 | 5.22 MiB |
| ultra | 5 | 10 | 5.26 MiB |

These estimates count the reduced RGBA8 color buffers before driver
overhead. Only the composite is full resolution. Each pass adds one
draw and two triangles to render statistics. The scene capture and any
second full-size color target used by an effect chain are separate.
Adding Bloom to FXAA alone needs that second color target, another
7.91 MiB at 1920 × 1080.

Bloom uses two texture units and standard GLSL color sampling. It needs
no sampleable depth or floating-point target. A failed setup leaves the
previous chain intact. On failure to allocate the pyramid at a new size,
the stage retries the other filters and can fall back to direct rendering.

This is a screen-space effect. Highlights that have already clipped lose
their original energy, while equally bright non-emissive objects can also
glow. The filter cannot illuminate other surfaces, use hidden light
sources or distinguish objects at different depths. Its reach is in
screen pixels and changes relative to the scene as resolution changes.

## Depth of field, motion blur and temporal AA (7K.2–7K.4)

Enable any subset on a depth-tested screen stage. Use a standard
`projection_mat` and `view_mat` in the geometry shader. The camera,
stage, viewport, FXAA choice and shared effect descriptions stay
independent. Attach SSAO first if used. Put TAA first or immediately
after SSAO so it accumulates the sharp image. Each new effect may
appear once. The following example keeps FXAA if setup fails.

```python
from kivyfn.three import (
    FXAA,
    TAA,
    Bloom,
    DepthOfField,
    GraphicsCapabilityError,
    MotionBlur,
    post_process_passes,
)

stage.set_post_processing(FXAA())
dof = DepthOfField(focus_distance=5.0, focus_range=2.0, radius=6.0)
try:
    stage.set_post_processing(TAA(), MotionBlur(), dof, Bloom())
except GraphicsCapabilityError as error:
    print(error.reason)

draws = post_process_passes(stage.post_processing)
```

All three default to High. Each uses the same 24-bit scene depth
texture as SSAO. These effects require GL 3 or GLES 3 with a complete
depth attachment. Temporal effects use three fragment samplers. Color
filters including FXAA and Bloom remain available on supported GL 2
paths. A failed resize attempts to retain unaffected effects.

| Quality | Depth of field taps plus center | Motion blur taps including center | TAA jitter phases |
|---|---:|---:|---:|
| low | 8 | 5 | 4 |
| medium | 12 | 7 | 8 |
| high | 16 | 11 | 12 |
| ultra | 24 | 15 | 16 |

### Depth of field

The sharp band is centered at positive `focus_distance` (5 by default)
with half-width `focus_range` (2 by default, minimum 0), measured along
the view axis in scene units. The maximum blur `radius` is 6 pixels
by default, range 0–32. Both sides of the band use a disk gather
with depth rejection. A zero radius preserves the input. This
single-layer approximation cannot reveal hidden background detail.

Use `stage.set_focus_distance(3.5)` to move focus without reallocating
targets or invalidating TAA. The override applies to the active chain.
Use `stage.set_focus_distance(None)` to restore the effect value. A
center ray from the camera gives an axial focus distance. For other
rays, project the hit offset onto the camera's forward direction.

### Motion and history

Motion blur uses `strength` (0–2, default 0.5) as a fraction of the
last rendered displacement, with half-length capped by `max_radius`
(0–64 pixels, default 24). Zero in either setting preserves the input.
Depth and velocity differences reduce streaks across unrelated layers.
The result depends on displacement per render, including the frame rate.

Motion blur and TAA share one velocity pass. It projects visible depth
through the current and previous camera matrices, excluding jitter.
A local luminance and depth search estimates additional motion from
image changes. High and Ultra extend the search out to four pixels.
The RGBA8 maps encode signed displacement with extra precision near
zero, logarithmic depth, luminance and history validity. The vector
range is 128 pixels per axis. Extreme motion rejects temporal history.
No extra geometry pass or per-bone history is required. This estimate
can miss independently moving objects, especially thin or fast edges,
foliage, transparent particles and repetitive or low-contrast surfaces.

TAA uses centered Halton offsets on the stage projection. It reprojects
the previous color, limits it to the local color neighborhood and
rejects disoccluded and out-of-bounds samples. High and Ultra use
nine samples and a variance limit. `blend` caps the history weight at
0.9 by default, range 0–0.98. Zero also disables jitter. A custom shader
that ignores the stage projection cannot contribute jittered samples.
Check residual softening, shimmer and ghosting on your target hardware.

Call `stage.reset_history()` when teleporting, swapping cameras or
making a hard cut. The first frame after a reset uses zero velocity
and an unshifted projection. Resize, chain replacement, depth recreation,
projection-mode changes, clip plane changes and large camera jumps
also invalidate history. Small changes of FOV keep reprojection active.

### Counting work

Each new filter has one resolve draw. Motion blur and TAA together
need one shared vector draw. TAA adds a presentation copy only if
it ends the chain. Use `post_process_passes(stage.post_processing)`
for the full count. The three new filters together cost four draws.
The renderer includes these draws in stage statistics.

At 1080p the two RGBA8 motion maps require about 15.82 MiB in total.
TAA adds another 15.82 MiB for two color histories. Scene color,
scratch textures, sampled depth, optional SSAO and Bloom targets and
driver allocations are separate. Disabled temporal effects use no
motion or history buffers. No CPU readback occurs during these passes.

## Custom filters

Pass one or more `PostProcessEffect` instances. The stage provides a
full-screen quad, a linear, clamp-to-edge sampler `texture0`, the
normalized UV varying `tex_coord0` and a `vec2 texel_size` containing
the reciprocal width and height in pixels. For example, this warms the
scene slightly before smoothing high-contrast edges.

```python
from kivyfn.three import FXAA, PostProcessEffect

warm = PostProcessEffect("""
#ifdef GL_ES
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
#endif
uniform sampler2D texture0;
varying vec2 tex_coord0;

void main(void) {
    vec4 source = texture2D(texture0, tex_coord0);
    gl_FragColor = source * vec4(1.0, 0.97, 0.90, 1.0);
}
""")
stage.set_post_processing(warm, FXAA())
```

Each filter must write every pixel. Keep output RGB premultiplied by
alpha when processing transparent pixels. The capture uses its own
cleared depth buffer and transparent background. It assumes ordinary
source-alpha blending for scene geometry. The final quad composites
over the previous background and respects the screen viewport and
clipping. A stage that shares depth with an earlier stage or needs
custom additive compositing should use direct rendering.

## Cost and lifecycle

- One FXAA pass adds one draw, two triangles and a full-resolution color
  texture with depth. The renderer includes the extra work in `get_stats`.
  At 3840 × 2160, RGBA8 and a 24/8 depth-stencil buffer use about 63 MiB
  before driver overhead. Color-only chains alternate between two
  textures. Depth of field can use two extra color targets to avoid
  sampling depth on an active draw attachment.
- Without sampled depth, GL 3 and GLES 3 use packed depth/stencil.
  GL 2 and GLES 2
  use Kivy's 16-bit depth buffer. A very small near plane with a distant
  far plane can reveal depth artifacts on that path.
- Effects reuse their full-size and reduced targets across draws.
  Changes to width and height in one layout are handled together on the
  next draw. A setup failure raises `GraphicsCapabilityError` and keeps
  the previous configuration. A resize failure logs a warning. If no
  color filters can be retained, the stage draws directly.
- Use the graphics thread. Changes from a draw callback take effect
  on the next draw. Removing the stage releases its effect references.
- FXAA filters one frame at a time. It can soften fine detail and
  cannot remove all shimmer in moving foliage. Compare both paths on
  target hardware with the Playground FXAA benchmark.

## Lakes and rivers

See [Water surfaces and swimming](water.md) for the field format,
pass order, reflection setup, lower-end fallback and controller example.
