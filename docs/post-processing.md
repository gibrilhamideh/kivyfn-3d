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
  before driver overhead. Longer chains alternate between two color
  textures. Only the first target needs a depth buffer.
- GL 3 and GLES 3 or newer request packed depth/stencil. GL 2 and GLES 2
  use Kivy's 16-bit depth buffer. A very small near plane with a distant
  far plane can reveal depth artifacts on that path.
- Effects run at the stage size and reuse Kivy's managed resources.
  Changes to width and height in one layout are handled together on the
  next draw. A setup failure raises `GraphicsCapabilityError` and keeps
  the previous configuration. A resize failure logs a warning, clears
  the active effects and draws directly. The app can retry later.
- Use the graphics thread. Changes from a draw callback take effect
  on the next draw. Removing the stage releases its effect references.
- FXAA filters one frame at a time. It can soften fine detail and
  cannot remove all shimmer in moving foliage. Compare both paths on
  target hardware with the Playground FXAA benchmark.
