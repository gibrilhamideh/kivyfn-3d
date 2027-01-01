# Directional shadows

Use a directional shadow map to light a local area around a moving
object. A screen stage can own one map. The extra pass and its texture
are allocated only when you create the map.

## Receiving shadows

Pass a world position from the vertex shader to the fragment shader.
On OpenGL ES, use matching precision for the varying in both shaders.
Use high precision where available. Place the pragma once at global
scope in the fragment shader, after the precision declarations.

```glsl
#pragma kivyfn directional_shadow

float sunlight(vec3 worldPosition, float baked) {
#ifdef KIVYFN_DIRECTIONAL_SHADOW
    vec2 shadow = directionalShadow(worldPosition);
    return mix(baked, 1.0 - 0.45 * shadow.x, shadow.y);
#else
    return baked;
#endif
}
```

The first component is shadow coverage after a weighted 3 × 3 depth
comparison. The second is the map weight. It fades from one to zero
over the outer fifth of the radius. Pass 1.0 for fully lit ground
without baked shade. Apply the result to direct sunlight and keep
ambient and emissive contributions separate.

## Casting shadows

With a live GL context, tag the objects that cast shadows. Keep their
existing display tags. Here `main` is the screen stage using the shader
above. The direction points from the light toward the ground.

```python
from kivyfn.three import DirectionalShadowMap, GraphicsCapabilityError
from kivyfn.three.math.vector import Vector3

tree.tag("shadow_caster")
try:
    shadows = DirectionalShadowMap(
        scene,
        main,
        direction=Vector3(0.25, -0.62, 0.71),
        center=player.world_position,
        name="sun",
        resolution=2048,
        distance=18.0,
        bias=1.5,
    )
except GraphicsCapabilityError as error:
    print(error.reason)
```

Call `main.shadow_map.set_center(player.world_position)` after movement
when `main.shadow_map` is present. The light view snaps to whole texels.
Call `main.shadow_map.close()` to release the map. Removing either stage
also releases it. A context reload attempts to rebuild the target. If
allocation fails, the screen returns to the original shader and
`main.shadow_map` becomes `None`. Invalid options and missing shader
markers raise `ValueError`.

The default caster tag is `shadow_caster`. Use `caster_tags` to choose
another set. The caster uses `v_pos` geometry and model transforms,
including rigid animated parts, static batches and instanced meshes.
Instanced culling and LOD use the light view independently of the camera.
A receiver using `PBRShader(max_joints=N)` with a positive joint count
enables [skeletal deformation](pbr.md#skeletal-meshes) in the caster.
Tag the skinned meshes that should cast shadows. Removing their screen
tag while retaining the caster tag keeps their animated shadows visible
in a first-person view. Custom vertex displacement remains outside the
caster's scope. The pass operates independently of FXAA.

For `Material(alpha_mode="mask")`, the caster uses the same cutoff and
base color alpha as the PBR shader. If the receiver uses the base color
texture, the caster also samples its alpha with `v_uv`. Opaque casters
skip that texture binding. Stages with materials disabled cast solid
shadows. Camera-specific effects such as hiding nearby twigs belong in
the receiver shader so they leave the sun's view unchanged.

## Tuning

The default resolution is 1024 and the default radius is 20 world units.
Texel width is `2 * distance / resolution`. Bias defaults to 1.5 texels.
Too little bias produces self-shadow artifacts. Too much separates the
shadow from the object. A 2048 map uses about 24 MiB for RGBA8 color and
16-bit depth before driver overhead. Compare the main stage and
`scene.renderer.get_stats(shadows.stage.name)` to measure the extra draws.
