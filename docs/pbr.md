# Metallic-roughness lighting

Choose `PBRShader` on a screen stage for opaque or masked objects with
one directional light. Existing stages keep their shaders. The example
below assumes a live Kivy context and a mounted scene.

```python
from kivyfn.three import Camera, Material, PBRShader
from kivyfn.three.math.vector import Vector3
from kivyfn.three.primitives import Sphere

camera = Camera(fov=40)
camera.set_look_at(Vector3(0, 0.5, 3), Vector3(0, 0, 0))
shader = PBRShader()
stage = scene.create_screen_stage(
    "main", shader, camera=camera, tags={"world"}
)
stage.apply_uniform("light_direction", [0.35, -0.8, -0.5])
stage.apply_uniform("light_color", [1.0, 0.9, 0.8])
stage.apply_uniform("light_intensity", 3.0)
stage.apply_uniform("ambient_color", [0.12, 0.14, 0.16])
stage.apply_uniform("sky_specular", [0.7, 0.8, 0.9])

brass = Material(
    base_color=[0.95, 0.55, 0.19, 1], metallic_factor=1, roughness_factor=0.4
)
ball = Sphere(material=brass, tags={"world", "shadow_caster"})
scene.root.add_child(ball)
```

Change `brass.roughness_factor` at runtime to broaden the highlight. The
shader uses GGX, height-correlated Smith visibility and Schlick Fresnel.
Roughness is clamped to 0.1–1 after multiplying the texture and factor.
Metallicity ranges from 0 for a dielectric to 1 for bare metal. Both
factors must be nonzero for their corresponding texture channels to show.

## Texture inputs

The existing `Material` properties accept optional `Texture2D` objects.
Supply linear RGB factors. The shader decodes the two color textures,
lights in linear space and encodes the clamped output to sRGB once.

| Property | Meaning |
| --- | --- |
| `base_color_texture` | sRGB multiplied by linear `base_color.rgb`, linear alpha for masks |
| `normal_texture` | Linear tangent-space XYZ remapped from [0, 1] to [-1, 1] |
| `emissive_texture` | sRGB multiplied by linear `emissive_factor` |
| `metallic_roughness_texture` | Linear roughness in green, metal in blue |
| `occlusion_texture` | Linear red channel attenuates ambient light |

For an ORM map, assign the same texture object to both
`occlusion_texture` and `metallic_roughness_texture`. Use a metallic
factor of 1 to let the blue channel control metal content. The default
factor is 0. Set an emissive factor for emissive textures as well.

Meshes need positions and normals. Textured meshes need `v_uv`. A valid
`v_tangent` with handedness in W and `has_tangents=True` enables normal
mapping. Without tangents the shader falls back to the geometric normal.
The same shader works with `InstancedMesh3D` when hardware instancing is
available. Alpha blending, loose maps and HDR output are outside the
scope of this shader.

## Skeletal meshes

Choose a uniform palette size per stage. The default `max_joints=0` keeps
the rigid shader. For a scene with several animated characters, use the
largest joint count in a single skin. Meshes can reuse the same shader
while moving independently. See [mixing bone poses](skeleton-pose.md) for
an example of blending local transforms.

```python
shader = PBRShader(max_joints=model.skin.joint_count)
main = scene.create_screen_stage("main", shader, camera=camera, tags={"world"})
for mesh in model.skinned_meshes:
    mesh.tag("world")
    mesh.tag("shadow_caster")
scene.root.add_child(model)
```

This example assumes an existing `SkinnedModel3D` with attached
`SkinnedMesh3D` children. Each mesh uses four floating-point
`v_joints` indices into its own skin and four nonnegative `v_weights`.
All indices must be valid, including unused slots. The vertex shader
normalizes the weights and preserves the input vertex if all are zero.
It transforms normals by the inverse transpose of the blended linear
transform and corrects tangent handedness on mirrored poses. An enabled
directional shadow map uses the same pose, including on shadow-only meshes.
Bounds, picking and collision shapes remain independent of GPU deformation.

Each joint requires four vertex uniform vectors. The shader reserves 20
additional vectors for transforms and flags. A device with 128 vectors
can use up to 27 joints per mesh, or 26 with wind. Stage setup raises
`GraphicsCapabilityError` if the requested capacity exceeds this budget.
A malformed mesh or a palette larger than the configured capacity raises
`ValueError` when the renderer first binds that palette.

A skinned stage needs six vertex attributes, seven with vertex colors
or wind. Enabling both uses the same seven slots.
Sharing the stage with rigid instanced draws requires three more slots.
Check `caps.supports_instancing` and compare `caps.max_vertex_attribs`
with `shader.vertex_attributes + 3` before choosing instancing. Ordinary
meshes can still use the skinned stage on an eight-slot device.

## Foliage and cutouts

Enable [wind and contact](wind.md) with `PBRShader(wind=True)` to
animate flexible parts of a plant in the camera and shadow passes.
This uses the fourth vertex color component as the bend weight.

For a leaf, supply an RGBA texture with transparent gaps. The same
material can be shared by the levels of an instanced LOD group.

```python
leaf = Material(
    base_color=[1, 1, 1, 1],
    base_color_texture=leaf_texture,
    alpha_mode="mask",
    alpha_cutoff=0.5,
    double_sided=True,
    backlight_factor=1.0,
)
```

The default `alpha_mode="opaque"` ignores alpha. In mask mode,
`pbrBaseColor()` discards fragments when `base_color[3]` times the
texture alpha falls below `alpha_cutoff`. Equality survives. Missing
textures contribute 1. Each surviving fragment writes solid color and
depth. A custom PBR fragment should call `pbrBaseColor()` before lighting.

`double_sided=True` draws both faces and flips the shaded normal on
the reverse side. The engine restores the host's face culling state
after each such draw. The default leaves the host's culling unchanged.
A positive `backlight_factor` adds diffuse light through a thin surface,
modulated by direct light visibility. It defaults to zero.

The GLB importer reads `MASK`, `alphaCutoff` and `doubleSided`.
The cutoff defaults to 0.5. Imported `BLEND` materials keep the existing
opaque behavior. Only the PBR and directional shadow shaders implement
the cutout test automatically.

## Vertex colors and custom lighting

Use `PBRShader(vertex_colors=True)` to vary the color of a shared material.
Set `has_colors=True` on each tinted geometry and provide a `v_color`
attribute with three or four floats per vertex. Linear RGB multiplies the
base color and decoded albedo texture. It ignores vertex alpha. Plain
meshes get a white multiplier, so both kinds can share the same stage.
The default shader ignores vertex colors and saves one attribute slot.

To customize the final lighting, append one GLSL `main` to
`fragment_library` in a subclass. The library supplies the uniforms,
varyings, texture decoding, shadows and environment lighting. This example
adds distance haze before encoding the result to sRGB.

```python
class HazeShader(PBRShader):
    @property
    def fragment_source(self):
        main = """
        void main() {
            vec3 color = pbrLighting(pbrBaseColor(), surfaceNormal(),
                                     pbrFactors(), pbrVisibility());
            float d = distance(camera_position, world);
            float mist = smoothstep(8.0, 60.0, d);
            color = mix(color + pbrEmission(), vec3(0.45, 0.55, 0.6), mist);
            gl_FragColor = vec4(toSRGB(color), 1.0);
        }
        """
        return self.fragment_library + main


shader = HazeShader(vertex_colors=True)
```

`pbrFactors()` returns roughness and metallic in that order.
`pbrVisibility()` returns the direct light fraction, or 1 without shadows.
`pbrLighting()` returns linear reflected light. Add emission separately.

## Lighting and shadow maps

The direction follows light rays toward the surface. Use a finite nonzero
vector. Ambient diffuse and an optional sky reflection remain visible in
shadow. By default the sky is a horizon gradient controlled by `sky_specular`
and defaults to black. Attach an environment map for image-based lighting.

See [directional shadows](directional-shadows.md) for optional setup.
Pass the same light direction to the shader and shadow map. To rotate
the sun while keeping the shadow texture and compiled program, use

```python
direction = Vector3(-0.7, -0.6, 0.2)
stage.apply_uniform("light_direction", list(direction))
shadows.set_direction(direction)
```

The PBR stage reserves material units 1–5. Unit 0 belongs to Kivy.
Directional shadows use another free unit. Handle `GraphicsCapabilityError`
when requesting optional shadows. Custom shaders can declare a
`texture_slots` dictionary mapping supported material texture names to
distinct positive units before stage creation. The default `None` keeps
the existing layout. Set `use_textures=False` on the PBR stage to use only
material factors. Close shadows and release any textures you own when the
scene is removed.

## Image-based lighting

Use an `EnvironmentMap` to light opaque objects from a 2:1 panorama.
The normal samples diffuse irradiance and the reflection vector samples
a roughness-dependent specular reflection. The result replaces the
`ambient_color` and `sky_specular` inputs until you remove the map. The
directional light, shadows, emission and material textures keep working.
Occlusion attenuates the indirect light. The panorama stays fixed in the
world and does not capture moving geometry or draw a background.

```python
from kivy.logger import Logger
from kivyfn.three import EnvironmentMap, GraphicsCapabilityError

forest = EnvironmentMap.from_source("forest.jpg", resolution=256)
try:
    stage.set_environment(forest)
except GraphicsCapabilityError as error:
    Logger.warning(f"Lighting: {error}")
else:
    stage.environment_intensity = 0.85
    stage.environment_rotation = 35
```

Create the map once during loading and reuse it across stages. Baking uses
NumPy and Pillow on the CPU. Attach it on the graphics thread. Each stage
owns its texture. Changing the angle or intensity updates one uniform.
Replacing an active map uploads a texture without recompiling the shader.
Enabling and disabling the feature can relink the program. Use
`stage.set_environment(None)` to restore the previous lighting and release
the texture. Removing the stage also releases it.

### Inputs and orientation

- `EnvironmentMap.from_source(path)` uses the existing image loader to
  decode a standard sRGB image such as a JPEG or PNG.
- `EnvironmentMap(panorama)` accepts an H × W × 3 or H × W × 4 NumPy array.
  Supply sRGB bytes as `uint8` or linear radiance as floating-point values
  from 0 to 65504. Alpha is ignored. Values above 1 can contribute to
  highlights before the final display conversion. The framebuffer remains
  standard dynamic range.
- Put +Y at the top, +Z in the center and +X at three quarters of the
  width. Rotation is in degrees. At +90°, the +Z direction samples +X.
  The angle only rotates the panorama. Set the sun separately.
- `size` reports the input width and height. The `resolution` argument
  controls the sharp reflection width. Choose 32, 64, 128, 256 (default)
  or 512. Use lower resolutions when memory or preparation time matters.

### Cost and compatibility

The shader reads one RGBA8 atlas containing a sharp panorama, five
prefiltered levels and a split-sum BRDF lookup. The roughest level also
provides cosine-weighted diffuse lighting. Linear color is square-root
encoded relative to the peak for storage. Very bright sources can reduce
dark detail. Avoid including a bright sun twice in the map and direct light.

The default atlas is 260 × 328 pixels, about 333 KiB each for the CPU copy
and the uploaded texture before driver overhead. It uses four texture
samples per shaded fragment, one additional texture unit and no extra draw
pass. Five material units, one shadow map, one environment and Kivy unit 0
fit in eight units. Explicitly bound textures may occupy those units.

A missing unit, a texture limit or an upload failure raises
`GraphicsCapabilityError` during setup. The previous lighting remains
active. On a context reload the stage reuploads its baked copy. If this
fails it restores the analytic sky and logs a warning. Inspect
`stage.environment` to see whether the map is still attached.

## Baked diffuse light probes (7J.3)

Use an `IrradianceVolume` to add local color reflected from nearby
surfaces. A moving character, skinned mesh or instanced object samples
the grid at its current world position. One volume can be active per PBR
screen stage. The engine starts with this feature disabled.

This example treats a sunlit orange floor tile as a diffuse reflector.
For many tiles, supply one row per tile and its area in world units
squared. Use linear RGB and sample outgoing radiance when baking.

```python
from math import pi

from kivyfn.three import GraphicsCapabilityError, IrradianceVolume

albedo = (0.6, 0.22, 0.08)
incident = 2.0
bounce = [channel * incident / pi for channel in albedo]
volume = IrradianceVolume.bake(
    positions=[(0, 0, 0)],
    normals=[(0, 1, 0)],
    radiance=[bounce],
    areas=[4.0],
    minimum=(-4, 0, -4),
    maximum=(4, 4, 4),
    resolution=(9, 5, 9),
)
try:
    stage.set_irradiance(volume)
except GraphicsCapabilityError as error:
    print(error)
```

Compute incident irradiance from the light color, power, incidence
cosine and source visibility. A patch with area A at distance r
contributes its outgoing radiance times the two positive facing cosines
and A / (A + πr²). Coincident samples contribute zero. This bounded
approximation models one diffuse bounce. It assumes clear paths from
patches to probes. Walls can leak light. For enclosed spaces, supply
visibility-aware data from an external bake.

### Import a grid

`IrradianceVolume(values, minimum=lo, maximum=hi)` accepts linear RGB
irradiance divided by π in the range 0 to 65504. The NumPy array shape
is `(ny, nz, nx, 6, 3)`. Each probe stores light for six receiver normals
in the order +X, −X, +Y, −Y, +Z, −Z. Bounds and `volume.resolution` use
XYZ order. Both endpoints are included, with at least two probes per
axis and up to 1,048,576 overall. Omit light already represented by the
environment map or analytic sky to avoid counting it twice.

### Runtime and limits

- Bake once during loading. Work scales with patch count times probe
  count. NumPy processes bounded chunks. Only the packed data and grid
  metadata stay in the volume. No graphics context is needed to bake.
- Attach on the graphics thread. Adjust `stage.irradiance_intensity`
  with a finite nonnegative multiplier. The default is 1. A zero
  multiplier retains the shader and texture. `stage.set_irradiance(None)`
  removes both the sampling code and the texture binding. Enabling or
  disabling relinks the shader. Replacing an active volume only uploads
  a new atlas and updates uniforms.
- One RGBA8 texture stores six tiles across and Y slices stacked
  vertically. Its size is (6 × nx) by (ny × nz), or 24 bytes per probe
  for each CPU and GPU copy before driver overhead. All RGB values share
  a peak scale. A very bright patch can reduce precision elsewhere.
- Six bilinear samples interpolate between adjacent Y slices and three
  signed faces weighted by the squared components of the mapped normal.
  The effect fades to zero over one grid cell outside the bounds.
  Material occlusion attenuates the bounce. Fully metallic surfaces
  receive no diffuse contribution. Direct light, emission, reflection
  captures and shadow passes retain their existing paths.
- The stage needs one free fragment sampler and an atlas that fits the
  device. Attach higher-priority lighting first. A failed allocation or
  shader link raises `GraphicsCapabilityError` and retains the previous
  lighting. Context restoration reuploads the CPU copy. If that fails,
  the stage drops the volume and logs a warning. Inspect
  `stage.irradiance` for the active volume.
