# Skinned GLB characters

Load the blueprint on the graphics thread after Kivy creates a context.
Instantiate it for each actor. Each instance gets an independent pose and
animation controller. Textures are shared across actors.

```python
from kivyfn.three.parsers.glb import GlbParser

asset = GlbParser.parse(path, embedded_only=True, reload_textures=True)
actor = asset.instantiate(instance_name="Traveler")
scene.root.add_child(actor.root)
```

Set the PBR shader's `max_joints` to cover the largest skin in the
stage. Count joints per skin, including in the shadow shader. The device
must support the required attributes and vertex uniforms. Use a smaller
rig on devices that lack capacity. The controller and gameplay code can
move a parent node independently of the imported skeleton.

- `embedded_only=True` requires one buffer and embedded resources. This
  avoids following file references beside a downloaded actor. Only load
  assets you trust. Default imports retain support for external resources.
- `reload_textures=True` retains encoded image data for Kivy context reload.
  It costs memory proportional to the encoded textures. The default is off.
- After detaching all instances and flushing the renderer, call
  `asset.release_textures()` on the graphics thread. This removes reload
  observers and releases the shared GL names. Parse again before reuse.

## Geometry

The importer splits large triangle lists into local 16-bit index buffers.
All corners, UVs, colors, weights and morph deltas follow the same remap.
One source primitive can therefore produce many draws. Do not assume a
single rendered mesh per node. Other oversized primitive modes raise an
error. Export as triangles when targeting large scenes.

Skinning uses up to four influences per vertex. The strongest four are
normalized when more are supplied. Missing triangle normals use flat
shading. Normal maps on the first UV set can use generated tangents.
Author normals and tangents when matching a specific offline bake matters.

## Poses

The animation controller binds joints and regular scene nodes, including
rigid accessories. Imported clips support LINEAR, STEP and CUBICSPLINE.
Duplicate names receive numeric suffixes such as `Walk.001`.

For direct `SkeletonPose` writes, apply all poses, then call
`actor.sync_attachments()` once before the render flush. A rigid attachment
shared across skins follows the first bound skeleton. Keep those poses
consistent. Importing a clip does not retarget it to a different skeleton.

The optional Wilderness actor in KivyFN Playground exercises this path
with controller-driven movement, two cameras, PBR lighting and shadows.
