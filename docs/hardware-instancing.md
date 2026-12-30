# Hardware instancing

Check support on Kivy's main graphics thread after the window exists.
For example, a graphics settings screen can use the current snapshot.

```python
from kivyfn.three import get_graphics_capabilities

caps = get_graphics_capabilities()
print(caps.backend, caps.version)
if caps.supports_instancing:
    print(caps.instancing_path, caps.max_vertex_attribs)
else:
    print(caps.reason)
```

When a scene requires hardware instancing, check it before registering
the stage or attaching its canvas. The application can translate a message
using the feature name and record the technical reason for diagnostics.

```python
from kivyfn.three import GraphicsCapabilityError, get_graphics_capabilities


def can_open_scene(show_message):
    try:
        get_graphics_capabilities().require_instancing()
    except GraphicsCapabilityError as error:
        show_message(error.feature, error.backend, error.reason)
        return False
    return True
```

The exception also carries the capability snapshot as `error.capabilities`.
Ordinary objects and `StaticBatch3D` never request instancing. The engine
does not silently emulate it. An application can choose different
content or explicitly batch compatible stationary objects.

## What the check covers

The bridge uses the current Kivy SDL2 window. It checks for a current
native context, the GL version or complete extension family, callable
entry points and at least two vertex attributes. It never creates a new
window or GL context. Detection allocates no GL objects. The result
describes the bridge. An individual shader may need more attributes or
other features. A diagnostic draw can verify the driver on a given device.

| Reported path | Context accepted by the bridge |
| --- | --- |
| `desktop` | Desktop OpenGL 3.3 or newer |
| `es3` | OpenGL ES 3.0 or newer |
| `es2/EXT+OES` | ES 2.0 + EXT_instanced_arrays + OES_vertex_array_object |
| `es2/ANGLE+OES` | ES 2 + ANGLE_instanced_arrays + OES_vertex_array_object |

The bridge resolves functions through the SDL2 library already in use by
Kivy. A missing resolver, library symbol or required feature produces
`supports_instancing=False`. If the context could not be queried, the
version may be empty. The attribute limit is zero when no path was selected.

Query again after a Kivy context reload. The bridge invalidates old
function pointers and vertex arrays even if the platform reuses the same
context handle. The internal draw code uses a private vertex array for
attribute formats, divisors and the index buffer. It restores the previous
vertex array, array buffer and program on leaving the draw scope. No
framebuffer, viewport, texture or depth state changes are needed.

## Running the diagnostic

From the engine directory with the Playground environment installed, run

```sh
PYTHONPATH=src KIVY_NO_ARGS=1 \
uv run --no-sync --project ../kivyfn-playground \
python -B tests/instancing_smoke.py
```

The test alternates indexed and array draws of 144 instances for 60
frames. It checks framebuffer pixels, the Kivy meshes surrounding the
draw, bindings and GL errors. It exits with 0 for success, 2 when the
feature is unavailable but ordinary rendering works, and 1 on failure.
The readbacks are for correctness. This test does not measure frame rate.

The public API currently covers detection and explicit requirements.
The low-level draw bridge is internal. A scene-level `InstancedMesh3D`
will use it in a later phase.
