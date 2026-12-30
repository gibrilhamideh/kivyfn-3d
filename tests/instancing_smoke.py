"""Run with python tests/instancing_smoke.py in a KivyFN-3D environment.

Exit codes are 0 for success, 2 for unavailable and 1 for failure.
"""

import json
import os
import sys
from array import array
from contextlib import ExitStack

SIDE = 12
CELL = 16
WIDTH, HEIGHT = CELL * (SIDE + 2), CELL * SIDE
VAO_BINDING = 0x85B5
FRAMES = 60
COUNT = SIDE * SIDE


def check_gl(gl, where):
    error = gl.glGetError()
    if error:
        raise RuntimeError(f"{where} reported GL error {error:#06x}")


def make_program(gl, path, stack):
    path = path.split("/", 1)[0]
    header = {
        "desktop": b"#version 330 core\n",
        "es3": b"#version 300 es\nprecision mediump float;\n",
        "es2": b"#version 100\nprecision mediump float;\n",
    }[path]
    vert = b"""
        in vec2 corner;
        in vec4 item;
        out vec2 tint;
        void main() {
            gl_Position = vec4(corner + item.xy, 0.0, 1.0);
            tint = item.zw;
        }
    """
    frag = b"""
        in vec2 tint;
        out vec4 pixel;
        void main() { pixel = vec4(tint, 0.0, 1.0); }
    """
    if path == "es2":
        vert = vert.replace(b"in ", b"attribute ")
        vert = vert.replace(b"out ", b"varying ")
        frag = frag.replace(b"in ", b"varying ")
        frag = frag.replace(b"out vec4 pixel;", b"")
        frag = frag.replace(b"pixel =", b"gl_FragColor =")
    program = gl.glCreateProgram()
    stack.callback(gl.glDeleteProgram, program)
    sources = ((gl.GL_VERTEX_SHADER, vert), (gl.GL_FRAGMENT_SHADER, frag))
    for kind, src in sources:
        shader = gl.glCreateShader(kind)
        try:
            gl.glShaderSource(shader, header + src)
            gl.glCompileShader(shader)
            if not gl.glGetShaderiv(shader, gl.GL_COMPILE_STATUS):
                raise RuntimeError(gl.glGetShaderInfoLog(shader))
            gl.glAttachShader(program, shader)
        finally:
            gl.glDeleteShader(shader)
    gl.glBindAttribLocation(program, 0, b"corner")
    gl.glBindAttribLocation(program, 1, b"item")
    gl.glLinkProgram(program)
    if not gl.glGetProgramiv(program, gl.GL_LINK_STATUS):
        raise RuntimeError(gl.glGetProgramInfoLog(program))
    return program


def grid(frame):
    data = array("f")
    samples = {}
    for row in range(SIDE):
        for col in range(SIDE):
            x = (col + 1) * CELL + CELL // 2
            y = row * CELL + CELL // 2
            red = (row + col + frame // 2) % 2
            data.extend((2 * x / WIDTH - 1, 2 * y / HEIGHT - 1, red, 1 - red))
            samples[x, y] = (255 * red, 255 * (1 - red), 0, 255)
    return data.tobytes(), samples


def marker(x, color):
    from kivy.graphics import Color, Mesh

    Color(*color)
    vertices = [x - 6, 2, 0, 0, x + 6, 2, 0, 0, x, 15, 0, 0]
    Mesh(vertices=vertices, indices=[0, 1, 2], mode="triangles")


def verify(target, samples, frame):
    pixels = target.pixels
    samples[8, 8] = (0, 0, 255, 255)
    samples[WIDTH - 8, 8] = (0, 255, 255, 255)
    samples[16, 16] = (0, 0, 0, 255)
    for (x, y), expected in samples.items():
        start = 4 * (y * WIDTH + x)
        found = tuple(pixels[start : start + 4])
        if found != expected:
            raise RuntimeError(
                f"Frame {frame} at {(x, y)} got {found}, expected {expected}"
            )


def target_with_markers(draw):
    from kivy.graphics import Callback, ClearBuffers, ClearColor, Fbo

    target = Fbo(size=(WIDTH, HEIGHT))
    with target:
        ClearColor(0, 0, 0, 1)
        ClearBuffers()
        marker(8, (0, 0, 1, 1))
        if draw:
            Callback(draw)
        marker(WIDTH - 8, (0, 1, 1, 1))
    return target


def exercise(gl, api, path, stack):
    def state():
        return (
            api.read(gl.GL_CURRENT_PROGRAM),
            api.read(VAO_BINDING),
            api.read(gl.GL_ARRAY_BUFFER_BINDING),
            api.read(gl.GL_ELEMENT_ARRAY_BUFFER_BINDING),
            api.read(gl.GL_FRAMEBUFFER_BINDING),
        )

    def upload(kind, name, data, usage):
        gl.glBindBuffer(kind, name)
        gl.glBufferData(kind, len(data), data, usage)

    before = state()
    program = make_program(gl, path, stack)
    buffers = gl.glGenBuffers(3)
    stack.callback(gl.glDeleteBuffers, 3, array("I", buffers).tobytes())
    vertex, item, index = buffers
    vao = api.create_vertex_array()
    stack.callback(vao.close)
    with vao.bind():
        w, h = 12 / WIDTH, 12 / HEIGHT
        corners = array("f", [-w, -h, w, -h, 0, h]).tobytes()
        upload(gl.GL_ARRAY_BUFFER, vertex, corners, gl.GL_STATIC_DRAW)
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(0, 2, gl.GL_FLOAT, False, 0, 0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, item)
        gl.glEnableVertexAttribArray(1)
        gl.glVertexAttribPointer(1, 4, gl.GL_FLOAT, False, 0, 0)
        vao.set_divisor(1, 1)
        indices = array("H", [0, 1, 2]).tobytes()
        upload(gl.GL_ELEMENT_ARRAY_BUFFER, index, indices, gl.GL_STATIC_DRAW)
    check_gl(gl, "buffer setup")
    if state() != before:
        raise RuntimeError("GL state changed during setup")

    calls = [0, 0]
    errors = []

    def draw(_instruction):
        try:
            before = state()
            with vao.bind():
                gl.glUseProgram(program)
                upload(gl.GL_ARRAY_BUFFER, item, payload, gl.GL_DYNAMIC_DRAW)
                if frame % 2:
                    vao.draw_arrays(gl.GL_TRIANGLES, 0, 3, COUNT)
                else:
                    vao.draw_elements(
                        gl.GL_TRIANGLES, 3, gl.GL_UNSIGNED_SHORT, 0, COUNT
                    )
                calls[frame % 2] += 1
            check_gl(gl, "instanced draw")
            if state() != before:
                raise RuntimeError("GL state changed across callback")
        except BaseException as error:  # noqa: BLE001
            # Raise on the Python side after Kivy finishes the draw.
            errors.append(error)

    target = target_with_markers(draw)
    for frame in range(FRAMES):
        payload, samples = grid(frame)
        target.ask_update()
        target.draw()
        if errors:
            raise errors[0]
        verify(target, samples, frame)
        check_gl(gl, "Kivy mesh and readback")
    if calls != [FRAMES // 2, FRAMES // 2]:
        raise RuntimeError(f"Unexpected draw counts {calls}")
    return {
        "indexed": calls[0],
        "arrays": calls[1],
        "instances_per_draw": COUNT,
    }


def main():
    os.environ["KIVY_NO_ARGS"] = "1"
    import kivy
    from kivy.core.window import Window
    from kivy.graphics import opengl as gl

    from kivyfn.three import GraphicsCapabilityError, get_graphics_capabilities

    if not Window:
        raise RuntimeError("Kivy could not create a window")
    check_gl(gl, "Kivy startup")
    caps = get_graphics_capabilities()
    result = {
        "kivy": kivy.__version__,
        "backend": caps.backend,
        "version": caps.version,
        "renderer": gl.glGetString(gl.GL_RENDERER).decode(),
        "path": caps.instancing_path,
    }
    try:
        caps.require_instancing()
    except GraphicsCapabilityError as error:
        if caps.supports_instancing:
            raise
        target = target_with_markers(None)
        target.draw()
        verify(target, {(24, 8): (0, 0, 0, 255)}, 0)
        check_gl(gl, "Kivy without instancing")
        reason = caps.reason or str(error)
        result.update(status="unavailable", reason=reason, kivy_mesh="ok")
        print(json.dumps(result))
        return 2
    if not caps.supports_instancing or not caps.instancing_path:
        raise RuntimeError("Inconsistent instancing capability report")
    from kivyfn.three.graphics.gl.instancing import get_instancing

    api = get_instancing()
    with ExitStack() as stack:
        try:
            result.update(exercise(gl, api, caps.instancing_path, stack))
        finally:
            if not api.is_current():
                # Buffer and program names may belong to a new context.
                stack.pop_all()
                api.check()
    check_gl(gl, "cleanup")
    result.update(status="pass", kivy_mesh="ok", frames=FRAMES)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
