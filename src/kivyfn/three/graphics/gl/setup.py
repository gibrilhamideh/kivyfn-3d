"""Preserve the current Kivy bindings while creating offscreen targets."""

from contextlib import contextmanager

from kivy.graphics import opengl as gl

from kivyfn.three.graphics.capabilities import (
    GraphicsCapabilityError,
    get_graphics_capabilities,
)

from .core import GL


@contextmanager
def graphics_setup(feature: str):
    # Kivy may change these bindings even when construction fails. Resize
    # can run inside a draw, with another shader and framebuffer active.
    program = GL.get_int(gl.GL_CURRENT_PROGRAM)
    framebuffer = GL.get_int(gl.GL_FRAMEBUFFER_BINDING)
    renderbuffer = GL.get_int(gl.GL_RENDERBUFFER_BINDING)
    unpack = GL.get_int(gl.GL_UNPACK_ALIGNMENT)
    active = GL.get_int(gl.GL_ACTIVE_TEXTURE)
    gl.glActiveTexture(gl.GL_TEXTURE0)
    texture = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
    color = gl.glGetFloatv(gl.GL_COLOR_CLEAR_VALUE)
    try:
        yield
    except Exception as error:
        # A rejected Kivy program can leave GL_INVALID_OPERATION pending.
        code = gl.glGetError()
        reason = f"{error} (GL {code:#x})" if code else str(error)
        caps = get_graphics_capabilities()
        failure = GraphicsCapabilityError(feature, caps, reason)
        raise failure from error
    finally:
        gl.glUseProgram(program)
        GL.bind_framebuffer(framebuffer)
        GL.bind_renderbuffer(renderbuffer)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, unpack)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
        gl.glActiveTexture(active)
        gl.glClearColor(*color)
