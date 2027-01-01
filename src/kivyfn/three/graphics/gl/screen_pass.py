"""Fullscreen filter draws shared by the post-processing chain."""

from kivy.graphics import Rectangle, RenderContext
from kivy.graphics import opengl as gl

from .core import GL

AUX = 1


def screen_pass(vertex, fragment):
    ctx = RenderContext(vs=vertex, fs=fragment, noadd=True)
    if not ctx.shader.success:
        raise RuntimeError("Cannot link the post-process shader.")
    quad = Rectangle(pos=(-1, -1), size=(2, 2), noadd=True)
    ctx.add(quad)
    return ctx, quad


def draw_pair(ctx, texture):
    # The scene FBO has already been released. Restore this unit
    # before any subsequent pass can reuse the scene color target.
    GL.active_texture(AUX)
    previous = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
    try:
        GL.bind_texture(GL.TEXTURE_2D, texture)
        GL.active_texture(0)
        ctx.draw()
    finally:
        GL.active_texture(AUX)
        GL.bind_texture(GL.TEXTURE_2D, previous)
        GL.active_texture(0)


def draw_triple(ctx, first, second):
    """Draw with auxiliary samplers on units 1 and 2, preserving both."""
    GL.active_texture(2)
    previous = GL.get_int(gl.GL_TEXTURE_BINDING_2D)
    try:
        GL.bind_texture(GL.TEXTURE_2D, second)
        draw_pair(ctx, first)
    finally:
        GL.active_texture(2)
        GL.bind_texture(GL.TEXTURE_2D, previous)
        GL.active_texture(0)
