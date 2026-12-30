"""Exercise capability selection and loss without needing an instancing GPU."""

import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from kivyfn.three import (
    GraphicsCapabilities,
    GraphicsCapabilityError,
    get_graphics_capabilities,
)
from kivyfn.three.graphics.gl import _sdl2
from kivyfn.three.graphics.gl import instancing as bridge

gl = bridge.gl
OES = "GL_OES_vertex_array_object"
EXT = "GL_EXT_instanced_arrays"
ANGLE = "GL_ANGLE_instanced_arrays"


class RouteTests(unittest.TestCase):
    def test_version_and_complete_extension_families(self):
        for version, path in (
            ("4.6.0 NVIDIA 620.85.02", "desktop"),
            ("3.3 (Core Profile)", "desktop"),
            ("OpenGL ES 3.0", "es3"),
            ("OpenGL ES 3.2 Mesa", "es3"),
        ):
            with self.subTest(version=version):
                self.assertEqual(bridge._routes(version, set()), [(path, "")])
        self.assertEqual(
            bridge._routes("OpenGL ES 2.0", {ANGLE, EXT, OES}),
            [("es2/EXT+OES", "EXT"), ("es2/ANGLE+OES", "ANGLE")],
        )

    def test_incomplete_or_ambiguous_support_is_declined(self):
        for version in ("", "3.2", "OpenGL ES-CM 1.1", "OpenGL ES 3.0fake"):
            with self.subTest(version=version), self.assertRaises(OSError):
                bridge._routes(version, {OES, EXT})
        for flags in (
            {ANGLE},
            {EXT},
            {OES, "GL_EXT_draw_instanced"},
            {OES, EXT + "_extra"},
        ):
            with self.subTest(flags=flags), self.assertRaises(OSError):
                bridge._routes("OpenGL ES 2.0", flags)

    def test_invalid_proc_addresses_are_never_called(self):
        context = _sdl2.SDLContext.__new__(_sdl2.SDLContext)
        for value in (None, 0, 1, 2, 3, -1, _sdl2._PTR(-1).value):
            with self.subTest(value=value):
                context._address = Mock(return_value=value)
                with self.assertRaisesRegex(OSError, "glDrawArraysInstanced"):
                    context.bind("glDrawArraysInstanced")

    def test_null_context_stops_before_resolution(self):
        library = Mock()
        library.SDL_GL_GetCurrentContext.return_value = None
        with (
            patch.object(_sdl2, "_loaded_sdl", return_value=library),
            self.assertRaisesRegex(OSError, "no current"),
        ):
            _sdl2.SDLContext()
        library.SDL_GL_GetProcAddress.assert_not_called()


class WindowStub:
    __module__ = "kivy.core.window.window_sdl2"


class ProbeTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        self.window = WindowStub()
        self.window.bind = Mock()
        self.window.unbind = Mock()
        self.provider = SimpleNamespace(Window=self.window)
        enter(patch.dict(sys.modules, {"kivy.core.window": self.provider}))
        for name in ("_active", "_observed_window", "_observed_context"):
            enter(patch.object(bridge, name, None))
        self.context = Mock()
        enter(patch.object(bridge, "get_context", return_value=self.context))
        self.backend = enter(
            patch.object(
                bridge.cgl, "cgl_get_backend_name", return_value="sdl2"
            )
        )
        self.native = Mock(handle=17)
        self.native.current.return_value = 17
        self.loader = enter(
            patch.object(_sdl2, "SDLContext", return_value=self.native)
        )
        self.version = enter(
            patch.object(gl, "glGetString", return_value=b"4.6")
        )
        enter(patch.object(bridge.GL, "get_int", return_value=16))

    def test_lazy_resolution_uses_no_extensions_for_core(self):
        first = get_graphics_capabilities()
        first.require_instancing()
        self.assertIs(first, get_graphics_capabilities())
        self.assertEqual(first.instancing_path, "desktop")
        self.assertEqual(first.max_vertex_attribs, 16)
        self.version.assert_called_once_with(gl.GL_VERSION)
        self.loader.assert_called_once()
        self.native.bind.return_value.assert_not_called()
        self.context.add_reload_observer.assert_called_once()
        self.window.bind.assert_called_once()

    def test_unavailable_reason_and_retry_with_live_context(self):
        self.loader.side_effect = OSError("No active context")
        caps = get_graphics_capabilities()
        self.assertFalse(caps.supports_instancing)
        self.assertEqual(caps.reason, "No active context")
        with self.assertRaises(GraphicsCapabilityError) as exc:
            caps.require_instancing()
        self.assertIs(exc.exception.capabilities, caps)
        self.assertEqual(exc.exception.backend, "sdl2")
        self.assertEqual(exc.exception.feature, "instancing")
        self.assertEqual(exc.exception.reason, caps.reason)
        with self.assertRaises(GraphicsCapabilityError):
            bridge.get_instancing()
        self.version.assert_not_called()
        self.loader.side_effect = None
        self.assertTrue(get_graphics_capabilities().supports_instancing)

    def test_missing_optional_module_provider_or_window(self):
        self.provider.Window = None
        self.assertFalse(get_graphics_capabilities().supports_instancing)
        self.provider.Window = object()
        self.assertFalse(get_graphics_capabilities().supports_instancing)
        self.provider.Window = self.window
        self.backend.return_value = "mock"
        self.assertFalse(get_graphics_capabilities().supports_instancing)
        self.backend.return_value = "sdl2"
        with patch.dict(sys.modules, {_sdl2.__name__: None}):
            self.assertFalse(get_graphics_capabilities().supports_instancing)
        self.loader.assert_not_called()
        self.version.assert_not_called()

    def test_missing_symbol_disables_advertised_feature(self):
        def bind(name, *_):
            if name == "glDrawElementsInstanced":
                raise OSError(f"Missing {name}")
            return Mock()

        self.native.bind.side_effect = bind
        caps = get_graphics_capabilities()
        self.assertFalse(caps.supports_instancing)
        self.assertIn("glDrawElementsInstanced", caps.reason)
        self.assertEqual(caps.version, "4.6")
        self.context.add_reload_observer.assert_not_called()

    def test_fallback_requires_a_complete_second_family(self):
        def bind(name, *_):
            if name == "glDrawElementsInstancedEXT":
                raise OSError("No EXT elements")
            return name

        self.native.bind.side_effect = bind
        extensions = f"{OES} {EXT} {ANGLE}".encode()
        self.version.side_effect = [b"OpenGL ES 2.0", extensions]
        api = bridge.get_instancing()
        self.assertEqual(api.capabilities.instancing_path, "es2/ANGLE+OES")
        self.assertEqual(api.functions.divisor, "glVertexAttribDivisorANGLE")
        self.assertEqual(api.functions.arrays, "glDrawArraysInstancedANGLE")
        self.assertEqual(
            api.functions.elements, "glDrawElementsInstancedANGLE"
        )
        self.assertEqual(api.functions.bind_vao, "glBindVertexArrayOES")

    def test_angle_backend_requires_es_and_advertised_support(self):
        self.backend.return_value = "angle_sdl2"
        self.assertFalse(get_graphics_capabilities().supports_instancing)
        self.version.side_effect = [
            b"OpenGL ES 2.0",
            f"{OES} {ANGLE}".encode(),
        ]
        caps = get_graphics_capabilities()
        self.assertEqual(caps.instancing_path, "es2/ANGLE+OES")
        self.assertEqual(caps.backend, "angle_sdl2")

    def test_changed_provider_drops_cached_support(self):
        first = bridge.get_instancing()
        self.provider.Window = object()
        self.assertFalse(get_graphics_capabilities().supports_instancing)
        self.assertFalse(first.is_current())

    def test_empty_version_and_attribute_limit(self):
        self.version.return_value = None
        self.assertFalse(get_graphics_capabilities().supports_instancing)
        self.native.bind.assert_not_called()
        self.version.return_value = b"4.6"
        with patch.object(bridge.GL, "get_int", return_value=1):
            self.assertFalse(get_graphics_capabilities().supports_instancing)

    def test_worker_cannot_use_or_invalidate_main_context(self):
        api = bridge.get_instancing()
        with ThreadPoolExecutor(max_workers=1) as pool:
            caps = pool.submit(get_graphics_capabilities).result()
            self.assertFalse(caps.supports_instancing)
            with self.assertRaises(GraphicsCapabilityError):
                pool.submit(api.create_vertex_array).result()
        self.native.current.assert_not_called()
        self.assertIs(api, bridge.get_instancing())

    def test_reload_at_same_handle_rejects_old_objects(self):
        old = bridge.get_instancing()
        old.functions = Mock()
        old.functions.create.return_value = 5
        vao = old.create_vertex_array()
        observer = self.context.add_reload_observer
        self.assertTrue(observer.call_args.kwargs["before"])
        observer.call_args.args[0](self.context)
        new = bridge.get_instancing()
        self.assertIsNot(old, new)
        observer.assert_called_once()
        with self.assertRaises(GraphicsCapabilityError):
            old.create_vertex_array()
        with self.assertRaises(GraphicsCapabilityError), vao.bind():
            self.fail("A stale vertex array must not be bound.")
        vao.close()
        old.functions.delete.assert_not_called()
        self.window.bind.call_args.kwargs["on_close"](self.window)
        self.assertFalse(new.is_current())

    def test_changed_native_handle_replaces_functions(self):
        first = bridge.get_instancing()
        self.native.current.return_value = 42
        self.loader.return_value = Mock(handle=42)
        self.loader.return_value.current.return_value = 42
        second = bridge.get_instancing()
        self.assertIsNot(first, second)
        self.assertTrue(second.is_current())
        self.assertFalse(first.is_current())


class VertexArrayTests(unittest.TestCase):
    def setUp(self):
        self.functions = Mock()
        self.functions.create.return_value = 7
        self.functions.bound_vao.side_effect = lambda: self.bound
        self.functions.bind_vao.side_effect = self.bind
        self.functions.index_buffer_size.return_value = 6
        self.bound = 11
        self.native = Mock(handle=31)
        self.native.current.return_value = 31
        caps = GraphicsCapabilities("sdl2", "3.3", "desktop", 8)
        self.api = bridge.Instancing(caps, self.native, self.functions)
        self.state = {
            gl.GL_ARRAY_BUFFER_BINDING: 13,
            gl.GL_CURRENT_PROGRAM: 17,
            gl.GL_ELEMENT_ARRAY_BUFFER_BINDING: 19,
        }
        stack = ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        enter(patch.object(bridge, "_active", self.api))
        enter(patch.object(bridge, "get_context", return_value=None))
        enter(patch.object(bridge, "_observed_context", None))
        enter(patch.object(bridge.GL, "get_int", side_effect=self.state.get))
        self.buffer = enter(patch.object(gl, "glBindBuffer"))
        self.program = enter(patch.object(gl, "glUseProgram"))
        self.vao = self.api.create_vertex_array()

    def bind(self, value):
        self.bound = value

    def test_restore_even_if_drawing_raises(self):
        with (
            self.assertRaisesRegex(ValueError, "draw failed"),
            self.vao.bind(),
        ):
            self.assertEqual(self.bound, 7)
            self.vao.set_divisor(1, 1)
            self.vao.draw_arrays(gl.GL_TRIANGLES, 0, 3, 144)
            self.vao.draw_elements(
                gl.GL_TRIANGLES, 3, gl.GL_UNSIGNED_SHORT, 0, 144
            )
            raise ValueError("draw failed")
        self.functions.divisor.assert_called_once_with(1, 1)
        self.functions.arrays.assert_called_once_with(
            gl.GL_TRIANGLES, 0, 3, 144
        )
        self.functions.elements.assert_called_once_with(
            gl.GL_TRIANGLES, 3, gl.GL_UNSIGNED_SHORT, 0, 144
        )
        self.assertEqual(self.bound, 11)
        self.buffer.assert_called_once_with(gl.GL_ARRAY_BUFFER, 13)
        self.program.assert_called_once_with(17)
        self.vao.close()
        self.vao.close()
        self.functions.delete.assert_called_once_with(7)

    def test_unbound_nested_and_closed_arrays(self):
        with self.assertRaises(RuntimeError):
            self.vao.set_divisor(1, 1)
        self.functions.create.return_value = 9
        inner = self.api.create_vertex_array()
        with self.vao.bind():
            with inner.bind():
                with self.assertRaises(RuntimeError):
                    self.vao.set_divisor(1, 1)
                with self.assertRaises(RuntimeError):
                    inner.close()
            self.vao.set_divisor(1, 1)
        self.assertEqual(self.bound, 11)
        self.vao.close()
        with self.assertRaises(RuntimeError), self.vao.bind():
            self.fail("A closed array must not be bound.")

    def test_context_change_cannot_restore_stale_handles(self):
        with self.assertRaises(GraphicsCapabilityError), self.vao.bind():
            self.native.current.return_value = None
        self.functions.bind_vao.assert_called_once_with(7)
        self.buffer.assert_not_called()
        self.program.assert_not_called()
        with self.assertRaises(GraphicsCapabilityError):
            self.vao.close()
        self.native.current.return_value = 31
        self.vao.close()
        self.functions.delete.assert_called_once_with(7)

    def test_failed_creation_and_binding(self):
        self.functions.create.return_value = 0
        with self.assertRaises(GraphicsCapabilityError):
            self.api.create_vertex_array()
        self.functions.bind_vao.side_effect = None
        with self.assertRaises(GraphicsCapabilityError), self.vao.bind():
            self.fail("Failed to isolate Kivy's array.")
        self.assertEqual(
            self.functions.bind_vao.call_args_list, [call(7), call(11)]
        )
        self.assertFalse(self.vao._bound)

    def test_bad_offsets_counts_and_missing_index_buffers(self):
        with self.vao.bind():
            for count, offset in ((3, 1), (2, -2), (2, 4), (-1, 0)):
                with self.assertRaises(ValueError):
                    self.vao.draw_elements(
                        gl.GL_TRIANGLES, count, gl.GL_UNSIGNED_SHORT, offset, 1
                    )
            self.state[gl.GL_ELEMENT_ARRAY_BUFFER_BINDING] = 0
            with self.assertRaises(RuntimeError):
                self.vao.draw_elements(
                    gl.GL_TRIANGLES, 3, gl.GL_UNSIGNED_SHORT, 0, 1
                )
            for value in (-1, 2**32):
                with self.assertRaises(ValueError):
                    self.vao.draw_arrays(gl.GL_TRIANGLES, 0, 3, value)
            with self.assertRaises(ValueError):
                self.vao.set_divisor(8, 1)
        self.functions.elements.assert_not_called()
        self.functions.arrays.assert_not_called()
        self.functions.divisor.assert_not_called()
