"""Exercise GLB texture ownership across instances, reloads and failures."""

import json
import unittest
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kivy.graphics import opengl as gl
from PIL import Image

from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.parsers.glb import GlbParser


def pixels(texture):
    """Read the real uploaded image, even when a driver reuses a GL name."""
    saved = GL.get_int(GL.FRAMEBUFFER_BINDING)
    fbo = GL.gen_framebuffer()
    try:
        GL.bind_framebuffer(fbo)
        GL.attach_texture_2d(
            attachment=GL.COLOR_ATTACHMENT0,
            texture_target=GL.TEXTURE_2D,
            id=texture.id,
        )
        GL.require_framebuffer_complete()
        return gl.glReadPixels(0, 0, 2, 2, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
    finally:
        GL.bind_framebuffer(saved)
        GL.delete_framebuffer(fbo)


class GlbResourceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "cloth.glb"
        png = BytesIO()
        self.image = Image.new("RGBA", (2, 2), (147, 122, 86, 210))
        self.image.save(png, "PNG")
        self.data = png.getvalue()
        xyz = pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
        uv = pack("<6f", 0, 0, 1, 0, 0, 1)
        self.blob = xyz + uv + self.data
        sampler = {
            "minFilter": 9728,
            "magFilter": 9728,
            "wrapS": 33071,
            "wrapT": 33071,
        }
        material = {
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
            "occlusionTexture": {"index": 1},
        }
        part = {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0}
        self.doc = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [part]}],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0, 0, 0],
                    "max": [1, 1, 0],
                },
                {
                    "bufferView": 1,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC2",
                },
            ],
            "buffers": [{"byteLength": len(self.blob)}],
            "bufferViews": [
                {"buffer": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 24},
                {"buffer": 0, "byteOffset": 60, "byteLength": len(self.data)},
            ],
            "materials": [material],
            "textures": [{"source": 0, "sampler": 0}] * 2,
            "images": [{"bufferView": 2, "mimeType": "image/png"}],
            "samplers": [sampler],
        }

    def parse(self, **options):
        header = json.dumps(self.doc).encode()
        header += b" " * (-len(header) % 4)
        body = pack("<I4s", len(header), b"JSON") + header
        blob = self.blob + b"\0" * (-len(self.blob) % 4)
        body += pack("<I4s", len(blob), b"BIN\0") + blob
        self.path.write_bytes(pack("<4sII", b"glTF", 2, len(body) + 12) + body)
        blueprint = GlbParser.parse(self.path, **options)
        self.addCleanup(blueprint.release_textures)
        return blueprint

    @patch("kivy.graphics.context.get_context")
    def test_shared_reload_and_final_release(self, context):
        bp = self.parse(embedded_only=True, reload_textures=True)
        self.path.unlink()
        owner = context.return_value
        owner.add_reload_observer.assert_called_once()
        callback = owner.add_reload_observer.call_args.args[0]
        (texture,) = bp.textures
        a = bp.instantiate().by_gltf_index[0].material
        b = bp.instantiate().by_gltf_index[0].material
        self.assertIsNot(a, b)
        self.assertIs(a.base_color_texture, texture)
        self.assertIs(a.occlusion_texture, texture)
        for _ in range(2):
            # Simulate losing this GL name without resetting other tests.
            GL.delete_texture(texture.id)
            callback(owner)
            self.assertIs(b.base_color_texture, texture)
            self.assertTrue(gl.glIsTexture(texture.id))
            self.assertEqual(pixels(texture), self.image.tobytes())
            self.assertEqual(texture.wrap, "clamp_to_edge")
            self.assertEqual(texture.min_filter, "nearest")
            self.assertEqual(texture.mag_filter, "nearest")

        name = texture.id
        bp.release_textures()
        bp.release_textures()
        owner.remove_reload_observer.assert_called_once_with(callback)
        self.assertFalse(gl.glIsTexture(name))
        self.assertEqual(bp.textures, ())
        callback(owner)
        self.assertEqual(texture.id, 0)

    @patch("kivy.graphics.context.get_context")
    def test_failure_after_upload_releases_texture_and_observer(self, context):
        # The missing skin is diagnosed after texture upload.
        self.doc["nodes"][0]["skin"] = 0
        create, delete = GL.create_texture, GL.delete_texture
        with (
            patch.object(GL, "create_texture", wraps=create) as make,
            patch.object(GL, "delete_texture", wraps=delete) as drop,
            self.assertRaisesRegex(ValueError, "skin"),
        ):
            self.parse(reload_textures=True)
        make.assert_called_once()
        drop.assert_called_once()
        self.assertFalse(gl.glIsTexture(drop.call_args.args[0]))
        owner = context.return_value
        owner.add_reload_observer.assert_called_once()
        callback = owner.add_reload_observer.call_args.args[0]
        owner.remove_reload_observer.assert_called_once_with(callback)

    @patch("kivy.graphics.context.get_context")
    def test_data_uri_distinct_samplers_and_default_lifetime(self, context):
        uri = "data:image/png;base64," + b64encode(self.data).decode()
        self.doc["images"] = [{"uri": uri}]
        self.doc["textures"][1] = {"source": 0}
        bp = self.parse(embedded_only=True)
        context.return_value.add_reload_observer.assert_not_called()
        first, second = bp.textures
        self.assertNotEqual(first.id, second.id)
        self.assertEqual(first.wrap, "clamp_to_edge")
        self.assertEqual(second.wrap, "repeat")
        self.assertEqual(pixels(first), pixels(second))
        bp.release_textures()
        self.assertEqual((first.id, second.id), (0, 0))

    def test_embedded_only_blocks_external_buffers_and_images(self):
        for field in ("buffers", "images"):
            with self.subTest(field=field):
                record = self.doc[field][0]
                record["uri"] = "missing-resource"
                with self.assertRaisesRegex(ValueError, "embedded"):
                    self.parse(embedded_only=True)
                del record["uri"]

        self.doc["images"] = [{"uri": "cloth.png"}]
        self.path.with_suffix(".png").write_bytes(self.data)
        (texture,) = self.parse().textures
        self.assertEqual(pixels(texture), self.image.tobytes())
