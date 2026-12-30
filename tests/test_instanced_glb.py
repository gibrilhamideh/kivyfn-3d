"""Compare two copies of a nested, two-material GLB with ordinary imports."""

import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from kivy.graphics import opengl as gl
from kivy.lang import Builder

from kivyfn.three import (
    Camera,
    InstancedModel3D,
    Shader,
    get_graphics_capabilities,
)
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.controls.interaction import RaycastPicker, RenderIdPicker
from kivyfn.three.math.vector import Vector3
from kivyfn.three.parsers.glb import GlbParser
from kivyfn.three.paths import THREE_SHADER_PATH


def blueprint():
    # A rotation below a nonuniform scale also tests inherited shear.
    parent = {
        "children": [1],
        "translation": [0.625, 0.75, 0.25],
        "scale": [1.5, 1, 1],
    }
    child = {
        "mesh": 0,
        "translation": [-0.25, -0.5, 0.25],
        "rotation": [0, 0, 0.6, 0.8],
    }
    vertices = np.array([[-0.45, -0.3, 0], [0.45, -0.3, 0], [0, 0.6, 0]])
    blob = bytearray()
    accessors = []
    primitives = []
    for i, x in enumerate((-0.75, 0.75)):
        points = (vertices + [x, 0, 0]).astype("<f4")
        accessors.append(
            {
                "bufferView": 0,
                "byteOffset": len(blob),
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": points.min(axis=0).tolist(),
                "max": points.max(axis=0).tolist(),
            }
        )
        primitives.append({"attributes": {"POSITION": i}, "material": i})
        blob.extend(points.tobytes())
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [parent, child],
        "meshes": [{"primitives": primitives}],
        "materials": [
            {"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}},
            {"pbrMetallicRoughness": {"baseColorFactor": [0, 1, 0, 1]}},
        ],
        "bufferViews": [
            {"buffer": 0, "byteLength": len(blob), "byteStride": 12}
        ],
        "buffers": [{"byteLength": len(blob)}],
        "accessors": accessors,
    }
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text
    body += struct.pack("<I4s", len(blob), b"BIN\0") + blob
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "nested.glb"
        path.write_bytes(
            struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body
        )
        return GlbParser.parse(path)


class InstancedGlbTests(unittest.TestCase):
    def stage(self, shader_name, directory, *, ids=False):
        shader = Shader(shader_name, THREE_SHADER_PATH / directory)
        self.addCleanup(shader.destroy)
        camera = Camera(projection="orthographic", ortho_size=8)
        stage = self.scene.create_texture_2d_stage(
            shader_name,
            shader,
            "id_color" if ids else "color",
            size=128,
            camera=camera,
            tags={"world"},
            use_material=not ids,
            use_textures=False,
            use_render_id=ids,
        )
        self.addCleanup(stage.target.texture.delete)
        self.addCleanup(self.scene.remove_stage, shader_name)
        self.addCleanup(camera.detach, stage.view)
        return stage

    def render(self, copies, draws):
        self.scene.renderer.flush()
        self.scene.canvas.ask_update()
        self.scene.canvas.draw()
        raw = self.color.target.read_pixels()
        self.assertEqual(gl.glGetError(), 0)
        stats = self.scene.renderer.get_stats("unlit")
        self.assertEqual(stats.visible_instances, copies * 2)
        self.assertEqual(stats.estimated_draw_calls, draws)
        return np.frombuffer(raw, np.uint8).reshape(128, 128, 4)[:, :, :3]

    def test_nested_placement_and_picking(self):
        bootstrap()
        caps = get_graphics_capabilities()
        if not caps.supports_instancing:
            self.skipTest(caps.reason)
        self.scene = Builder.load_string("Scene:")
        self.scene.size = (128, 128)
        self.color = self.stage("unlit", "helper/unlit")
        self.stage("id", "passes/id", ids=True)
        root = self.scene.root
        self.addCleanup(self.scene.renderer.flush)
        self.addCleanup(root.clear_children)
        bp = blueprint()
        for x in (-2, 2):
            obj = bp.instantiate().root
            obj.set_translation(Vector3(x, 0, 0))
            for part in obj.walk(filter="renderables"):
                part.tag("world")
            root.add_child(obj)
        expected = self.render(2, 4)
        for offset in (0, 64):
            self.assertEqual(expected[56, 31 + offset].tolist(), [255, 0, 0])
            self.assertEqual(expected[80, 41 + offset].tolist(), [0, 255, 0])
        root.clear_children()
        self.scene.renderer.flush()

        forest = InstancedModel3D(
            blueprint=bp, name="Forest", tags={"world"}, pickable=True
        )
        left = forest.add_instance(translation=Vector3(-2, 0, 0))
        right = forest.add_instance(translation=Vector3(2, 0, 0))
        root.add_child(forest)
        self.assertEqual(forest.part_count, 2)
        with patch.object(gl, "glBufferData", wraps=gl.glBufferData) as alloc:
            np.testing.assert_array_equal(self.render(2, 2), expected)
        # Two parts and two passes still need only one transform upload.
        uploads = [call.args for call in alloc.call_args_list]
        sizes = [
            n for _, n, _, usage in uploads if usage == gl.GL_DYNAMIC_DRAW
        ]
        self.assertEqual(sizes, [2 * 48])
        self.assertIsNone(forest.render_error)
        for picker in (RaycastPicker("unlit"), RenderIdPicker("id")):
            picker.attach(self.scene)
            for offset, handle in ((0, left), (64, right)):
                for i, (x, y) in enumerate(((31, 56), (41, 80))):
                    hit = picker.pick(SimpleNamespace(x=x + offset, y=y))
                    self.assertIsNotNone(hit)
                    self.assertIs(hit.target, forest)
                    self.assertIs(hit.instance, handle)
                    self.assertIs(hit.part, forest.parts[i])
                    self.assertAlmostEqual(hit.distance, 9.5, places=5)

        left.hide()
        single = self.render(1, 2)
        self.assertFalse(single[:, :64].any())
        np.testing.assert_array_equal(single[:, 64:], expected[:, 64:])
        left.remove()
        forest.set_translations(np.array([[-2, 0, 0]], dtype=np.float32))
        update = gl.glBufferSubData
        with patch.object(gl, "glBufferSubData", wraps=update) as upload:
            moved = self.render(1, 2)
        upload.assert_called_once()
        self.assertEqual(upload.call_args.args[1:3], (0, 48))
        np.testing.assert_array_equal(moved[:, :64], expected[:, :64])
        self.assertFalse(moved[:, 64:].any())
        hit = forest.raycast_instance(Vector3(-2, -0.5, 10), Vector3(0, 0, -1))
        self.assertIsNotNone(hit)
        self.assertIs(hit[2], right)
