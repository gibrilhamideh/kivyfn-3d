"""Detailed GLB primitives survive a round trip through Kivy draw parts."""

import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pygltflib as gltf
from PIL import Image

from kivyfn.three.assets.bake import BATCH_LIMIT
from kivyfn.three.parsers.glb import GlbParser
from kivyfn.three.parsers.glb.parser.accessors import GlbAccessor


def load(attrs, indices=None, *, morph=None, mapped=False, **options):
    """Build a self-contained source file with a single material."""
    doc = gltf.GLTF2(scene=0)
    blob = bytearray()

    def view(data):
        record = gltf.BufferView(
            buffer=0, byteOffset=len(blob), byteLength=len(data)
        )
        doc.bufferViews.append(record)
        blob.extend(data)
        blob.extend(b"\0" * (-len(blob) % 4))
        return len(doc.bufferViews) - 1

    def accessor(data, normalized=False):
        kind = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}
        code = {"B": 5121, "H": 5123, "I": 5125, "f": 5126}
        item = gltf.Accessor(
            bufferView=view(data.tobytes()),
            count=len(data),
            componentType=code[data.dtype.char],
            type=kind[data.size // len(data)],
            normalized=normalized,
        )
        doc.accessors.append(item)
        return len(doc.accessors) - 1

    channels = {}
    for name, data in attrs.items():
        packed = data.dtype.kind == "u" and not name.startswith("JOINTS")
        channels[name] = accessor(data, packed)
    part = gltf.Primitive(
        attributes=gltf.Attributes(**channels), material=0, extras={"id": 8}
    )
    if indices is not None:
        part.indices = accessor(indices)
    if morph is not None:
        part.targets = [{"POSITION": accessor(morph)}]
    mat = gltf.Material(name="canvas")
    if mapped:
        png = BytesIO()
        Image.new("RGB", (2, 2), (128, 128, 255)).save(png, "PNG")
        source = view(png.getvalue())
        doc.images = [gltf.Image(bufferView=source, mimeType="image/png")]
        doc.textures = [gltf.Texture(source=0)]
        mat.normalTexture = gltf.NormalMaterialTexture(index=0)
    doc.materials = [mat]
    doc.meshes = [gltf.Mesh(primitives=[part])]
    doc.nodes = [gltf.Node(name="Body", mesh=0)]
    if "JOINTS_0" in attrs:
        doc.nodes[0].skin = 0
        doc.nodes.extend(gltf.Node() for _ in range(8))
        doc.skins = [gltf.Skin(joints=list(range(1, 9)))]
    doc.scenes = [gltf.Scene(nodes=list(range(len(doc.nodes))))]
    doc.buffers = [gltf.Buffer(byteLength=len(blob))]
    doc.set_binary_blob(bytes(blob))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "body.glb"
        doc.save_binary(path)
        return GlbParser.parse(path, **options)


class GlbGeometryTests(unittest.TestCase):
    def test_large_skin_winding_colors_morphs_and_shared_material(self):
        count = BATCH_LIMIT + 3
        pos = np.zeros((count, 3), "f")
        pos[:, 0] = np.arange(count)
        ids = np.arange(count, dtype="I")
        ids[[0, -1]] = ids[[-1, 0]]
        ids[-3] = 2  # Both draws use the same original vertex.
        attrs = {
            "POSITION": pos,
            "NORMAL": np.tile(np.array([0, 1, 0], "f"), (count, 1)),
            "COLOR_0": np.tile(np.array([255, 0, 51, 102], "B"), (count, 1)),
            "JOINTS_0": np.tile(np.array([1, 0, 2, 3], "B"), (count, 1)),
            "WEIGHTS_0": np.tile(np.array([51, 204, 0, 0], "B"), (count, 1)),
        }
        bp = load(attrs, ids, morph=pos * 2, flip_winding=True)
        a, b = bp.require("Body").primitives
        self.assertNotEqual(a.name, b.name)
        self.assertIs(a.material, b.material)
        self.assertEqual(b.material_index, 0)
        self.assertEqual(b.extras, {"id": 8})
        instance = bp.instantiate()
        rig = next(n for n in instance.root.walk() if n.is_skinned_model)
        self.assertEqual(len(rig.skinned_meshes), 2)
        actual = []
        for part in (a, b):
            g = part.geometry
            self.assertTrue(g.has_colors and g.has_skin)
            self.assertLessEqual(g.vertex_count, BATCH_LIMIT)
            self.assertLessEqual(g.index_count, BATCH_LIMIT)
            self.assertEqual(g.indices.dtype, np.uint16)
            self.assertLess(g.indices.max(), g.vertex_count)
            rows = g.vertices.reshape(-1, g.stride)
            actual.append(rows[g.indices, 0])
            np.testing.assert_allclose(rows[0, 8:12], [1, 0, 0.2, 0.4])
            np.testing.assert_allclose(rows[0, 12:16], [1, 0, 2, 3])
            np.testing.assert_allclose(rows[0, 16:20], [0.2, 0.8, 0, 0])
            delta = g.morph_targets[0].positions
            np.testing.assert_array_equal(delta, 2 * rows[:, :3])
        expected = ids.reshape(-1, 3)[:, [0, 2, 1]].ravel()
        np.testing.assert_array_equal(np.concatenate(actual), expected)

    def test_long_index_list_with_only_three_vertices(self):
        attrs = {"POSITION": np.eye(3, dtype="f")}
        attrs["NORMAL"] = np.eye(3, dtype="f")
        ids = np.resize(np.arange(3, dtype="H"), BATCH_LIMIT + 3)
        a, b = load(attrs, ids).require("Body").primitives
        self.assertEqual(a.geometry.index_count, BATCH_LIMIT)
        self.assertEqual(a.geometry.vertex_count, 3)
        self.assertEqual(b.geometry.index_count, 3)

    def test_nonindexed_rgb_and_authored_tangents(self):
        count = BATCH_LIMIT + 3
        attrs = {
            "POSITION": np.resize(np.eye(3, dtype="f"), (count, 3)),
            "NORMAL": np.tile(np.array([0, 1, 0], "f"), (count, 1)),
            "COLOR_0": np.ones((count, 3), "f"),
            "TANGENT": np.tile(np.array([1, 0, 0, -1], "f"), (count, 1)),
        }
        a, b = load(attrs).require("Body").primitives
        self.assertEqual(a.geometry.vertex_count, BATCH_LIMIT)
        self.assertEqual(b.geometry.vertex_count, 3)
        self.assertEqual(b.geometry.fmt[-1], (b"v_color", 3, "float"))
        self.assertTrue(b.geometry.has_tangents)
        np.testing.assert_array_equal(b.geometry.vertices[8:12], [1, 0, 0, -1])
        np.testing.assert_array_equal(b.geometry.indices, [0, 1, 2])

    def test_four_strongest_influences_across_sets(self):
        attrs = {"POSITION": np.eye(3, dtype="f")}
        for i, values in enumerate(([12, 12, 80, 0], [50, 65, 12, 24])):
            joints = np.arange(4, dtype="B") + 4 * i
            attrs[f"JOINTS_{i}"] = np.tile(joints, (3, 1))
            attrs[f"WEIGHTS_{i}"] = np.tile(np.array(values, "B"), (3, 1))
        (part,) = load(attrs).require("Body").primitives
        row = part.geometry.vertices[: part.geometry.stride]
        np.testing.assert_array_equal(row[-8:-4], [2, 5, 4, 7])
        np.testing.assert_allclose(row[-4:], np.array([80, 65, 50, 24]) / 219)

    def test_normal_map_generates_a_frame_and_keeps_mirrored_uvs(self):
        attrs = {
            "POSITION": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "f"),
            "TEXCOORD_0": np.array([[0, 0], [65535, 0], [0, 65535]], "H"),
        }
        for flip in (False, True):
            bp = load(attrs, mapped=True, flip_v=flip)
            (part,) = bp.require("Body").primitives
            self.addCleanup(part.material.normal_texture.delete)
            self.assertTrue(part.geometry.has_tangents)
            rows = part.geometry.vertices.reshape(3, -1)
            np.testing.assert_allclose(rows[0, 3:6], [0, 0, 1])
            np.testing.assert_allclose(rows[1, 6:8], [1, int(flip)])
            hand = -1 if flip else 1
            np.testing.assert_allclose(rows[0, 8:12], [1, 0, 0, hand])

        attrs["TEXCOORD_0"][:] = 0
        (part,) = load(attrs, mapped=True).require("Body").primitives
        self.addCleanup(part.material.normal_texture.delete)
        self.assertFalse(part.geometry.has_tangents)

    def test_sparse_normalized_data_replaces_interleaved_rows(self):
        blob = bytes([127, 0, 9, 9, 0, 0, 9, 9, 1, 128, 64])
        doc = gltf.GLTF2()
        doc.bufferViews = [
            gltf.BufferView(buffer=0, byteStride=4, byteLength=8),
            gltf.BufferView(buffer=0, byteOffset=8, byteLength=1),
            gltf.BufferView(buffer=0, byteOffset=9, byteLength=2),
        ]
        sparse = gltf.Sparse(
            count=1,
            indices=gltf.AccessorSparseIndices(
                bufferView=1, componentType=5121
            ),
            values=gltf.AccessorSparseValues(bufferView=2),
        )
        accessor = gltf.Accessor(
            bufferView=0,
            componentType=5120,
            normalized=True,
            type="VEC2",
            count=2,
            sparse=sparse,
        )
        doc.accessors.append(accessor)
        reader = GlbAccessor(SimpleNamespace(gltf=doc, buffer_bytes=blob))
        expected = np.array([[1, 0], [-1, 64 / 127]])
        np.testing.assert_allclose(reader.read(0), expected)
        accessor.bufferView = None
        expected[0] = 0
        np.testing.assert_allclose(reader.read(0), expected)

    def test_clamp_roundoff_at_zero_weight(self):
        attrs = {"POSITION": np.eye(3, dtype="f")}
        attrs["JOINTS_0"] = np.zeros((3, 4), "B")
        attrs["WEIGHTS_0"] = np.tile(np.array([1, -2e-16, 0, 0], "f"), (3, 1))
        (part,) = load(attrs).require("Body").primitives
        self.assertEqual(part.geometry.vertices[-3], 0)
        attrs["WEIGHTS_0"][0, 1] = -0.001
        with self.assertRaisesRegex(ValueError, "negative"):
            load(attrs)

    def test_invalid_indices_and_unpaired_skin(self):
        attrs = {"POSITION": np.eye(3, dtype="f")}
        with self.assertRaisesRegex(ValueError, "outside"):
            load(attrs, np.array([0, 1, 3], "I"))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            load(attrs, np.array([0, 1], "H"))
        attrs["JOINTS_0"] = np.zeros((3, 4), "B")
        with self.assertRaisesRegex(ValueError, "paired"):
            load(attrs)
