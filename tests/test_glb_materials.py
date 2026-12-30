"""Check glTF cutout properties and the decoded alpha of an embedded PNG."""

import unittest
from io import BytesIO
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pygltflib as gltf
from PIL import Image

from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.parsers.glb import GlbParser


def load_materials(*materials, image=b""):
    """Instantiate one GLB triangle per material using shared UVs."""
    blob = pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    blob += pack("<6f", 0, 0, 1, 0, 0, 1)
    doc = gltf.GLTF2(scene=0, materials=list(materials))
    doc.scenes = [gltf.Scene(nodes=[0])]
    doc.nodes = [gltf.Node(mesh=0)]
    attrs = gltf.Attributes(POSITION=0, TEXCOORD_0=1)
    parts = [
        gltf.Primitive(attributes=attrs, material=i)
        for i in range(len(materials))
    ]
    doc.meshes = [gltf.Mesh(primitives=parts)]
    doc.accessors = [
        gltf.Accessor(
            bufferView=0,
            componentType=5126,
            count=3,
            type="VEC3",
            min=[0, 0, 0],
            max=[1, 1, 0],
        ),
        gltf.Accessor(bufferView=1, componentType=5126, count=3, type="VEC2"),
    ]
    doc.bufferViews = [
        gltf.BufferView(buffer=0, byteLength=36),
        gltf.BufferView(buffer=0, byteOffset=36, byteLength=24),
    ]
    if image:
        view = gltf.BufferView(buffer=0, byteOffset=60, byteLength=len(image))
        doc.bufferViews.append(view)
        doc.images = [gltf.Image(bufferView=2, mimeType="image/png")]
        doc.textures = [gltf.Texture(source=0)]
        blob += image
    doc.buffers = [gltf.Buffer(byteLength=len(blob))]
    doc.set_binary_blob(blob)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "leaves.glb"
        doc.save_binary(path)
        model = GlbParser.parse(path).instantiate()
    return [part.material for part in model.root.walk(filter="renderables")]


class GlbMaterialTests(unittest.TestCase):
    def test_modes_and_cutoff_defaults(self):
        plain, blend, default, zero, both = load_materials(
            gltf.Material(),
            gltf.Material(alphaMode="BLEND", alphaCutoff=0.7),
            gltf.Material(alphaMode="MASK"),
            gltf.Material(alphaMode="MASK", alphaCutoff=0.0),
            gltf.Material(doubleSided=True),
        )
        for mat in (plain, blend):
            self.assertEqual(mat.alpha_mode, "opaque")
            self.assertFalse(mat.double_sided)
        self.assertEqual(default.alpha_mode, "mask")
        self.assertEqual(default.alpha_cutoff, 0.5)
        self.assertEqual(zero.alpha_cutoff, 0.0)
        self.assertEqual(both.alpha_mode, "opaque")
        self.assertTrue(both.double_sided)

    def test_embedded_alpha_and_material_copy(self):
        image = Image.new("RGBA", (2, 1))
        image.putdata([(20, 50, 10, 0), (30, 70, 40, 185)])
        png = BytesIO()
        image.save(png, "PNG")
        pbr = gltf.PbrMetallicRoughness(
            baseColorFactor=[1, 1, 1, 0.75],
            baseColorTexture=gltf.TextureInfo(index=0),
        )
        leaf = gltf.Material(
            pbrMetallicRoughness=pbr,
            alphaMode="MASK",
            alphaCutoff=0.3,
            doubleSided=True,
        )
        upload = Texture2D.from_pixels
        with patch.object(Texture2D, "from_pixels", wraps=upload) as spy:
            (mat,) = load_materials(leaf, image=png.getvalue())
        self.addCleanup(mat.base_color_texture.delete)
        self.assertEqual(spy.call_args.kwargs["pixels"], image.tobytes())
        self.assertEqual(mat.base_color[3], 0.75)
        self.assertEqual(mat.alpha_mode, "mask")
        self.assertEqual(mat.alpha_cutoff, 0.3)
        self.assertTrue(mat.double_sided)
