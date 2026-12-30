"""CPU-only model preparation for instanced rigid blueprints."""

import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from kivyfn.three.animations.channel import AnimationChannel
from kivyfn.three.animations.clip import AnimationClip
from kivyfn.three.animations.library import AnimationLibrary
from kivyfn.three.animations.sampler import AnimationSampler
from kivyfn.three.assets.geometry import Geometry, MorphTarget
from kivyfn.three.assets.material import Material
from kivyfn.three.assets.model_parts import ModelPart, build_parts
from kivyfn.three.math.vector import Vector3
from kivyfn.three.parsers.glb import (
    GlbBlueprint,
    GlbNode,
    GlbPrimitive,
    GlbScene,
)
from kivyfn.three.parsers.obj import ObjAsset, ObjBlueprint


def triangle(indexed=True):
    return Geometry(
        fmt=[(b"v_pos", 3, "float")],
        vertices=np.eye(3, dtype=np.float32).ravel(),
        indices=np.arange(3 if indexed else 0, dtype=np.uint16),
    )


class ModelPartTests(unittest.TestCase):
    def setUp(self):
        self.material = Material(name="oak")
        self.g = triangle()
        self.face = GlbPrimitive("leaf", self.g, self.material)
        self.child = GlbNode("child", 1, primitives=[self.face], tags={"main"})
        self.root = GlbNode("root", 0, children=[self.child])
        self.child.parent = self.root
        self.scene = GlbScene("rigid", [self.root])
        self.glb = GlbBlueprint(scenes=[self.scene])
        self.glb.set_default_scene(self.scene)

    def test_nested_bake_mirror_attributes_and_immutable_source(self):
        data = np.zeros((3, 16), dtype=np.float32)
        data[:, :3] = np.eye(3)
        data[:, 3:6] = [1, 2, 3]
        data[:, 6:8] = [[0, 0], [0, 1], [1, 1]]
        data[:, 8:12] = [2, -1, 0, 1]
        data[:, 12:] = [1, 0.5, 0.7, 0.25]
        g = Geometry(
            fmt=[
                (b"v_pos", 3, "float"),
                (b"v_normal", 3, "float"),
                (b"v_uv", 2, "float"),
                (b"v_tangent", 4, "float"),
                (b"v_color", 4, "float"),
            ],
            vertices=data.ravel(),
            indices=self.g.indices,
            texture=object(),
            has_colors=True,
            has_tangents=True,
        )
        self.face.geometry = g
        g.vertices.flags.writeable = g.indices.flags.writeable = False
        a, b = self.root.transform, self.child.transform
        a.set_translation(Vector3(4, 0, -3))
        a.set_scale(Vector3(-1, 2, 0.5))
        a.rotate_by(65, Vector3(1, 1, 1))
        b.set_translation(Vector3(-2, 5, 3))
        b.rotate_by(30, Vector3(0, 0, 1))
        b.set_scale(Vector3(2, 3, 4))
        parent = a.matrix.values.copy()
        child = b.matrix.values.copy()
        self.child._counter = 7
        (part,) = build_parts(self.glb)
        self.assertIsInstance(part, ModelPart)
        self.assertEqual(part.name, "leaf")
        self.assertEqual(part.tags, frozenset({"main"}))
        self.child.tags.clear()
        self.assertIn("main", part.tags)
        with self.assertRaises(FrozenInstanceError):
            part.name = "other"
        result = part.geometry
        self.assertTrue(result.has_tangents and result.has_colors)
        self.assertIs(result.texture, g.texture)
        self.assertIsNot(result.fmt, g.fmt)
        self.assertFalse(np.shares_memory(result.vertices, g.vertices))
        self.assertFalse(np.shares_memory(result.indices, g.indices))
        self.assertEqual((self.root._counter, self.child._counter), (0, 7))
        np.testing.assert_array_equal(a.matrix.values, parent)
        np.testing.assert_array_equal(b.matrix.values, child)
        matrix = parent @ child
        linear = matrix[:3, :3]
        pos = data[:, :3] @ linear.T + matrix[:3, 3]
        normal = data[:, 3:6] @ np.linalg.inv(linear)
        tangent = data[:, 8:11] @ linear.T
        for direction in (normal, tangent):
            direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        rows = result.vertices.reshape(3, 16)
        np.testing.assert_allclose(rows[:, :3], pos, atol=1e-6)
        np.testing.assert_allclose(rows[:, 3:6], normal, atol=1e-6)
        np.testing.assert_array_equal(rows[:, 6:8], data[:, 6:8])
        np.testing.assert_allclose(rows[:, 8:11], tangent, atol=1e-6)
        np.testing.assert_array_equal(rows[:, 11], -data[:, 11])
        np.testing.assert_array_equal(rows[:, 12:], data[:, 12:])
        np.testing.assert_allclose(tuple(result.bounds.min), pos.min(axis=0))

    def test_adjacent_primitives_share_one_copy_in_depth_first_order(self):
        first = GlbPrimitive("first", self.g, self.material)
        self.root.primitives.append(first)
        self.root.tags.add("main")
        self.child.transform.set_translation(Vector3.one())
        other = GlbPrimitive("barrier", self.g, Material(name="oak"))
        self.child.primitives.append(other)
        last = GlbNode("last", 2, primitives=[self.face], tags={"main"})
        self.scene.roots.append(last)
        parts = build_parts(self.glb)
        self.assertIsInstance(parts, tuple)
        self.assertEqual([p.name for p in parts], ["first", "barrier", "leaf"])
        a, b, c = parts
        self.assertIsNot(a.material, self.material)
        self.assertIsNot(a.material, b.material)
        self.assertIs(a.material, c.material)
        a.material.base_color[0] = 0.25
        self.assertNotEqual(a.material.base_color, self.material.base_color)
        g = a.geometry
        np.testing.assert_array_equal(g.get_positions()[:3], np.eye(3))
        np.testing.assert_array_equal(g.get_positions()[3:], np.eye(3) + 1)
        np.testing.assert_array_equal(g.indices, np.arange(6))
        self.assertEqual(g.indices.dtype, np.uint16)
        a, b, c = build_parts(self.glb, new_material=False)
        self.assertIs(a.material, self.material)
        self.assertIs(b.material, other.material)
        self.assertIs(c.material, self.material)

    def test_glb_material_index_respects_edits_textures_and_copy_option(self):
        self.material.base_color_texture = object()
        self.face.material_index = 0
        second = GlbPrimitive(
            "next", self.g, self.material.copy(), material_index=0
        )
        self.child.primitives.append(second)
        (merged,) = build_parts(self.glb)
        self.assertEqual(merged.geometry.triangle_count, 2)
        self.assertIsNot(merged.material, self.material)
        self.assertIsNot(merged.material, second.material)
        a, b = build_parts(self.glb, new_material=False)
        self.assertIs(a.material, self.material)
        self.assertIs(b.material, second.material)

        for key, value in (
            ("roughness_factor", 0.75),
            ("base_color_texture", object()),
        ):
            second.material = self.material.copy(**{key: value})
            self.assertEqual(len(build_parts(self.glb)), 2)
        second.material = self.material.copy()
        second.material_index = 1
        self.assertEqual(len(build_parts(self.glb)), 2)
        second.material_index = self.face.material_index = None
        self.assertEqual(len(build_parts(self.glb)), 2)
        second.material_index = self.face.material_index = 0
        barrier = GlbPrimitive("other", self.g, Material(), material_index=1)
        self.child.primitives.insert(1, barrier)
        first, _, last = build_parts(self.glb)
        self.assertIsNot(first.material, last.material)
        self.child.primitives.pop(1)
        self.material.set_custom("tint", 0.5)
        second.material.set_custom("tint", 0.5)
        self.assertEqual(len(build_parts(self.glb)), 2)

    def test_obj_transform_and_merge_barriers(self):
        def asset(name, g):
            return ObjAsset(name, g, self.material)

        uv = triangle()
        uv.fmt.append((b"v_uv", 2, "float"))
        uv.vertices = np.zeros(15, dtype=np.float32)
        arrays = triangle(indexed=False)
        textured = triangle()
        textured.texture = object()
        items = [
            asset("a", self.g),
            asset("b", self.g),
            asset("c", textured),
            asset("d", self.g),
            asset("e", uv),
            asset("f", arrays),
            asset("g", arrays),
            asset("h", self.g),
        ]
        items[0].tag("water")
        items[-2].transform.set_translation(Vector3.one())
        obj = ObjBlueprint({item.name: item for item in items})
        parts = build_parts(obj)
        self.assertEqual([p.name for p in parts], list("abcdefh"))
        self.assertEqual(parts[0].tags, frozenset({"water"}))
        self.assertIs(parts[2].geometry.texture, textured.texture)
        baked = parts[-2].geometry
        self.assertEqual(baked.index_count, 0)
        np.testing.assert_array_equal(baked.get_positions()[3:], np.eye(3) + 1)
        with self.assertRaisesRegex(ValueError, "scene"):
            build_parts(obj, scene=0)

    def test_split_before_uint16_vertex_or_index_overflow(self):
        for rows, count in ((65532, 3), (3, 65532)):
            large = Geometry(
                fmt=self.g.fmt,
                vertices=np.zeros(rows * 3, dtype=np.float32),
                indices=np.resize(self.g.indices, count),
            )
            primitive = GlbPrimitive("large", large, self.material)
            self.child.primitives = [primitive, self.face, self.face]
            a, b = build_parts(self.glb)
            self.assertEqual(a.geometry.vertex_count, rows + 3)
            self.assertEqual(a.geometry.index_count, count + 3)
            self.assertEqual(a.geometry.indices[-1], rows + 2)
            self.assertEqual(b.geometry.triangle_count, 1)

    def test_scene_selection_checks_only_active_animation_targets(self):
        other = GlbNode("moving", 2, primitives=[self.face])
        scene = GlbScene("motion", [other])
        self.glb.scenes.append(scene)
        sampler = AnimationSampler((), "step", lambda a, b, t: a)
        channel = AnimationChannel(2, "translation", sampler)
        self.glb.animations = AnimationLibrary()
        self.glb.animations.add(AnimationClip("move", (channel,)))
        for selected in (None, 0, self.scene):
            self.assertEqual(len(build_parts(self.glb, selected)), 1)
        for selected in (1, scene):
            with self.assertRaisesRegex(ValueError, "animated"):
                build_parts(self.glb, selected)
        self.glb.set_default_scene(scene)
        with self.assertRaisesRegex(ValueError, "animated"):
            build_parts(self.glb)
        for invalid in (GlbScene(), -1, 2):
            with self.assertRaises(ValueError):
                build_parts(self.glb, invalid)
        parent = AnimationChannel(0, "scale", sampler)
        self.glb.animations.add(AnimationClip("grow", (parent,)))
        with self.assertRaisesRegex(ValueError, "animated"):
            build_parts(self.glb, self.scene)

    def test_reject_nonrigid_malformed_and_empty_models(self):
        unknown = Geometry(
            fmt=[(b"v_pos", 3, "float"), (b"custom", 1, "float")],
            vertices=np.zeros(12, dtype=np.float32),
        )
        for obj, attr, bad in (
            (self.root, "skin_index", 0),
            (self.child, "morph_weights", (0.0,)),
            (self.g, "has_skin", True),
            (self.g, "morph_targets", (MorphTarget(),)),
            (self.g, "mode", "lines"),
            (self.g, "indices", np.array([0, 1, 3], dtype=np.uint16)),
            (self.g, "vertices", np.full(9, np.nan, dtype=np.float32)),
            (self.g, "vertices", np.zeros(9, dtype=np.float64)),
            (self.face, "geometry", unknown),
            (self.root, "children", [self.root]),
            (self.scene, "roots", []),
        ):
            with self.subTest(attr=attr):
                old = getattr(obj, attr)
                setattr(obj, attr, bad)
                with self.assertRaises(ValueError):
                    build_parts(self.glb)
                setattr(obj, attr, old)
        self.face.material = None
        with self.assertRaises(TypeError):
            build_parts(self.glb)
        with self.assertRaises(TypeError):
            build_parts(object())
        with self.assertRaisesRegex(ValueError, "empty"):
            build_parts(ObjBlueprint())
        self.assertEqual(self.child._counter, 0)

    def test_invalid_transforms_without_normals(self):
        matrix = self.root.transform.matrix.values
        for row, col, value in (
            (1, 1, 0),
            (1, 0, np.inf),
            (3, 0, 1),
            (0, 3, np.nan),
        ):
            matrix[:] = np.eye(4)
            matrix[row, col] = value
            with self.assertRaisesRegex(ValueError, "transform"):
                build_parts(self.glb)
