"""Projection coordinates, bounded eviction and shader options."""

from types import SimpleNamespace
from unittest import TestCase

from kivyfn.three import DecalField, PBRShader
from kivyfn.three.math.vector import Vector3


class DecalTests(TestCase):
    def setUp(self):
        values = {}
        self.stage = SimpleNamespace(
            shader=SimpleNamespace(decals=True),
            uniforms=values,
            apply_uniform=values.__setitem__,
        )
        self.field = DecalField(2, lifetime=3, fade=1)

    def test_coordinates(self):
        center = Vector3(2, 3, 5)
        for face in (Vector3(1, 2, 1), Vector3(0, 0, -1)):
            self.field.add(center, normal=face, width=2, length=4, kind=7)
        center.x = 0
        self.field.apply(self.stage)
        rows = self.stage.uniforms["kfn_decals"]
        self.assertEqual(len(rows), 64)
        for i in (0, 4):
            pos, u, v, n = rows[i : i + 4]
            self.assertEqual(pos, [2, 3, 5, 5.01])
            self.assertEqual((u[3], v[3], n[3]), (0.1, 7, 3))
            a, b, c = (Vector3(*r[:3]) for r in (u, v, n))
            self.assertAlmostEqual(a.length, 0.5)
            self.assertAlmostEqual(b.length, 0.25)
            self.assertAlmostEqual(a.cross(b).dot(c), 0.125)

    def test_eviction_fade_and_expiry(self):
        for x in range(3):
            self.field.add(Vector3(x, 0, 0), width=1, length=1)
            self.field.tick(1)
        self.field.apply(self.stage)
        values = self.stage.uniforms
        rows = values["kfn_decals"]
        self.assertEqual((rows[0][0], rows[4][0]), (1, 2))
        self.field.tick(0.5)
        self.field.apply(self.stage)
        self.assertIs(values["kfn_decals"], rows)
        self.assertEqual(values["kfn_decal_clock"], [0.5, 1])
        for _ in range(90):
            self.field.tick(1 / 60)
        self.field.apply(self.stage)
        self.assertEqual(values["kfn_decal_count"], 0)

    def test_invalid_inputs(self):
        for cap in (False, 0, 17):
            with self.assertRaises(ValueError):
                DecalField(cap)
        with self.assertRaises(ValueError):
            self.field.tick(-0.1)
        for args in (
            dict(normal=Vector3.zero()),
            dict(depth=0),
            dict(kind=-1),
            dict(forward=Vector3(0, 1, 0)),
        ):
            with self.assertRaises(ValueError):
                self.field.add(Vector3.zero(), width=1, length=1, **args)
        self.assertEqual(self.field.active_count, 0)

    def test_opt_in(self):
        self.stage.shader.decals = False
        with self.assertRaises(ValueError):
            self.field.apply(self.stage)
        self.assertNotIn(
            "uniform int kfn_decal_count", PBRShader().fragment_source
        )
        shader = PBRShader(decals=True, wet_surfaces=True)
        self.assertIn("uniform vec4 kfn_decals[64]", shader.fragment_source)
        self.assertIn("float decalCoverage", shader.fragment_library)
