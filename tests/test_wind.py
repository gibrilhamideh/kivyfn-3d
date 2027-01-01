"""Opt-in wind settings, uniform updates and stage budgets."""

import unittest
from math import inf, nan, tau
from types import SimpleNamespace
from unittest.mock import Mock, patch

from kivyfn.three import GraphicsCapabilityError, Material, PBRShader, WindZone
from kivyfn.three.math.vector import Vector3


def stage():
    fields = {}
    return SimpleNamespace(
        shader=PBRShader(wind=True),
        use_material=True,
        shadow_map=None,
        uniforms=fields,
        apply_uniform=Mock(side_effect=fields.__setitem__),
    )


class WindTests(unittest.TestCase):
    def test_opt_in_and_attribute_count(self):
        plain = PBRShader()
        self.assertNotIn("wind_flow", plain.vertex_source)
        self.assertEqual(plain.vertex_attributes, 4)
        self.assertEqual(PBRShader(wind=True).vertex_attributes, 5)
        both = PBRShader(vertex_colors=True, wind=True, max_joints=16)
        self.assertEqual(both.vertex_attributes, 7)
        with self.assertRaises(TypeError):
            PBRShader(wind="on")
        target = stage()
        target.use_material = False
        with self.assertRaises(ValueError):
            WindZone().apply(target, 0)
        target.shader, target.use_material = plain, True
        with self.assertRaises(ValueError):
            WindZone().apply(target, 0)
        target.apply_uniform.assert_not_called()

    @patch("kivyfn.three.render.skinning._vertex_vectors", return_value=128)
    def test_vertex_uniform_budget(self, _query):
        PBRShader(max_joints=27).require_capacity()
        PBRShader(wind=True, max_joints=26).require_capacity()
        with self.assertRaises(GraphicsCapabilityError):
            PBRShader(wind=True, max_joints=27).require_capacity()

    def test_material_defaults_dirty_and_copy(self):
        leaf = Material()
        self.assertEqual((leaf.wind_strength, leaf.bend_strength), (0, 0))
        changes = []
        leaf.bind(on_dirty=changes.append)
        leaf.wind_strength = 0.1
        leaf.bend_strength = 0.4
        self.assertEqual(changes, [leaf, leaf])
        copy = leaf.copy()
        self.assertEqual((copy.wind_strength, copy.bend_strength), (0.1, 0.4))
        self.assertEqual(leaf.copy(bend_strength=0).bend_strength, 0)
        with self.assertRaises(ValueError):
            leaf.wind_strength = -1
        with self.assertRaises(ValueError):
            leaf.bend_strength = -1

    def test_phase_direction_and_repeated_sample(self):
        zone = WindZone((3, -4), strength=0.5, speed=2)
        target = stage()
        zone.apply(target, 10 * tau + 0.5)
        flow = target.uniforms["wind_flow"]
        self.assertEqual(flow[:3], [0.6, -0.8, 0.5])
        self.assertAlmostEqual(flow[3], 1)
        target.apply_uniform.reset_mock()
        zone.apply(target, 10 * tau + 0.5)
        target.apply_uniform.assert_not_called()
        zone.apply(target, 1)
        target.apply_uniform.assert_called_once_with(
            "wind_flow", [0.6, -0.8, 0.5, 2.0]
        )

    def test_contact_segment_and_clear(self):
        target = stage()
        zone = WindZone(strength=0)
        a = Vector3(1, 0, -1)
        b = Vector3(1, 0, -3)
        zone.apply(target, 0, center=a, radius=0.5, trail=b)
        self.assertEqual(target.uniforms["wind_contact"], [1, 0, -1, 2])
        self.assertEqual(target.uniforms["wind_trail"], [0, 0, -2, 0.25])
        zone.apply(target, 0, center=a, trail=a)
        self.assertEqual(target.uniforms["wind_trail"], [0] * 4)
        zone.apply(target, 0)
        self.assertEqual(target.uniforms["wind_contact"], [0] * 4)

    def test_invalid_inputs_do_not_change_the_stage(self):
        for direction in ((0, 0), (nan, 1), (1, inf)):
            with self.assertRaises(ValueError):
                WindZone(direction)
        for value in (-1, nan, inf):
            with self.assertRaises(ValueError):
                WindZone(strength=value)
            with self.assertRaises(ValueError):
                WindZone(speed=value)
        with self.assertRaises(ValueError):
            WindZone(strength=1.5)
        target = stage()
        zone = WindZone()
        point = Vector3.zero()
        bad = Vector3(1, nan, 0)
        for radius in (0, -1, inf, nan):
            with self.assertRaises(ValueError):
                zone.apply(target, 0, center=point, radius=radius)
        with self.assertRaises(ValueError):
            zone.apply(target, nan)
        with self.assertRaises(ValueError):
            zone.apply(target, 0, center=bad)
        with self.assertRaises(ValueError):
            zone.apply(target, 0, trail=point)
        with self.assertRaises(ValueError):
            zone.apply(target, 0, center=point, trail=bad)
        target.apply_uniform.assert_not_called()
