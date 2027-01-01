"""Read back films, retained water and ripple normals from an actual stage."""

from functools import partial

import numpy as np
from test_pbr import PBRFixture

from kivyfn.three import PBRShader, RippleField, WetSurface
from kivyfn.three.math.vector import Vector3
from kivyfn.three.primitives import Plane


class SurfaceOptionTests(PBRFixture):
    def test_surface_binding_requires_opt_in(self):
        with self.assertRaises(ValueError):
            WetSurface().apply(self.stage)
        self.assertNotIn("kfn_water", self.stage.uniforms)
        with self.assertRaises(ValueError):
            PBRShader(planar_reflections=True)
        with self.assertRaises(TypeError):
            PBRShader(wet_surfaces=1)
        with self.assertRaises(TypeError):
            PBRShader(wet_surfaces=True, planar_reflections="yes")


class WetPBRTests(PBRFixture):
    shader_factory = partial(PBRShader, wet_surfaces=True)

    def setUp(self):
        super().setUp()
        self.water = WetSurface()
        self.stage.apply_uniform("light_intensity", 0)
        self.stage.apply_uniform("ambient_color", [1.0] * 3)

    def test_dry_default_and_film_restoration_on_a_wall(self):
        self.mat.base_color = [0.5, 0.25, 1.0, 1.0]
        dry = self.draw()
        np.testing.assert_allclose(dry[32], [188, 137, 255], atol=2)
        self.water.apply(self.stage)
        np.testing.assert_array_equal(self.draw(), dry)
        self.water.set_levels(1, 0)
        self.water.apply(self.stage)
        damp = self.draw()
        self.assertTrue(np.all(damp[32] < dry[32]))
        # Even at full retention a vertical face should carry only film.
        self.water.set_levels(1, 1)
        self.water.apply(self.stage, pooling=1)
        np.testing.assert_array_equal(self.draw(), damp)
        self.water.set_levels(0, 0)
        self.water.apply(self.stage)
        np.testing.assert_array_equal(self.draw(), dry)

    def _floor(self):
        self.plane.visible = False
        floor = Plane(4, 4, "xz", material=self.mat, tags={"world"})
        self.scene.root.add_child(floor)
        self.stage.view.ortho_size = 1
        self.stage.view.set_look_at(Vector3(0, 1, 3), Vector3.zero())
        self.stage.apply_uniform("ambient_color", [0.05] * 3)
        self.stage.apply_uniform("sky_specular", [0.5, 0.8, 1.0])
        self.water.set_levels(1, 1)

    def _pixels(self):
        self.draw()
        pixels = np.frombuffer(self.fbo.pixels, np.uint8).reshape(64, 64, 4)
        return pixels[:, :, :3].astype(int)

    def test_ripples_disturb_only_the_reflected_region_and_expire(self):
        self._floor()
        self.water.apply(self.stage)
        film = self._pixels()
        self.water.apply(self.stage, pooling=1)
        still = self._pixels()
        self.assertFalse(np.array_equal(film, still))
        waves = RippleField(capacity=2, lifetime=1)
        waves.add([[0, 0, 0]], Vector3.zero())
        waves.tick(0.3)
        self.water.apply(self.stage, waves, pooling=1)
        first = self._pixels()
        self.assertGreater(np.abs(first - still).max(), 3)
        np.testing.assert_array_equal(first[:, :18], still[:, :18])
        waves.tick(0.4)
        self.water.apply(self.stage, waves, pooling=1)
        later = self._pixels()
        # As the wave expands and fades, the centre settles and its outer
        # edge disturbs pixels that the first wave did not reach.
        self.assertTrue(np.any(later[:, :18] != still[:, :18]))
        center = np.s_[30:34, 26:38]
        np.testing.assert_array_equal(later[center], still[center])
        self.water.apply(self.stage, pooling=1)
        np.testing.assert_array_equal(self._pixels(), still)
        waves.tick(0.4)
        self.water.apply(self.stage, waves, pooling=1)
        self.assertEqual(self.stage.uniforms["kfn_water"][3], 0)
        np.testing.assert_array_equal(self._pixels(), still)

    def test_smaller_ripple_field_replaces_all_live_slots(self):
        self._floor()
        self.water.apply(self.stage, pooling=1)
        still = self._pixels()
        waves = RippleField(capacity=8, lifetime=1)
        for x in (0.25, -0.25):
            waves.add([[x, 0, 0]], Vector3.zero())
            waves.tick(0.15)
        self.water.apply(self.stage, waves, pooling=1)
        both = self._pixels()
        self.assertTrue(np.any(both[:, :32] != still[:, :32]))
        single = RippleField(capacity=1, lifetime=1)
        single.add([[0.25, 0, 0]], Vector3.zero())
        single.tick(0.3)
        self.water.apply(self.stage, single, pooling=1)
        right = self._pixels()
        np.testing.assert_array_equal(right[:, :32], still[:, :32])
        np.testing.assert_array_equal(right[:, 32:], both[:, 32:])
        self.assertTrue(np.any(right != still))

    def test_invalid_binding_preserves_last_good_sample(self):
        self.water.set_levels(0.5, 1)
        self.water.apply(self.stage)
        before = self.draw()
        self.water.set_levels(1, 1)
        with self.assertRaises(TypeError):
            self.water.apply(self.stage, 3)
        with self.assertRaises(ValueError):
            self.water.apply(self.stage, RippleField(capacity=9))
        for value in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                self.water.apply(self.stage, pooling=value)
        self.assertEqual(self.stage.uniforms["kfn_water"], [0.5, 1, 0, 0])
        np.testing.assert_array_equal(self.draw(), before)
