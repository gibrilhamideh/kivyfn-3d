"""Exercise GPU wind and contact in the visible and shadow passes."""

from functools import partial

import numpy as np
from test_pbr import PBRFixture, tinted

from kivyfn.three import (
    DirectionalShadowMap,
    InstancedMesh3D,
    Material,
    Object3D,
    PBRShader,
    WindZone,
    get_graphics_capabilities,
)
from kivyfn.three.math.vector import Vector3
from kivyfn.three.primitives import Plane


class WindRenderTests(PBRFixture):
    shader_factory = partial(PBRShader, wind=True, vertex_colors=True)

    def setUp(self):
        super().setUp()
        # A six-pixel-wide blade on a white receiver. Paint the two top
        # vertices with full flexibility and pin the two at its base.
        self.plain = Plane(0.375, 2, "xy").geometry
        self.mesh = tinted(self.plain, [1, 1, 1, 0])
        rows = self.mesh.vertices.reshape(-1, self.mesh.stride)
        rows[:, -1] = rows[:, 1] > 0
        self.leaf = Material(
            base_color=[0, 1, 0, 1], wind_strength=0.7, bend_strength=0.6
        )

    def blade(self, x=0, mesh=None, material=None):
        obj = Object3D(
            mesh or self.mesh, material or self.leaf, tags={"world"}
        )
        obj.set_translation(Vector3(x, 0, 1))
        self.scene.root.add_child(obj)
        return obj

    def silhouette(self):
        self.draw()
        image = np.frombuffer(self.fbo.pixels, np.uint8).reshape(64, 64, 4)
        return image[:, :, 0] < 120

    def test_gust_moves_only_the_tip_and_replays_at_the_same_time(self):
        self.blade()
        wind = WindZone()
        tips = []
        for time in (0, 1, 3, 5, 0):
            wind.apply(self.stage, time)
            mask = self.silhouette()
            np.testing.assert_array_equal(
                np.flatnonzero(mask[16]), range(29, 35)
            )
            tip = np.flatnonzero(mask[47])
            self.assertTrue(tip.size)
            tips.append(tip.mean())
        self.assertGreater(np.ptp(tips), 4)
        self.assertEqual(tips[0], tips[-1])

    def test_contact_trail_and_release_without_ambient_wind(self):
        self.blade()
        calm = WindZone(strength=0)
        rest = self.silhouette()
        hit = Vector3(-0.5, 1, 1)
        calm.apply(self.stage, 0, center=hit, radius=1.5)
        pressed = self.silhouette()
        calm.apply(
            self.stage, 1, center=Vector3(-0.5, 1, 4), radius=1.5, trail=hit
        )
        trailing = self.silhouette()
        for mask in (pressed, trailing):
            np.testing.assert_array_equal(mask[16], rest[16])
        # A passing contact folds the blade down and away from its center.
        hit_y, hit_x = np.nonzero(pressed)
        tail_y, tail_x = np.nonzero(trailing)
        self.assertLess(hit_y.max(), tail_y.max())
        self.assertLess(tail_y.max(), 47)
        self.assertGreater(hit_x.mean(), tail_x.mean())
        self.assertGreater(tail_x.mean(), 31.5)
        calm.apply(self.stage, 2)
        np.testing.assert_array_equal(self.silhouette(), rest)

    def test_late_shadow_map_tracks_the_visible_silhouette(self):
        blade = self.blade()
        blade.tag("shadow_caster")
        wind = WindZone()
        wind.apply(self.stage, 1)
        first = self.silhouette()
        wind.apply(self.stage, 5, center=Vector3(-0.5, 1, 1), radius=1.5)
        second = self.silhouette()
        self.assertGreater(np.count_nonzero(first ^ second), 80)

        # Draw only the shadow. Its orthographic projection matches the
        # viewing direction. Allow a few boundary pixels for PCF filtering.
        blade.untag("world")
        shadows = DirectionalShadowMap(
            self.scene,
            self.stage,
            direction=Vector3(0, 0, -1),
            distance=2,
            resolution=256,
        )
        self.addCleanup(shadows.close)
        self.assertLess(np.count_nonzero(self.silhouette() ^ second), 16)
        wind.apply(self.stage, 1)
        self.assertLess(np.count_nonzero(self.silhouette() ^ first), 16)

    def test_unpainted_and_rigid_neighbors_stay_still(self):
        self.blade(-1.3)
        self.blade(-0.45, self.plain)
        self.blade(0.45, tinted(self.plain, [1, 1, 1]))
        self.blade(1.3, material=Material(base_color=[0, 1, 0, 1]))
        still = self.silhouette()
        WindZone().apply(self.stage, 3, center=Vector3(2, 1, 1), radius=6)
        moved = self.silhouette()
        self.assertFalse(np.array_equal(moved[:, :18], still[:, :18]))
        np.testing.assert_array_equal(moved[:, 18:], still[:, 18:])

    def test_local_contact_uses_instance_world_positions(self):
        caps = get_graphics_capabilities()
        if not caps.supports_instancing:
            self.skipTest(caps.reason)
        left = self.blade(-1)
        right = self.blade(1)
        calm = WindZone(strength=0)
        rest = self.silhouette()
        calm.apply(self.stage, 0, center=Vector3(-0.5, 1, 1), radius=1.2)
        expected = self.silhouette()
        np.testing.assert_array_equal(expected[:, 32:], rest[:, 32:])
        self.assertFalse(np.array_equal(expected, rest))
        left.visible = right.visible = False
        group = InstancedMesh3D(self.mesh, self.leaf, tags={"world"})
        group.set_translation(Vector3(0, 0, 1))
        for x in (-1, 1):
            group.add_instance(Vector3(x, 0, 0))
        self.scene.root.add_child(group)
        np.testing.assert_array_equal(self.silhouette(), expected)
        self.assertIsNone(group.render_error)
