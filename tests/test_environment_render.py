"""Check indirect lighting in real PBR draws with known panoramas."""

import numpy as np
from kivyfn.three import (
    DirectionalShadowMap,
    EnvironmentMap,
    InstancedMesh3D,
    get_graphics_capabilities,
)
from kivyfn.three.math.vector import Vector3
from kivyfn.three.primitives import Cube
from test_pbr import PBRFixture


def constant(rgb):
    return EnvironmentMap(np.full((16, 32, 3), rgb, np.float32), resolution=32)


class EnvironmentRenderTests(PBRFixture):
    def setUp(self):
        super().setUp()
        self.stage.apply_uniform("light_intensity", 0)

    def mirror(self, panorama):
        self.mat.metallic_factor = 1
        self.mat.roughness_factor = 0.1
        self.stage.set_environment(EnvironmentMap(panorama, resolution=32))

    def test_diffuse_replaces_and_restores_analytic_lighting(self):
        self.stage.apply_uniform("ambient_color", [0.3, 0, 0])
        self.stage.apply_uniform("sky_specular", [0, 0, 1])
        analytic = self.draw()[32]
        env = constant([0.25, 0.5, 0.125])
        self.stage.set_environment(env)
        self.assertIs(self.stage.environment, env)
        # A rough white dielectric returns nearly all the incident light.
        np.testing.assert_allclose(self.draw()[32], [137, 188, 99], atol=6)
        self.stage.environment_intensity = 0
        self.check([0, 0, 0])
        self.stage.set_environment(None)
        self.assertIsNone(self.stage.environment)
        self.check(analytic)

    def test_metal_preserves_hdr_until_intensity_is_applied(self):
        self.mat.metallic_factor = 1
        self.mat.roughness_factor = 0.1
        self.stage.set_environment(constant([2, 0.5, 0.25]))
        self.stage.environment_intensity = 0.25
        # A pre-clipped red channel would be about 137 instead of 188.
        np.testing.assert_allclose(self.draw()[32], [188, 99, 71], atol=7)
        self.mat.occlusion_texture = self.texture(0, 255, 255)
        self.check([0, 0, 0])

    def test_rotation_samples_the_expected_longitude(self):
        panorama = np.zeros((16, 32, 3), np.float32)
        panorama[:, 12:20, 0] = 1  # +Z
        panorama[:, 20:28, 1] = 1  # +X
        panorama[:, 4:12, 2] = 1  # -X
        self.mirror(panorama)
        for angle, channel in ((0, 0), (90, 1), (-90, 2), (360, 0)):
            with self.subTest(angle=angle):
                self.stage.environment_rotation = angle
                rgb = self.draw()[32]
                self.assertEqual(rgb.argmax(), channel)
                self.assertGreater(rgb[channel], 210)

    def test_normal_map_reflects_sky_and_ground(self):
        panorama = np.zeros((16, 32, 3), np.float32)
        panorama[:5, :, 2] = 1
        panorama[-5:, :, 0] = 1
        self.mirror(panorama)
        # Tip the normal so the reflected view approaches each pole.
        self.mat.normal_texture = self.texture(128, 206, 229)
        self.assertGreater(self.draw()[32, 2], 200)
        self.mat.normal_texture = self.texture(128, 49, 229)
        self.assertGreater(self.draw()[32, 0], 200)

    def test_roughness_broadens_the_reflected_light(self):
        panorama = np.full((16, 32, 3), [0, 1, 0], np.float32)
        panorama[:, 14:18] = [1, 0, 0]
        self.mirror(panorama)
        sharp = self.draw()[32].astype(int)
        self.mat.roughness_factor = 1
        blurred = self.draw()[32].astype(int)
        self.assertGreater(sharp[0] - blurred[0], 50)
        self.assertGreater(blurred[1] - sharp[1], 30)

    def test_shadows_and_occlusion_affect_separate_contributions(self):
        # Red direct light, green emission and blue indirect light.
        self.stage.apply_uniform("light_intensity", 1)
        self.stage.apply_uniform("light_color", [1, 0, 0])
        self.mat.base_color_texture = self.texture(255, 255, 255)
        self.mat.normal_texture = self.texture(128, 128, 255)
        self.mat.metallic_roughness_texture = self.texture(0, 255, 0)
        self.mat.emissive_texture = self.texture(0, 128, 0)
        self.mat.emissive_factor = [1, 1, 1]
        self.mat.occlusion_texture = self.texture(255, 0, 0)
        cube = Cube(1, tags={"shadow_caster"})
        cube.set_translation(Vector3(0, 0, 2))
        self.scene.root.add_child(cube)
        env = constant([0, 0, 0.5])
        self.stage.set_environment(env)
        lit = self.draw()[32]
        self.assertGreater(lit[0], 140)
        self.assertGreater(lit[2], 175)
        shadows = DirectionalShadowMap(
            self.scene,
            self.stage,
            direction=Vector3(0, 0, -1),
            resolution=64,
            distance=3,
        )
        self.check([0, 128, lit[2]])
        self.stage.set_environment(None)
        self.check([0, 128, 0])
        self.stage.set_environment(env)
        self.check([0, 128, lit[2]])
        shadows.close()
        self.check(lit)
        self.mat.occlusion_texture = self.texture(0, 255, 255)
        self.check([lit[0], 128, 0])

    def test_instanced_and_regular_geometry_share_the_environment(self):
        caps = get_graphics_capabilities()
        if not caps.supports_instancing:
            self.skipTest(caps.reason)
        self.plane.set_translation(Vector3(-2, 0, 0))
        mesh = InstancedMesh3D(self.plane.geometry, self.mat, tags={"world"})
        mesh.add_instance(Vector3(2, 0, 0))
        self.scene.root.add_child(mesh)
        self.draw()
        self.stage.set_environment(constant([0, 0.5, 0]))
        row = self.draw()
        self.assertIsNone(mesh.render_error)
        self.assertGreater(row[15, 1], 175)
        np.testing.assert_allclose(row[15], row[48], atol=2)
