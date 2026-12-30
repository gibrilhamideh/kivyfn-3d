"""Read back small, deterministic material samples from a real GL context."""

import unittest
from functools import partial
from math import pi

import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo
from kivy.graphics.opengl import glGetError
from kivy.lang import Builder

from kivyfn.three import (
    Camera,
    DirectionalShadowMap,
    EnvironmentMap,
    InstancedMesh3D,
    Material,
    Object3D,
    PBRShader,
    get_graphics_capabilities,
)
from kivyfn.three.assets.geometry import Geometry
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.graphics.gl.texture import Texture2D
from kivyfn.three.math.vector import Vector3
from kivyfn.three.primitives import Box, Cone, Cube, Cylinder, Plane, Sphere


class TangentTests(unittest.TestCase):
    def test_frames_point_toward_increasing_uv(self):
        meshes = [Box(), Cone(), Cube(), Cylinder(), Sphere()]
        for axis in ("xy", "xz", "yz"):
            meshes.extend([Plane(axis=axis), Plane(axis=axis, shape="circle")])
        for mesh in meshes:
            with self.subTest(mesh=mesh):
                g = mesh.geometry
                rows = g.vertices.reshape(-1, g.stride)
                faces = rows[g.indices.reshape(-1, 3)]
                edges = faces[:, 1:] - faces[:, :1]
                # A triangle collapsed at a sphere pole has no U derivative.
                a, b = edges[:, 0, :3], edges[:, 1, :3]
                valid = np.linalg.norm(np.cross(a, b), axis=1) > 1e-7
                uv = edges[valid, :, 6:8]
                basis = np.linalg.solve(uv, edges[valid, :, :3])
                frame = faces[valid]
                t = frame[:, :, 8:11]
                b = np.cross(frame[:, :, 3:6], t) * frame[:, :, 11:12]
                self.assertTrue(np.all((t * basis[:, :1]).sum(axis=2) > 0))
                self.assertTrue(np.all((b * basis[:, 1:]).sum(axis=2) > 0))


class PBRFixture(unittest.TestCase):
    shader_factory = PBRShader

    def setUp(self):
        bootstrap()
        self.scene = Builder.load_string("Scene:")
        self.scene.size = 64, 64
        camera = Camera(projection="orthographic", ortho_size=4)
        shader = self.shader_factory()
        self.stage = self.scene.create_screen_stage(
            "main", shader, camera=camera, tags={"world"}
        )
        self.addCleanup(camera.detach, self.stage.view)
        self.addCleanup(shader.destroy)
        self.addCleanup(self.scene.remove_stage, "main")
        self.addCleanup(self.scene.renderer.flush)
        self.addCleanup(self.scene.root.clear_children)
        self.stage.apply_uniform("light_direction", [0.0, 0.0, -1.0])
        self.stage.apply_uniform("light_color", [1.0] * 3)
        self.stage.apply_uniform("light_intensity", 1.0)
        self.stage.apply_uniform("ambient_color", [0.0] * 3)
        self.mat = Material(base_color=[1.0] * 4)
        self.plane = Plane(4, 4, "xy", material=self.mat, tags={"world"})
        self.scene.root.add_child(self.plane)
        self.fbo = Fbo(size=(64, 64), with_depthbuffer=True)
        with self.fbo:
            ClearColor(1, 0, 1, 1)
            ClearBuffers(clear_depth=True)
        self.fbo.add(self.scene.canvas)
        self.addCleanup(self.fbo.remove, self.scene.canvas)

    def texture(self, r, g, b):
        texture = Texture2D.from_rgba((r, g, b, 255))
        self.addCleanup(texture.delete)
        return texture

    def draw(self):
        self.scene.renderer.flush()
        self.fbo.ask_update()
        self.fbo.draw()
        pixels = np.frombuffer(self.fbo.pixels, np.uint8).reshape(64, 64, 4)
        self.assertEqual(glGetError(), 0)
        return pixels[32, :, :3]

    def check(self, expected):
        np.testing.assert_allclose(self.draw()[32], expected, atol=2)


def tinted(mesh, rgb):
    data = mesh.vertices.reshape(-1, mesh.stride)
    colors = np.broadcast_to(np.float32(rgb), (len(data), len(rgb)))
    return Geometry(
        fmt=[*mesh.fmt, (b"v_color", len(rgb), "float")],
        vertices=np.column_stack((data, colors)).ravel(),
        indices=mesh.indices,
        has_colors=True,
        has_tangents=mesh.has_tangents,
    )


class VertexColorTests(PBRFixture):
    shader_factory = partial(PBRShader, vertex_colors=True)

    def setUp(self):
        super().setUp()
        self.stage.apply_uniform("ambient_color", [1, 1, 1])
        self.stage.apply_uniform("light_intensity", 0)
        self.plane.set_translation(Vector3(-2, 0, 0))

    def test_color_modulates_linear_albedo_only(self):
        self.mat.base_color = [0.5, 1, 1, 1]
        self.mat.base_color_texture = self.texture(255, 128, 0)
        self.mat.emissive_factor = [0, 0, 0.25]
        geometry = tinted(self.plane.geometry, [0.5, 0.5, 0.0, 0.0])
        obj = Object3D(geometry, self.mat, tags={"world"})
        obj.set_translation(Vector3(2, 0, 0))
        self.scene.root.add_child(obj)
        for _ in range(2):
            row = self.draw()
            np.testing.assert_allclose(row[15], [188, 128, 137], atol=2)
            np.testing.assert_allclose(row[48], [137, 92, 137], atol=2)

    def test_instanced_tints_share_a_stage_with_plain_geometry(self):
        caps = get_graphics_capabilities()
        if not caps.supports_instancing:
            self.skipTest(caps.reason)
        geometry = tinted(self.plane.geometry, [0.0, 0.5, 1.0])
        mesh = InstancedMesh3D(geometry, self.mat, tags={"world"})
        mesh.add_instance(Vector3(2, 0, 0))
        self.scene.root.add_child(mesh)
        row = self.draw()
        self.assertIsNone(mesh.render_error)
        np.testing.assert_allclose(row[15], [255, 255, 255], atol=2)
        np.testing.assert_allclose(row[48], [0, 188, 255], atol=2)


class _HalfLightShader(PBRShader):
    @property
    def fragment_source(self):
        main = """
        void main() {
            vec3 color = pbrLighting(pbrBaseColor(), surfaceNormal(),
                                     pbrFactors(), pbrVisibility());
            gl_FragColor = vec4(toSRGB(0.5 * color + pbrEmission()), 1.0);
        }
        """
        return self.fragment_library + main


class FragmentLibraryTests(PBRFixture):
    shader_factory = partial(_HalfLightShader, vertex_colors=True)

    def test_custom_main_survives_environment_and_shadow_relinks(self):
        self.plane.visible = False
        geometry = tinted(self.plane.geometry, [0.5, 1, 1])
        obj = Object3D(geometry, self.mat, tags={"world"})
        self.scene.root.add_child(obj)
        self.mat.emissive_factor = [0, 0.25, 0]
        self.stage.apply_uniform("light_color", [1, 0, 0])
        self.stage.apply_uniform("ambient_color", [0, 0, 0.5])
        lit = self.draw()[32]
        np.testing.assert_allclose(lit, [79, 137, 137], atol=2)
        sky = np.full((16, 32, 3), [0, 0, 1], np.float32)
        self.stage.set_environment(EnvironmentMap(sky, resolution=32))
        cube = Cube(1, tags={"shadow_caster"})
        cube.set_translation(Vector3(0, 0, 2))
        self.scene.root.add_child(cube)
        shadows = DirectionalShadowMap(
            self.scene,
            self.stage,
            direction=Vector3(0, 0, -1),
            resolution=64,
            distance=3,
        )
        self.addCleanup(shadows.close)
        np.testing.assert_allclose(self.draw()[32], [0, 137, 188], atol=5)
        self.stage.set_environment(None)
        self.check([0, 137, 137])
        shadows.close()
        self.check(lit)


class PBRTests(PBRFixture):
    def test_vertex_colors_opt_in(self):
        self.plane.visible = False
        geometry = tinted(self.plane.geometry, [0.0, 0.0, 0.0])
        obj = Object3D(geometry, self.mat, tags={"world"})
        self.scene.root.add_child(obj)
        self.stage.apply_uniform("light_intensity", 0)
        self.stage.apply_uniform("ambient_color", [1, 1, 1])
        self.check([255, 255, 255])

    def test_integer_inputs_bind_to_float_uniforms(self):
        self.stage.apply_uniform("ambient_color", [1, 1, 1])
        self.stage.apply_uniform("light_intensity", 0)
        self.mat.base_color = [1, 0, 0, 1]
        self.mat.emissive_factor = [0, 1, 0]
        self.check([255, 255, 0])
        self.stage.apply_uniform("ambient_color", [0, 0, 0])
        self.stage.apply_uniform("light_color", [1, 0, 0])
        self.stage.apply_uniform("light_direction", [0, 0, -2])
        self.stage.apply_uniform("light_intensity", 2)
        self.assertGreater(self.draw()[32, 0], 175)

    def test_srgb_textures_and_linear_factors(self):
        self.stage.apply_uniform("light_intensity", 0.0)
        self.stage.apply_uniform("ambient_color", [1.0] * 3)
        self.mat.base_color_texture = self.texture(128, 8, 255)
        self.check([128, 8, 255])
        self.mat.base_color = [0.5, 0.5, 0.25, 1.0]
        self.check([92, 4, 137])
        self.mat.base_color_texture = None
        self.check([188, 188, 137])
        self.stage.apply_uniform("ambient_color", [0.0] * 3)
        self.mat.emissive_texture = self.texture(255, 128, 8)
        self.mat.emissive_factor = [0.25, 0.5, 0.5]
        self.check([137, 92, 4])

    def test_ggx_normal_incidence_and_packed_maps(self):
        # At normal incidence the geometry term is one and Fresnel is F0.
        self.mat.base_color = [0.4, 0.2, 0.1, 1.0]
        self.mat.metallic_factor = 1.0
        self.mat.metallic_roughness_texture = self.texture(19, 128, 255)
        linear = np.array([0.4, 0.2, 0.1]) / (4 * pi * (128 / 255) ** 4)
        self.check(255 * (1.055 * linear ** (1 / 2.4) - 0.055))
        self.mat.metallic_roughness_texture = self.texture(244, 255, 0)
        dielectric = self.draw()[32]
        self.mat.metallic_roughness_texture = None
        self.mat.metallic_factor = 0.0
        self.check(dielectric)
        self.mat.roughness_factor = 0.5
        self.assertTrue(np.all(self.draw()[32] > dielectric))

    def test_occlusion_only_attenuates_ambient(self):
        direct = self.draw()[32]
        self.mat.occlusion_texture = self.texture(128, 0, 255)
        self.check(direct)
        self.stage.apply_uniform("light_intensity", 0.0)
        self.stage.apply_uniform("ambient_color", [1.0] * 3)
        self.check([188] * 3)

    def test_sky_reflection_is_optional_and_occluded(self):
        self.stage.apply_uniform("light_intensity", 0)
        self.mat.metallic_factor = 1.0
        self.check([0, 0, 0])
        self.stage.apply_uniform("sky_specular", [1, 0, 0])
        red, green, blue = self.draw()[32]
        self.assertGreater(red, 30)
        self.assertEqual((green, blue), (0, 0))
        self.mat.occlusion_texture = self.texture(0, 255, 255)
        self.check([0, 0, 0])

    def test_normal_map_requires_tangents(self):
        direct = self.draw()[32]
        self.mat.normal_texture = self.texture(255, 128, 128)
        self.assertTrue(np.all(self.draw()[32] < direct / 2))
        self.plane.visible = False
        plain = Plane(4, 4, "xy", with_tangents=False, tags={"world"})
        plain.set_material(self.mat)
        self.scene.root.add_child(plain)
        self.check(direct)

    def test_mirrored_instance_preserves_bitangent(self):
        caps = get_graphics_capabilities()
        if not caps.supports_instancing:
            self.skipTest(caps.reason)
        self.stage.apply_uniform("light_direction", [0.0, -1.0, -0.2])
        self.mat.normal_texture = self.texture(128, 230, 204)
        self.plane.set_translation(Vector3(-2, 0, 0))
        mesh = InstancedMesh3D(self.plane.geometry, self.mat, tags={"world"})
        mesh.add_instance(Vector3(2, 0, 0), scale=Vector3(-1, 1, 1))
        self.scene.root.add_child(mesh)
        row = self.draw()
        self.assertIsNone(mesh.render_error)
        self.assertGreater(row[15, 0], 100)
        np.testing.assert_allclose(row[15], row[48], atol=2)

    def test_textured_shadow_preserves_ambient_and_emission(self):
        self.mat.base_color_texture = self.texture(255, 0, 0)
        self.mat.normal_texture = self.texture(128, 128, 255)
        self.mat.occlusion_texture = self.texture(255, 0, 0)
        self.mat.metallic_roughness_texture = self.texture(0, 255, 0)
        self.mat.emissive_texture = self.texture(0, 128, 0)
        self.mat.emissive_factor = [1.0] * 3
        self.stage.apply_uniform("ambient_color", [0.1] * 3)
        cube = Cube(1, tags={"shadow_caster"})
        cube.set_translation(Vector3(0, 0, 2))
        self.scene.root.add_child(cube)
        lit = self.draw()[32]
        self.assertGreater(lit[0], 150)
        shadows = DirectionalShadowMap(
            self.scene,
            self.stage,
            direction=Vector3(0, 0, -1),
            resolution=64,
            distance=4,
        )
        self.check([89, 128, 0])
        shadows.close()
        self.check(lit)
