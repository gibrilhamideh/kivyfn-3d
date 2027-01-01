"""World-space displacement bounds for moving vertices."""

from unittest import TestCase
from unittest.mock import patch

from kivy.lang import Builder

from kivyfn.three import (
    LOD,
    Camera,
    InstancedMesh3D,
    InstancedModel3D,
    LODGroup3D,
    Material,
    Node3D,
    Shader,
    get_graphics_capabilities,
)
from kivyfn.three.assets import instanced_mesh
from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.math.vector import Vector3
from kivyfn.three.paths import THREE_SHADER_PATH
from kivyfn.three.primitives import Cube


class CullingMarginTests(TestCase):
    def setUp(self):
        bootstrap()
        self.box = Cube().geometry
        self.material = Material()

    def test_margin_is_opt_in_and_finite(self):
        with patch.object(instanced_mesh, "get_graphics_capabilities"):
            mesh = InstancedMesh3D(self.box, self.material)
            self.assertEqual(mesh.culling_margin, 0.0)
            with self.assertRaises(ValueError):
                InstancedMesh3D(self.box, self.material, culling_margin=1)
            for error, values in (
                (TypeError, (True, "1", None)),
                (ValueError, (-1, float("nan"), float("inf"))),
            ):
                for value in values:
                    with self.subTest(value=value), self.assertRaises(error):
                        InstancedMesh3D(
                            self.box,
                            self.material,
                            frustum_culling=True,
                            culling_margin=value,
                        )

    def stage(self, cube=False):
        caps = get_graphics_capabilities()
        if not caps.supports_instancing:
            self.skipTest(caps.reason)
        scene = Builder.load_string("Scene:")
        name = "depth-cube" if cube else "id"
        shader = Shader(name, THREE_SHADER_PATH / "passes" / name)
        self.addCleanup(shader.destroy)
        options = {"tags": {"test"}, "size": 64}
        if cube:
            stage = scene.create_texture_cube_stage(
                "test", shader, "shadow_map", **options
            )
            stage.view.position = Vector3.zero()
            stage.view.far = 20
            stage.apply_uniform("shadow_far", 20.0)
        else:
            camera = Camera(projection="orthographic", ortho_size=6)
            stage = scene.create_texture_2d_stage(
                "test", shader, "id_color", camera=camera, **options
            )
            self.addCleanup(camera.detach, stage.view)
        self.addCleanup(stage.target.texture.delete)
        self.addCleanup(scene.remove_stage, "test")
        self.addCleanup(scene.renderer.flush)
        self.addCleanup(scene.root.clear_children)
        return scene

    def test_scaled_parent_and_instance_keep_world_margin(self):
        scene = self.stage()
        parent = Node3D()
        scene.root.add_child(parent)
        for size in (None, 0.01, 8):
            mesh = InstancedMesh3D(
                self.box,
                self.material,
                tags={"test"},
                frustum_culling=True,
                cell_size=size,
                culling_margin=0.1,
            )
            parent.add_child(mesh)
            # Left edge of each box lies 0.09 or 0.11 past the frustum.
            for scale in (0.25, -4):
                parent.set_scale(Vector3(scale, 1, 1))
                mesh.clear_instances()
                inverse = Vector3(1 / scale, 1, 1)
                for x in (3.59, 3.61):
                    mesh.add_instance(Vector3(x / scale, 0, 0), scale=inverse)
                scene.renderer.flush()
                stats = scene.renderer.get_stats("test")
                self.assertEqual(stats.visible_instances, 1)
                self.assertEqual(stats.culled_instances, 1)
            parent.remove_child(mesh)

    def test_lod_size_and_picking_stay_rigid(self):
        scene = self.stage()
        group = LODGroup3D(
            [LOD.from_mesh(h, self.box, self.material) for h in (0.18, 0)],
            tags={"test"},
            frustum_culling=True,
            culling_margin=0.1,
        )
        scene.root.add_child(group)
        group.add_instance(Vector3(3.58, 0, 0))
        scene.renderer.flush()
        # A one-unit box covers 1/6 of the view, below the high threshold.
        stats = scene.renderer.get_stats("test")
        self.assertEqual(stats.lod_instances, (0, 1))
        ray = Vector3(3.04, 0, 5), Vector3(0, 0, -1)
        self.assertIsNone(group.raycast_instance(*ray))
        self.assertTrue(all(p.culling_margin == 0.1 for p in group.parts))

    def test_cube_seam_uses_each_face_plane_normal(self):
        scene = self.stage(cube=True)
        model = InstancedModel3D(
            LOD.from_mesh(0, self.box, self.material).blueprint,
            tags={"test"},
            frustum_culling=True,
            culling_margin=0.08,
        )
        scene.root.add_child(model)
        # Both reach +Z. The first is just 0.1 / sqrt(2) from the +X face.
        model.add_instances([[5, 0, 6.1], [5, 0, 6.2]])
        scene.renderer.flush()
        self.assertEqual(scene.renderer.get_stats("test").triangles, 36)
