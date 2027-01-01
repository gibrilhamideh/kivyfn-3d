"""Test animation and skin bindings from a small, actual GLB file."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pygltflib as gltf
from kivy.lang import Builder

from kivyfn.three.bootstrap import bootstrap
from kivyfn.three.math.vector import Vector3
from kivyfn.three.parsers.glb import GlbParser


class Rig:
    """A centimeter rig, two skinned objects and two rigid props."""

    def __init__(self):
        self.data = bytearray()
        self.doc = doc = gltf.GLTF2(scene=0)
        doc.scenes = [gltf.Scene(nodes=[0]), gltf.Scene(nodes=[0])]
        node = gltf.Node
        doc.nodes = [
            node(name="Rig", scale=[0.01] * 3, children=[1, 4, 6]),
            node(name="Hips", translation=[0, 100, 0], children=[2]),
            node(name="Hand", translation=[50, 0, 0], children=[3]),
            node(name="Torch", translation=[5, 0, 0], mesh=2),
            node(
                name="Body",
                translation=[56, 0, 0],
                mesh=0,
                skin=0,
                children=[5],
            ),
            node(name="Sleeve", mesh=1, skin=0),
            node(name="Pack", translation=[0, 20, 0], mesh=2),
        ]
        attrs = gltf.Attributes(
            POSITION=self.add([[0, 0, 0], [0, 1, 0], [1, 0, 0]]),
            NORMAL=self.add([[0, 0, 1]] * 3),
            JOINTS_0=self.add([[0, 1, 0, 0]] * 3, u8=True),
            WEIGHTS_0=self.add([[0.5, 0.5, 0, 0]] * 3),
        )
        part = gltf.Primitive(attributes=attrs)
        plain = gltf.Primitive(attributes=gltf.Attributes(POSITION=0))
        doc.meshes = [
            gltf.Mesh(primitives=[part, part]),
            gltf.Mesh(primitives=[part]),
            gltf.Mesh(primitives=[plain]),
        ]
        # Hand comes before hips in the palette. The shared accessor has
        # one extra matrix. The skin only uses its own number of joints.
        mats = np.repeat(np.eye(4)[None], 3, axis=0)
        mats[:2, :3, :3] *= 100
        mats[:2, 1, 3] = -100
        mats[0, 0, 3] = -50
        accessor = self.add(mats.transpose(0, 2, 1).reshape(3, 16))
        doc.skins = [gltf.Skin(joints=[2, 1], inverseBindMatrices=accessor)]

    def add(self, rows, u8=False):
        array = np.asarray(rows, dtype="u1" if u8 else "<f4")
        array = array.reshape(len(array), -1)
        offset = len(self.data)
        self.data.extend(array.tobytes())
        index = len(self.doc.accessors)
        view = gltf.BufferView(
            buffer=0, byteOffset=offset, byteLength=array.nbytes
        )
        self.doc.bufferViews.append(view)
        kind = {1: "SCALAR", 3: "VEC3", 4: "VEC4", 16: "MAT4"}
        accessor = gltf.Accessor(
            bufferView=index,
            count=len(array),
            componentType=5121 if u8 else 5126,
            type=kind[array.shape[1]],
        )
        self.doc.accessors.append(accessor)
        return index

    def track(self, times, values, mode="LINEAR", path="translation", node=2):
        target = gltf.AnimationChannelTarget(node=node, path=path)
        channel = gltf.AnimationChannel(target=target, sampler=0)
        sampler = gltf.AnimationSampler(
            input=self.add(times), output=self.add(values), interpolation=mode
        )
        self.doc.animations.append(
            gltf.Animation(name="Play", channels=[channel], samplers=[sampler])
        )

    def load(self):
        self.doc.buffers = [gltf.Buffer(byteLength=len(self.data))]
        self.doc.set_binary_blob(bytes(self.data))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rig.glb"
            self.doc.save_binary(path)
            return GlbParser.parse(path)


class GlbRigTests(unittest.TestCase):
    def mount(self, instance):
        bootstrap()
        layout = Builder.load_string("FloatLayout:\n    Scene:\n")
        scene = layout.children[0]
        scene.root.add_child(instance.root)
        scene.renderer.flush()
        return scene.renderer

    def test_skin_shared_by_nested_owners_and_extra_bind_matrix(self):
        blueprint = Rig().load()
        a = blueprint.instantiate()
        b = blueprint.instantiate(1)
        (model,) = a.root.skinned_models()
        (copy,) = b.root.skinned_models()
        self.assertIsNot(model.skin, copy.skin)
        self.assertEqual(len(model.skinned_meshes), 3)
        self.assertEqual(model.skin.skeleton.bone_indices, (0, 1, 2))
        np.testing.assert_array_equal(model.skin.joint_bone_indices, [2, 1])
        self.mount(a)
        self.assertEqual(len(model.skin.inverse_bind_matrices), 2)
        for mesh in model.skinned_meshes:
            # The owner's translation cancels before the GPU skin transform.
            world = mesh.world_matrix.values @ mesh.skin_palette.array
            np.testing.assert_allclose(world[0], np.eye(4), atol=1e-6)
            np.testing.assert_allclose(world[1], np.eye(4), atol=1e-6)

    def test_joint_animation_drives_both_skins_and_rigid_attachment(self):
        rig = Rig()
        rig.doc.skins.append(rig.doc.skins[0])
        rig.doc.nodes[5].skin = 1
        rig.track([0, 1], [[50, 0, 0], [100, 0, 0]])
        instance = rig.load().instantiate()
        renderer = self.mount(instance)
        torch = instance.by_gltf_index[3]
        self.assertAlmostEqual(torch.world_position.x, 0.55)
        action = instance.animations.create("Play")
        action.time = 0.5
        action.update()
        renderer.flush()
        self.assertAlmostEqual(torch.world_position.x, 0.8)
        models = instance.root.skinned_models()
        self.assertEqual([len(m.skinned_meshes) for m in models], [2, 1])
        for model in models:
            self.assertAlmostEqual(model.skin.skin_array[0, 0, 3], 0.25)

    def test_direct_pose_and_animated_sibling_stay_independent(self):
        rig = Rig()
        rig.track([0, 1], [[0, 20, 0], [0, 40, 0]], node=6)
        instance = rig.load().instantiate()
        renderer = self.mount(instance)
        (model,) = instance.root.skinned_models()
        self.assertEqual(model.skin.bone_count, 3)
        model.set_joint_translation(0, Vector3(70, 0, 0))
        instance.sync_attachments()
        action = instance.animations.create("Play")
        action.time = 0.5
        action.update()
        renderer.flush()
        torch, pack = (instance.by_gltf_index[k] for k in (3, 6))
        self.assertAlmostEqual(torch.world_position.x, 0.75)
        self.assertAlmostEqual(pack.world_position.y, 0.3)

    def test_joint_outside_scene_and_duplicate_joint(self):
        rig = Rig()
        rig.doc.scenes[0].nodes = [4]
        rig.doc.nodes[0].children.remove(4)
        with self.assertRaisesRegex(ValueError, "outside scene"):
            rig.load().instantiate()
        rig.doc.skins[0].joints = [1, 1]
        with self.assertRaisesRegex(ValueError, "Duplicate joints"):
            rig.load()

    def test_invalid_bind_shape_and_insufficient_matrices(self):
        rig = Rig()
        rig.doc.skins[0].inverseBindMatrices = 0
        with self.assertRaisesRegex(ValueError, "MAT4"):
            rig.load()
        matrix = np.eye(4).reshape(1, 16)
        rig.doc.skins[0].inverseBindMatrices = rig.add(matrix)
        with self.assertRaisesRegex(ValueError, "Missing inverseBindMatrices"):
            rig.load()
        matrix[0, 3] = 1
        invalid = rig.add(np.repeat(matrix, 2, axis=0))
        rig.doc.skins[0].inverseBindMatrices = invalid
        with self.assertRaisesRegex(ValueError, "Invalid inverseBindMatrices"):
            rig.load()

    def test_non_joint_helper_is_kept_in_bone_space(self):
        rig = Rig()
        rig.doc.nodes[1].children = [7]
        helper = gltf.Node(name="Pivot", translation=[0, 20, 0], children=[2])
        rig.doc.nodes.append(helper)
        rig.track([0, 1], [[0, 20, 0], [0, 40, 0]], node=7)
        instance = rig.load().instantiate()
        renderer = self.mount(instance)
        (model,) = instance.root.skinned_models()
        self.assertEqual(model.skin.skeleton.bone_indices, (0, 1, 7, 2))
        action = instance.animations.create("Play")
        action.time = 0.5
        action.update()
        renderer.flush()
        torch = instance.by_gltf_index[3]
        self.assertAlmostEqual(torch.world_position.y, 1.3, places=6)
        self.assertAlmostEqual(model.skin.skin_array[0, 1, 3], 0.3, places=6)

    def test_step_boundary_delayed_start_and_duplicate_clip_names(self):
        rig = Rig()
        rig.track([1, 2, 3], [[x, 0, 0] for x in (50, 60, 70)], "STEP")
        rig.track([0, 1], [[50, 0, 0], [100, 0, 0]])
        clips = rig.load().animations
        self.assertEqual(clips.names(), ["Play", "Play.001"])
        (channel,) = clips.require("Play").channels
        sample = channel.sampler.sample
        self.assertEqual(channel.sampler.duration, 3)
        self.assertEqual(sample(0).x, 50)
        self.assertEqual(sample(1.99).x, 50)
        self.assertEqual(sample(2).x, 60)
        self.assertEqual(sample(4).x, 70)

    def test_cubic_vectors_and_rotation_keep_unnormalized_tangents(self):
        rig = Rig()
        rig.track(
            [0, 2], [[x, 0, 0] for x in (0, 1, 8, 4, 3, 0)], "CUBICSPLINE"
        )
        zero = [0, 0, 0, 0]
        q = [0, 0, 0, 1]
        rows = [zero, q, [4, 0, 0, 0], zero, q, zero]
        rig.track([0, 2], rows, "CUBICSPLINE", "rotation")
        clips = rig.load().animations
        (a,) = clips.require("Play").channels
        (b,) = clips.require("Play.001").channels
        self.assertEqual(a.sampler.interpolation, "cubic_spline")
        self.assertEqual(a.sampler.sample(1).x, 3)
        self.assertEqual(a.sampler.sample(-1).x, 1)
        self.assertEqual(a.sampler.sample(2).x, 3)
        value = b.sampler.sample(1)
        self.assertAlmostEqual(value.x, 2**-0.5)
        self.assertAlmostEqual(value.w, 2**-0.5)

    def test_invalid_times_and_incomplete_tangents(self):
        rig = Rig()
        rig.track([0, 0], [[50, 0, 0], [100, 0, 0]])
        with self.assertRaisesRegex(ValueError, "Key times"):
            rig.load()
        rig = Rig()
        rig.track([0, 2], [[0, 0, 0]] * 5, "CUBICSPLINE")
        with self.assertRaisesRegex(ValueError, "number of translation"):
            rig.load()
