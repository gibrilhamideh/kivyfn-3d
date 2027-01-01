"""Exercise the handoff on a simple chain with an unmapped helper."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from kivyfn.three import (
    Node3D,
    PhysicsWorld3D,
    Ragdoll3D,
    RagdollBone,
    RagdollRig,
    RigidBody3D,
    SphereCollider,
)
from kivyfn.three.math.matrix import Matrix4
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3
from kivyfn.three.skinning.pose import SkeletonPose
from kivyfn.three.skinning.skeleton import Skeleton
from kivyfn.three.skinning.skin import Skin
from kivyfn.three.skinning.skinned_model import SkinnedModel3D


def turn(angle):
    return Quaternion.from_axis_angle(Vector3(0, 0, 1), angle)


class RagdollTests(TestCase):
    def setUp(self):
        names = ("origin", "base", "helper", "elbow", "tip")
        ids = tuple(range(5))
        parents = np.array([-1, 0, 1, 2, 3])
        offsets = (0, 2, 0.5, 0.5, 1)
        local = tuple(Transform(Vector3(0, y, 0)) for y in offsets)
        self.sk = Skeleton("test", names, ids, parents, local)
        bind = tuple(Matrix4() for _ in ids)
        skin = Skin("test", self.sk, names, ids, np.arange(5), bind)
        self.model = SkinnedModel3D(skin=skin)
        self.world = PhysicsWorld3D()
        self.base = RagdollBone("base", 1, 3, 3, 0.25, "root")
        self.arm = RagdollBone("arm", 3, 4, 1, 0.15, "hinge", (-5, 55))
        self.rig = RagdollRig(self.sk, [self.base, self.arm])
        self.rag = Ragdoll3D(self.world, self.model, self.rig, mass=40)
        self.addCleanup(self.rag.close)

    def test_capture_transformed_pose_without_renderer(self):
        node = Node3D(origin=Vector3(1, 0, 0))
        node.set_translation(Vector3(3, 5, 0))
        node.set_rotation(turn(90))
        node.set_scale(Vector3(2, 2, 2))
        node.add_child(self.model)
        entry = SkeletonPose(self.sk)
        entry[2].rotation = turn(20)
        entry.apply(self.model)
        original = self.sk.bone_local_array.copy()
        self.rag.start()
        expected = Vector3(-1, 3, 0) + turn(90).rotate_vector(
            turn(20).rotate_vector(Vector3(0, 0.5, 0)) - Vector3(0, 0.5, 0)
        )
        center = self.rag.body("base").position
        self.assertLess(center.distance(expected), 1e-6)
        self.assertEqual([b.mass for b in self.rag.bodies], [30, 10])
        self.model.clear_skin_dirty()
        self.rag.update(0)
        self.assertTrue(self.model.bones_dirty)
        local = self.sk.bone_local_array
        np.testing.assert_allclose(local, original, atol=1e-6)

    def test_caller_clock_inherited_velocity_and_gravity(self):
        self.rag.start(velocity=Vector3(2, 0, 0))
        self.rag.update(0.1)
        self.assertEqual(self.rag.displacement.length, 0)
        self.assertEqual(len(self.world.joints), 1)
        self.rag.body("arm").apply_impulse(Vector3(0, 0, 3))
        for _ in range(10):
            self.world.step()
        self.rag.update(0.1)
        self.assertGreater(self.rag.displacement.x, 0.15)
        self.assertLess(self.rag.displacement.y, 0)
        self.assertGreater(self.rag.body("arm").position.z, 0)
        self.assertLess(self.rag.joints[0].error, 0.001)
        for i, y in enumerate((0, 2, 0.5, 0.5, 1)):
            if i != 1:
                value = self.sk.bone_local_transforms[i].translation
                self.assertEqual(value, Vector3(0, y, 0))

    def test_hinge_stops_on_skin_without_moving_physics(self):
        self.rag.start()
        parent = turn(35)
        self.rag.body("base").rotation = parent
        arm = self.rag.body("arm")
        axis = self.rag.joints[0].axis
        q = Quaternion.from_axis_angle(axis, 90)
        arm.rotation = q * parent
        self.rag.update(0)
        self.assertAlmostEqual(self.rag.joints[0].angle, 90)
        self.assertAlmostEqual(SkeletonPose(self.sk)[3].rotation.w, turn(55).w)

    def test_ball_limits_in_moving_parent_frame(self):
        arm = RagdollBone("arm", 3, 4, 1, 0.2, "ball", (-15, 25), 40)
        rig = RagdollRig(self.sk, (self.base, arm))
        rag = Ragdoll3D(self.world, self.model, rig)
        self.addCleanup(rag.close)
        rag.start()
        y = Vector3(0, 1, 0)
        parent = turn(40)
        rag.body("base").rotation = parent
        twist = Quaternion.from_axis_angle(y, -70)
        rag.body("arm").rotation = parent * turn(80) * twist
        rag.update(0)
        local = SkeletonPose(self.sk)[3].rotation
        expected = turn(40) * Quaternion.from_axis_angle(y, -15)
        np.testing.assert_allclose(tuple(local), tuple(expected), atol=1e-6)

    def test_landing_rebase_and_fresh_clip(self):
        r = self.rag
        target = SkeletonPose(self.sk)
        r.start()
        for body in r.bodies:
            body.position += Vector3(3, -1, 0)
        r.recover(1)
        self.assertEqual(r.state, "recovering")
        self.assertFalse(self.world.bodies or self.world.joints)
        self.assertEqual(r.displacement, Vector3(3, -1, 0))
        self.model.set_translation(Vector3(3, 0, 0))
        r.update(0, animation=target)
        root = SkeletonPose(self.sk)[1]
        self.assertEqual(root.translation, Vector3(0, 1, 0))
        target[1].translation.y = 3
        r.update(0.5, animation=target)
        self.assertEqual(r.weight, 0.5)
        self.assertEqual(SkeletonPose(self.sk)[1].translation.y, 2)
        target[1].translation.y = 4
        for _ in range(30):
            r.update(1 / 60, animation=target)
        self.assertEqual((r.state, r.weight), ("animated", 0))
        self.assertEqual(SkeletonPose(self.sk)[1].translation.y, 4)
        self.assertEqual(r.displacement, Vector3.zero())

    def test_floor_clearance_for_interpolated_arc(self):
        entry = SkeletonPose(self.sk)
        entry[1].translation.y = 0.5
        entry[1].rotation = turn(100)
        entry.apply(self.model)
        self.rag.start()
        self.rag.recover(1, floor_y=0)
        target = SkeletonPose(self.sk)
        target[1].rotation = turn(-100)
        self.rag.update(0.5, animation=target)
        # Halfway through the shortest arc the chain points down.
        mid = SkeletonPose(self.sk)
        self.assertAlmostEqual(mid[1].translation.y, 2)
        self.assertEqual(mid[0].translation, Vector3.zero())
        self.rag.update(0.5, animation=target)
        self.assertAlmostEqual(SkeletonPose(self.sk)[1].translation.y, 0.5)

    def test_cancel_and_reuse_in_shared_world(self):
        sphere = SphereCollider(Vector3(8, 2, 0), 0.5)
        other = self.world.add(RigidBody3D(sphere))
        for duration in (0, 1):
            self.rag.start()
            with self.assertRaises(RuntimeError):
                self.rag.start()
            self.rag.body("base").position += Vector3(1, 2, 3)
            self.rag.update(0)
            self.rag.recover(duration)
            if duration == 0:
                self.assertEqual(self.rag.state, "animated")
            self.rag.close()
            self.rag.close()
            self.assertEqual(self.world.bodies, (other,))
            self.assertFalse(self.world.joints)
            self.assertEqual(len(self.world.collisions), 1)
            pose = SkeletonPose(self.sk)
            self.assertEqual(pose[1].translation, Vector3(0, 2, 0))
            with self.assertRaises(RuntimeError):
                self.rag.body("base")

    def test_invalid_geometry_and_registration_leave_world_unchanged(self):
        self.model.set_scale(Vector3(1, 2, 1))
        with self.assertRaisesRegex(ValueError, "scale"):
            self.rag.start()
        self.model.set_scale(Vector3(1, 1, 1))
        with patch.object(self.world, "add_joint", side_effect=ValueError):
            with self.assertRaises(ValueError):
                self.rag.start()
        self.model.set_bone_translation(4, Vector3.zero())
        with self.assertRaisesRegex(ValueError, "Zero-length"):
            self.rag.start()
        self.assertEqual(self.rag.state, "animated")
        self.assertFalse(self.world.bodies or self.world.joints)
        self.assertEqual(len(self.world.collisions), 0)
