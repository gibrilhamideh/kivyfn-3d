"""Player motion uses continuous contacts and explicit world displacements."""

import unittest
from math import nan

from kivyfn.three import (
    BoxCollider,
    CapsuleCollider,
    CharacterController3D,
    CollisionWorld3D,
    SphereCollider,
)
from kivyfn.three.math.vector import Vector3


class CharacterTests(unittest.TestCase):
    def setUp(self):
        self.world = CollisionWorld3D(cell_size=1)
        self.body = self.world.add(CapsuleCollider(Vector3(0, 1, 0), 0.5, 2))
        self.player = CharacterController3D(self.world, self.body)

    def add_floor(self, width=100):
        size = Vector3(width, 1, width)
        return self.world.add(BoxCollider(Vector3(0, -0.5, 0), size))

    def test_floor_does_not_mask_wall_or_block_retreat(self):
        self.add_floor()
        wall = self.world.add(
            BoxCollider(Vector3(2, 1, 0), Vector3(0.01, 5, 20))
        )
        delta = Vector3(500, -2, 4)
        actual = self.player.move(delta)
        self.assertEqual(delta, Vector3(500, -2, 4))
        self.assertEqual(actual, Vector3(1.495, 0, 4))
        self.assertTrue(self.player.is_grounded)
        self.assertIs(self.player.contacts[-1].collider, wall)
        self.assertEqual(self.player.move(Vector3(3, 0, 1)), Vector3(0, 0, 1))
        retreat = Vector3(-1, 0, 0)
        self.assertEqual(self.player.move(retreat), retreat)
        self.assertFalse(self.player.contacts)
        self.assertTrue(self.player.is_grounded)

    def test_jump_ceiling_fall_and_ledge(self):
        self.add_floor(width=4)
        ceiling = BoxCollider(Vector3(0, 4.5, 0), Vector3(4, 1, 4))
        self.world.add(ceiling)
        self.player.move(Vector3.zero())
        self.assertTrue(self.player.is_grounded)
        self.assertEqual(
            self.player.move(Vector3(0, 500, 0)), Vector3(0, 2, 0)
        )
        self.assertFalse(self.player.is_grounded)
        self.assertIs(self.player.contacts[0].collider, ceiling)
        self.assertEqual(
            self.player.move(Vector3(0, -500, 0)), Vector3(0, -2, 0)
        )
        self.assertTrue(self.player.is_grounded)
        self.player.move(Vector3(5, 0, 0))
        self.assertFalse(self.player.is_grounded)

    def test_ground_after_long_falls_and_subsequent_motion(self):
        self.add_floor()
        body = CapsuleCollider(Vector3.zero(), 0.35, 1.8)
        self.world.remove(self.body)
        for gap in (0, 0.01):
            player = CharacterController3D(self.world, body, skin_width=gap)
            for height in (31.8, 1e5):
                body.center = Vector3(0, height, 0)
                player.move(Vector3(0, -2 * height, 0))
                self.assertAlmostEqual(body.center.y, 0.9 + gap)
                self.assertTrue(player.is_grounded)
                player.move(Vector3.zero())
                self.assertTrue(player.is_grounded)
                player.move(Vector3(1, 0, 0))
                self.assertTrue(player.is_grounded)

    def test_corner_and_iteration_budget(self):
        self.world.add(BoxCollider(Vector3(2, 0, 0), Vector3(1, 20, 20)))
        self.world.add(BoxCollider(Vector3(0, 0, 4), Vector3(20, 20, 1)))
        motion = Vector3(5, 2, 5)
        limited = CharacterController3D(
            self.world, self.body, max_iterations=1
        )
        self.assertEqual(limited.move(motion), Vector3(1, 0.4, 1))
        self.assertEqual(self.player.move(motion), Vector3(0, 2, 2))
        self.assertEqual(self.body.center, Vector3(1, 3.4, 3))
        self.assertFalse(self.player.stuck)

    def test_curved_trunk_and_registration(self):
        self.add_floor()
        tree = self.world.add(CapsuleCollider(Vector3(3, 2, 0.6), 0.5, 4))
        self.player.move(Vector3(5, 0, 0))
        hit = self.player.contacts[0]
        self.assertIs(hit.collider, tree)
        self.assertEqual(hit.normal, Vector3(-0.8, 0, -0.6))
        self.assertEqual(self.body.center, Vector3(3.208, 1, -1.344))
        nearby = self.world.overlap_sphere(self.body.center, 0.1)
        self.assertEqual(nearby, (self.body,))
        self.assertFalse(self.world.overlap_sphere(Vector3(0, 1, 0), 0.1))

    def test_filters_skin_width_and_ignored_body(self):
        self.add_floor()
        world = self.world
        world.add(SphereCollider(Vector3(1, 1, 0), 1, is_trigger=True))
        world.add(SphereCollider(Vector3(2, 1, 0), 1, layer=3))
        world.add(SphereCollider(Vector3(3, 1, 0), 1, enabled=False))
        world.add(SphereCollider(Vector3(5, 1, 0), 0.5))
        player = CharacterController3D(
            world, self.body, layer_mask=1, skin_width=0.02
        )
        self.assertEqual(player.move(Vector3(6, 0, 0)), Vector3(3.98, 0, 0))
        self.assertTrue(player.is_grounded)
        self.assertFalse(player.stuck)

    def test_recovery_and_failed_recovery_are_atomic(self):
        self.add_floor()
        self.body.center = Vector3(0.75, 0.9, 0)
        self.world.add(BoxCollider(Vector3(0, 1, 0), Vector3(1, 5, 5)))
        self.assertEqual(
            self.player.move(Vector3.zero()), Vector3(0.25, 0.1, 0)
        )
        self.assertTrue(self.player.is_grounded)
        self.assertFalse(self.player.stuck)

        start = self.body.center
        obstacle = self.world.add(
            BoxCollider(Vector3(1.8, 1, 0), Vector3(1, 5, 5))
        )
        delta = Vector3(0, 0, 1)
        self.assertEqual(self.player.move(delta), Vector3.zero())
        self.assertTrue(self.player.stuck)
        self.assertEqual(self.body.center, start)
        self.world.remove(obstacle)
        self.assertEqual(self.player.move(delta), delta)
        self.assertFalse(self.player.stuck)

    def test_standalone_body_and_foreign_registration(self):
        self.world.remove(self.body)
        self.assertEqual(self.player.move(Vector3.one()), Vector3.one())
        self.assertEqual(len(self.world), 0)
        other = CollisionWorld3D()
        other.add(self.body)
        with self.assertRaises(ValueError):
            self.player.move(Vector3.one())
        self.assertEqual(self.body.center, Vector3(1, 2, 1))

    def test_reject_invalid_configuration_and_motion(self):
        for options in (
            {"max_iterations": 0},
            {"skin_width": -0.1},
            {"skin_width": 0.5},
        ):
            with self.assertRaises(ValueError):
                CharacterController3D(self.world, self.body, **options)
        with self.assertRaises(TypeError):
            CharacterController3D(
                self.world, SphereCollider(Vector3.zero(), 1)
            )
        with self.assertRaises(ValueError):
            self.player.move(Vector3(1, nan, 2))
        self.assertEqual(self.body.center, Vector3(0, 1, 0))
