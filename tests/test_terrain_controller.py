"""Terrain movement options keep the controller fully kinematic."""

import unittest
from math import hypot, nan

from kivyfn.three import (
    BoxCollider,
    CapsuleCollider,
    CharacterController3D,
    CollisionWorld3D,
    Terrain3D,
    TerrainCollider,
)
from kivyfn.three.math.vector import Vector3


class StepTests(unittest.TestCase):
    def setUp(self):
        self.world = CollisionWorld3D()
        self.body = self.world.add(CapsuleCollider(Vector3(0, 1, 0), 0.5, 2))
        self.ground = self.box(0, -0.5, 12, 1)
        self.ledge = self.box(2, 0.2, 2, 0.4)

    def box(self, x, y, width, height):
        box = BoxCollider(Vector3(x, y, 0), Vector3(width, height, 8))
        return self.world.add(box)

    def player(self, **options):
        return CharacterController3D(self.world, self.body, **options)

    def test_defaults_and_limits(self):
        player = self.player()
        self.assertEqual(player.slope_limit, 45)
        self.assertEqual(player.step_offset, 0)
        self.assertEqual(player.ground_snap_distance, 0)
        self.assertAlmostEqual(player.move(Vector3(2, 0, 0)).y, 0)
        for options in (
            {"slope_limit": -1},
            {"slope_limit": 91},
            {"step_offset": -0.01},
            {"ground_snap_distance": -1},
            {"ground_snap_distance": nan},
        ):
            with self.assertRaises(ValueError):
                self.player(**options)
        with self.assertRaises(TypeError):
            self.player(step_offset=True)

    def test_step_in_small_ticks_and_one_move(self):
        for ticks in (1, 100):
            self.body.center = Vector3(0, 1, 0)
            player = self.player(step_offset=0.4)
            for _ in range(ticks):
                travel = player.move(Vector3(2 / ticks, 0, 0))
                self.assertAlmostEqual(travel.x, 2 / ticks)
                self.assertTrue(player.is_grounded)
            self.assertEqual(self.body.center, Vector3(2, 1.4, 0))
            self.assertEqual(player.move(Vector3.zero()), Vector3.zero())
            self.assertTrue(player.is_grounded)

    def test_ceiling_and_high_step_preserve_wall_slide(self):
        ceiling = self.box(0, 2.75, 12, 1)
        for height in (0.4, 0.39):
            self.body.center = Vector3(0, 1, 0)
            player = self.player(step_offset=height)
            delta = player.move(Vector3(2, 0, 1))
            self.assertLess(delta.x, 1)
            self.assertAlmostEqual(delta.y, 0)
            self.assertAlmostEqual(delta.z, 1)
            self.assertTrue(player.is_grounded)
            ceiling.enabled = False

    def test_step_checks_across_path_and_honors_filters(self):
        player = self.player(step_offset=0.4, layer_mask=1, skin_width=0.01)
        self.box(0, 2.75, 12, 1).is_trigger = True
        self.box(0, 2.75, 12, 1).layer = 1
        self.box(2, 2, 0.5, 4)
        travel = player.move(Vector3(4, 0, 0))
        self.assertAlmostEqual(travel.x, 1.24)
        self.assertAlmostEqual(travel.y, 0.41)
        self.assertTrue(player.is_grounded)

    def test_no_step_from_midair(self):
        self.body.center = Vector3(0, 1.1, 0)
        player = self.player(step_offset=0.5)
        travel = player.move(Vector3(2, 0, 0))
        self.assertLess(travel.x, 1)
        self.assertAlmostEqual(travel.y, 0)
        self.assertFalse(player.is_grounded)

    def test_snap_on_drop_but_never_on_jump_or_airborne_move(self):
        self.body.center = Vector3(2, 1.4, 0)
        player = self.player(ground_snap_distance=0.4)
        travel = player.move(Vector3(-2, 0, 0))
        self.assertEqual(travel, Vector3(-2, -0.4, 0))
        self.assertTrue(player.is_grounded)
        jump = Vector3(-0.1, 0.1, 0)
        self.assertEqual(player.move(jump), jump)
        self.assertFalse(player.is_grounded)
        airborne = Vector3(0.2, -0.01, 0)
        self.assertEqual(player.move(airborne), airborne)
        self.assertFalse(player.is_grounded)

        self.body.center = Vector3(2, 1.4, 0)
        player = self.player(ground_snap_distance=0.39)
        drop = Vector3(-2, 0, 0)
        self.assertEqual(player.move(drop), drop)
        self.assertFalse(player.is_grounded)


class SlopeTests(unittest.TestCase):
    def ramp(self, grade, **options):
        world = CollisionWorld3D()
        row = [x * grade for x in range(11)]
        world.add(TerrainCollider(Terrain3D([row] * 5)))
        y = 4 * grade + 0.5 + 0.5 * hypot(1, grade)
        body = world.add(CapsuleCollider(Vector3(4, y, 2), 0.5, 2))
        return CharacterController3D(world, body, **options)

    def test_walkable_at_limit_and_follow_downhill_across_seams(self):
        player = self.ramp(1, slope_limit=45, ground_snap_distance=0.1)
        player.move(Vector3.zero())
        self.assertTrue(player.is_grounded)
        initial = player.collider.center
        for direction in (0.1, -0.05):
            for _ in range(24):
                travel = player.move(Vector3(direction, 0, 0))
                self.assertGreater(travel.x * direction, 0)
                self.assertAlmostEqual(travel.y, travel.x)
                self.assertAlmostEqual(travel.z, 0)
                self.assertTrue(player.is_grounded)
        self.assertEqual(player.collider.center, initial)

    def test_rolling_over_an_edge_far_from_the_origin(self):
        world = CollisionWorld3D()
        x = 50000.123
        rows = [[0, 0.2, 0]] * 3
        world.add(TerrainCollider(Terrain3D(rows, origin=Vector3(x, 0, 0))))
        body = CapsuleCollider(Vector3(x + 0.89, 1.185, 1), 0.5, 2)
        player = CharacterController3D(world, body, ground_snap_distance=0.05)
        player.move(Vector3.zero())
        for _ in range(20):
            self.assertGreater(player.move(Vector3(0.002, 0, 0)).x, 0.0018)
            self.assertTrue(player.is_grounded)

    def test_steep_slope_blocks_ascent_and_retains_slide(self):
        player = self.ramp(0.5, slope_limit=20, step_offset=0.6)
        travel = player.move(Vector3(1, 0, 0.5))
        self.assertEqual(travel, Vector3(0, 0, 0.5))
        self.assertFalse(player.is_grounded)
        fall = player.move(Vector3(0, -0.1, 0))
        self.assertLess(fall.y, 0)
        self.assertAlmostEqual(fall.y, fall.x * 0.5)
        self.assertFalse(player.is_grounded)

    def test_snap_disabled_and_small_jump(self):
        for snap, y in ((0, 0), (0.2, 0.01)):
            player = self.ramp(0.25, ground_snap_distance=snap)
            delta = Vector3(-0.1, y, 0)
            self.assertEqual(player.move(delta), delta)
            self.assertFalse(player.is_grounded)
