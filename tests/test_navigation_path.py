"""Test independent followers of shared routes and terrain interpolation."""

from unittest import TestCase

from kivyfn.three import Terrain3D
from kivyfn.three.math.vector import Vector3
from kivyfn.three.navigation.path import NavigationAgent, NavigationPath


class NavigationPathTests(TestCase):
    def test_snapshot_and_clamped_horizontal_sampling(self):
        first = Vector3(3, 2, 1)
        last = Vector3(6, 12, 5)
        path = NavigationPath(iter([first, first, last]))
        first.x = 0
        last.y = 0
        path.points[0].y = 0
        path.sample(5).z = 0
        self.assertEqual(path.points, (Vector3(3, 2, 1), Vector3(6, 12, 5)))
        self.assertEqual(path.length, 5)
        self.assertEqual(path.sample(-1), path.points[0])
        self.assertEqual(path.sample(2.5), Vector3(4.5, 7, 3))
        self.assertEqual(path.sample(50), path.points[1])

    def test_terrain_sampling_at_waypoints_and_between_them(self):
        ground = Terrain3D([[0, 4], [6, 1]], origin=Vector3(-2, 5, 2))
        path = NavigationPath(
            [Vector3(-2, 0, 2), Vector3(-1, 80, 3)], terrain=ground
        )
        self.assertEqual(path.points, (Vector3(-2, 5, 2), Vector3(-1, 6, 3)))
        reverse = path.reversed()
        self.assertEqual(reverse.points, path.points[::-1])
        for t in (0, 0.25, 0.5, 0.75, 1):
            pos = path.sample(t * path.length)
            self.assertEqual(pos.y, ground.sample_height(pos.x, pos.z))
            self.assertEqual(pos, reverse.sample((1 - t) * path.length))
        self.assertEqual(path.sample(path.length / 2).y, 10)

    def test_reject_unusable_inputs(self):
        zero = Vector3.zero()
        for points in ([], [zero, Vector3(0, 1, 0)], [Vector3(float("inf"))]):
            with self.assertRaises(ValueError):
                NavigationPath(points)
        with self.assertRaises(TypeError):
            NavigationPath([(1, 2, 3)])
        with self.assertRaises(TypeError):
            NavigationPath([zero], terrain=True)
        ground = Terrain3D([[0, 0], [0, 0]])
        with self.assertRaises(ValueError):
            NavigationPath([Vector3(2, 0, 0)], terrain=ground)
        with self.assertRaises(ValueError):
            NavigationPath([zero]).sample(float("nan"))


class NavigationAgentTests(TestCase):
    def setUp(self):
        points = [Vector3.zero(), Vector3(1, 0, 0), Vector3(1, 1, 2)]
        self.path = NavigationPath([*points, Vector3(-2, 1, 2)])

    def test_shared_path_independent_agents_and_corner_directions(self):
        a = NavigationAgent(self.path, speed=2)
        b = NavigationAgent(self.path, speed=1)
        self.assertIs(a.path, b.path)
        self.assertEqual(a.direction, Vector3(1, 0, 0))
        self.assertEqual(a.advance(0.5), Vector3(1, 0, 0))
        self.assertEqual(a.direction, Vector3(0, 0, 1))
        self.assertEqual(b.advance(4), Vector3(0, 1, 2))
        self.assertEqual(b.direction, Vector3(-1, 0, 0))
        self.assertEqual(a.distance, 1)
        self.assertEqual(a.advance(20), self.path.points[-1])
        self.assertEqual(a.distance, self.path.length)
        self.assertTrue(a.arrived)
        self.assertFalse(b.arrived)
        self.assertEqual(a.direction, b.direction)
        self.assertEqual(a.advance(1), self.path.points[-1])

    def test_speed_changes_fixed_steps_and_reassignment(self):
        agent = NavigationAgent(self.path, speed=0)
        agent.advance(20).x = 12
        self.assertEqual(agent.position, Vector3.zero())
        agent.speed = 6
        for _ in range(60):
            agent.advance(1 / 60)
        self.assertTrue(agent.arrived)
        agent.set_path(self.path.reversed())
        self.assertFalse(agent.arrived)
        self.assertEqual(agent.distance, 0)
        self.assertEqual(agent.advance(0.5), Vector3(1, 1, 2))
        self.assertEqual(agent.direction, Vector3(0, 0, -1))

    def test_single_waypoint_is_already_reached(self):
        point = Vector3(2, -1, 0)
        agent = NavigationAgent(NavigationPath([point]))
        self.assertTrue(agent.arrived)
        self.assertEqual(agent.direction, Vector3.zero())
        self.assertEqual(agent.advance(0), point)
        self.assertEqual(agent.advance(1), point)

    def test_invalid_input_preserves_state(self):
        agent = NavigationAgent(self.path, speed=1)
        agent.advance(1)
        for value in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                agent.advance(value)
            with self.assertRaises(ValueError):
                agent.speed = value
        with self.assertRaises(TypeError):
            agent.set_path(None)
        self.assertIs(agent.path, self.path)
        self.assertEqual(agent.distance, 1)
        self.assertEqual(agent.speed, 1)
