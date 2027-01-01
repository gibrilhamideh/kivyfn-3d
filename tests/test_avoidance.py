"""Bounded detours over a static grid and moving collision bodies."""

from unittest import TestCase

import numpy as np

from kivyfn.three import (
    CapsuleCollider,
    NavigationAgent,
    NavigationGrid,
    Terrain3D,
)
from kivyfn.three.math.vector import Vector3


class AvoidanceTests(TestCase):
    def setUp(self):
        self.grid = NavigationGrid(Terrain3D(np.zeros((11, 11))))
        self.path = self.grid.find_path(Vector3(2, 0, 5), Vector3(8, 0, 5))
        self.body = CapsuleCollider(Vector3(5, 0, 5), 0.34, 1.8)

    def test_detour(self):
        agent = NavigationAgent(self.path)
        for _ in range(200):
            p = agent.advance_avoiding(
                1 / 60, self.grid, [self.body], radius=0.34
            )
            self.assertGreaterEqual(p.distance(self.body.center), 0.68)
            self.assertTrue(self.grid.is_walkable(p))
        self.assertTrue(agent.arrived)
        self.assertEqual(p, self.path.points[-1])

    def test_occupied_goal_then_resume(self):
        agent = NavigationAgent(self.path)
        self.body.center = self.path.points[-1]
        for _ in range(60):
            agent.advance_avoiding(0.05, self.grid, [self.body], radius=0.34)
        self.assertFalse(agent.arrived)
        self.assertGreaterEqual(
            agent.position.distance(self.body.center), 0.68
        )
        self.body.enabled = False
        agent.advance_avoiding(3, self.grid, [self.body], radius=0.34)
        self.assertTrue(agent.arrived)

    def test_reciprocal_pass(self):
        a = NavigationAgent(self.path)
        b = NavigationAgent(self.path.reversed())
        pair = [a, b]
        for _ in range(240):
            for i, agent in enumerate(pair):
                self.body.center = pair[1 - i].position
                agent.advance_avoiding(
                    1 / 60, self.grid, [self.body], radius=0.34
                )
                self.assertGreaterEqual(a.position.distance(b.position), 0.68)
        self.assertTrue(a.arrived and b.arrived)
