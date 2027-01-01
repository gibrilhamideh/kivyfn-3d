"""Public grid queries, obstacle snapshots and independent shortest paths."""

from heapq import heappop, heappush
from itertools import pairwise, product
from math import hypot, inf
from random import Random
from unittest import TestCase

import numpy as np

from kivyfn.three import (
    CollisionWorld3D,
    NavigationGrid,
    SphereCollider,
    Terrain3D,
)
from kivyfn.three.math.vector import Vector3


def center(x, z):
    return Vector3(x + 0.5, 0, z + 0.5)


def field(cols, rows, blocked):
    terrain = Terrain3D(np.zeros((rows + 1, cols + 1)))
    shapes = (SphereCollider(center(*cell), 0.2) for cell in blocked)
    return NavigationGrid(terrain, shapes, radius=0)


def distances(free, origin):
    """Dijkstra on coordinate pairs, independent of grid masks and indexing."""
    costs = {}
    queue = [(0, origin)]
    while queue:
        cost, cell = heappop(queue)
        if cell in costs:
            continue
        costs[cell] = cost
        x, z = cell
        for dx, dz in product((-1, 0, 1), repeat=2):
            other = x + dx, z + dz
            if other in costs or other not in free:
                continue
            if (x + dx, z) in free and (x, z + dz) in free:
                heappush(queue, (cost + hypot(dx, dz), other))
    return costs


class NavigationGridTests(TestCase):
    def test_direct_projection_and_same_point(self):
        terrain = Terrain3D(
            [[0, 1, 2], [0, 1, 2]], cell_size=2, origin=Vector3(-5, 3, 8)
        )
        grid = NavigationGrid(terrain, radius=0)
        start, end = Vector3(-4.5, 20, 8.1), Vector3(-1, -2, 10)
        path = grid.find_path(start, end)
        self.assertEqual(path.points[0], Vector3(-4.5, 3.25, 8.1))
        self.assertEqual(path.points[-1], Vector3(-1, 5, 10))
        self.assertEqual(len(path.points), 2)
        self.assertEqual(grid.last_expanded, 0)
        stationary = grid.find_path(start, Vector3(-4.5, 0, 8.1))
        self.assertEqual(stationary.points, (path.points[0],))

    def test_disconnected_and_invalid_endpoints(self):
        grid = field(5, 3, [(2, z) for z in range(3)])
        origin = center(0, 1)
        self.assertEqual(grid.walkable_count, 12)
        self.assertIsNone(grid.find_path(origin, center(4, 1)))
        self.assertEqual(grid.last_expanded, 6)
        for point in (center(-1, 0), center(3, 3), center(2, 0)):
            self.assertFalse(grid.is_walkable(point))
            self.assertFalse(grid.can_travel(origin, point))
            self.assertIsNone(grid.find_path(origin, point))
            self.assertIsNone(grid.find_path(point, origin))
            self.assertEqual(grid.last_expanded, 0)

    def test_diagonal_cannot_cut_either_side_of_a_corner(self):
        a, b = center(0, 0), center(1, 1)
        for cell in ((1, 0), (0, 1)):
            grid = field(2, 2, [cell])
            self.assertFalse(grid.can_travel(a, b))
            self.assertFalse(grid.can_travel(b, a))
            self.assertEqual(grid.find_path(a, b).length, 2)
        grid = field(2, 2, [(1, 0), (0, 1)])
        self.assertIsNone(grid.find_path(a, b))

    def test_rebake_after_collision_world_changes(self):
        terrain = Terrain3D(np.zeros((2, 6)))
        world = CollisionWorld3D()
        gate = world.add(SphereCollider(center(2, 0), 0.2))
        before = NavigationGrid(terrain, world.colliders, radius=0)
        gate.enabled = False
        after = NavigationGrid(terrain, world.colliders, radius=0)
        start, end = center(0, 0), center(4, 0)
        self.assertIsNone(before.find_path(start, end))
        self.assertTrue(after.can_travel(start, end))
        self.assertEqual(after.find_path(start, end).length, 4)

    def test_smoothing_keeps_exact_endpoints_and_clear_segments(self):
        blocked = [(3, z) for z in range(5)] + [(7, z) for z in range(2, 7)]
        grid = field(11, 7, blocked)
        a, b = Vector3(0.25, 0, 1.9), Vector3(10.9, 0, 5.1)
        self.assertFalse(grid.can_travel(a, b))
        raw = grid.find_path(a, b, smooth=False)
        path = grid.find_path(a, b)
        self.assertLess(len(path.points), len(raw.points))
        self.assertLessEqual(path.length, raw.length)
        self.assertEqual((path.points[0], path.points[-1]), (a, b))
        self.assertEqual(path.points, grid.find_path(a, b).points)
        for p, q in pairwise(path.points):
            self.assertTrue(grid.can_travel(p, q))
            self.assertTrue(grid.can_travel(q, p))

    def test_astar_cost_matches_dijkstra(self):
        rng = Random(712)
        start = center(0, 0)
        cells = list(product(range(7), range(5)))
        for _ in range(5):
            blocked = rng.sample(cells[1:], 9)
            grid = field(7, 5, blocked)
            free = set(cells).difference(blocked)
            costs = distances(free, (0, 0))
            for goal in sorted(free):
                path = grid.find_path(start, center(*goal), smooth=False)
                actual = path.length if path else inf
                self.assertAlmostEqual(actual, costs.get(goal, inf))

    def test_validation(self):
        terrain = Terrain3D([[0, 0], [0, 0]])
        for options in ({"height": 0}, {"radius": -1}, {"slope_limit": 90}):
            with self.assertRaises(ValueError):
                NavigationGrid(terrain, **options)
        grid = NavigationGrid(terrain, radius=0)
        with self.assertRaises(ValueError):
            grid.is_walkable(Vector3(float("nan")))
        with self.assertRaises(TypeError):
            grid.find_path(center(0, 0), center(0, 0), smooth=1)
