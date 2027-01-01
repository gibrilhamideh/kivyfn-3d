"""Settling, waking and fixed-step timing of dynamic sphere stacks."""

import unittest
from math import exp, inf, nan

from kivyfn.three import (
    BoxCollider,
    PhysicsWorld3D,
    RigidBody3D,
    SphereCollider,
)
from kivyfn.three.math.vector import Vector3


def sphere(y=0.5, x=0):
    return SphereCollider(Vector3(x, y, 0), 0.5)


def stack(count=3, reverse=False, **settings):
    world = PhysicsWorld3D(**settings)
    floor = BoxCollider(Vector3(0, -0.5, 0), Vector3(20, 1, 20))
    world.collisions.add(floor)
    bodies = [
        RigidBody3D(sphere(i + 0.5), friction=0.4, restitution=0.4)
        for i in range(count)
    ]
    for body in reversed(bodies) if reverse else bodies:
        world.add(body)
    return world, floor, bodies


def run_ticks(world, count):
    for _ in range(count):
        world.step()


class SleepTests(unittest.TestCase):
    def test_stack_settles_at_different_rates_in_either_order(self):
        for hz in (60, 120, 240):
            for reverse in (False, True):
                with self.subTest(hz=hz, reverse=reverse):
                    world, _, bodies = stack(6, reverse, fixed_dt=1 / hz)
                    run_ticks(world, hz)
                    for i, body in enumerate(bodies):
                        self.assertTrue(body.sleeping)
                        self.assertEqual(body.velocity, Vector3.zero())
                        self.assertEqual(body.angular_velocity, Vector3.zero())
                        self.assertAlmostEqual(
                            body.position.y, 0.5 + i, delta=0.01
                        )
                    positions = [tuple(b.position) for b in bodies]
                    run_ticks(world, 20)
                    self.assertEqual(
                        positions, [tuple(b.position) for b in bodies]
                    )
                    self.assertFalse(world.contacts)

    def test_sleep_counts_ticks_and_honors_live_collision_queries(self):
        world, _, (body,) = stack(1, sleep_time=0.25)
        run_ticks(world, 29)
        world.advance(world.fixed_dt / 2)
        self.assertFalse(body.sleeping)
        world.advance(world.fixed_dt / 2)
        self.assertTrue(body.sleeping)
        self.assertEqual(
            world.collisions.overlap_sphere(body.position, 0.1),
            body.colliders,
        )
        body.apply_force(Vector3.zero())
        body.apply_impulse(Vector3.zero())
        body.apply_torque(Vector3.zero())
        self.assertTrue(body.sleeping)

    def test_launch_wakes_group_and_keeps_unrelated_body_asleep(self):
        world, _, bodies = stack()
        neighbor = world.add(RigidBody3D(sphere(x=4)))
        run_ticks(world, 90)
        self.assertTrue(all(b.sleeping for b in world.bodies))
        bodies[-1].apply_impulse(Vector3(2, 0, 0))
        self.assertFalse(any(b.sleeping for b in bodies))
        self.assertTrue(neighbor.sleeping)
        world.step()
        self.assertGreater(bodies[-1].position.x, 0)

    def test_sleeping_target_receives_impact_in_either_order(self):
        for target_first in (False, True):
            world = PhysicsWorld3D(gravity=Vector3.zero())
            target = RigidBody3D(sphere(), restitution=1)
            striker = RigidBody3D(sphere(x=-1.01))
            order = (target, striker) if target_first else (striker, target)
            for body in order:
                world.add(body)
            run_ticks(world, 61)
            self.assertTrue(target.sleeping)
            striker.apply_impulse(Vector3(3, 0, 0))
            world.step()
            self.assertFalse(target.sleeping)
            self.assertEqual(target.velocity, Vector3(3, 0, 0))
            self.assertEqual(striker.velocity, Vector3.zero())
            self.assertEqual(len(world.contacts), 1)

    def test_trigger_and_masks_do_not_wake_sleepers(self):
        world = PhysicsWorld3D(gravity=Vector3.zero(), sleep_time=0)
        target = world.add(RigidBody3D(sphere(), layer_mask=1))
        world.step()
        visitor = world.add(RigidBody3D(sphere(x=0.75), allow_sleep=False))
        part = visitor.colliders[0]
        part.is_trigger = True
        world.step()
        self.assertTrue(target.sleeping)
        part.is_trigger = False
        part.layer = 1
        world.step()
        self.assertTrue(target.sleeping)
        part.layer = 0
        visitor.velocity = Vector3(-3, 0, 0)
        world.step()
        self.assertFalse(target.sleeping)

    def test_support_changes_wake_stack_before_gravity(self):
        for change in ("move", "disable", "remove", "filter", "trigger"):
            with self.subTest(change=change):
                world, floor, bodies = stack(sleep_time=0.05)
                run_ticks(world, 12)
                self.assertTrue(all(b.sleeping for b in bodies))
                if change == "move":
                    floor.center = Vector3(0, -3, 0)
                elif change == "disable":
                    floor.enabled = False
                elif change == "remove":
                    world.collisions.remove(floor)
                elif change == "filter":
                    bodies[0].colliders[0].enabled = False
                else:
                    floor.is_trigger = True
                world.step()
                for body in bodies:
                    self.assertFalse(body.sleeping)
                    self.assertLess(body.velocity.y, -0.08)

    def test_removal_and_world_reuse(self):
        world, floor, bodies = stack()
        run_ticks(world, 90)
        world.remove(bodies[0])
        self.assertFalse(any(body.sleeping for body in bodies))
        world.step()
        self.assertLess(bodies[1].velocity.y, 0)
        world.clear()
        self.assertEqual(world.collisions.colliders, (floor,))
        self.assertFalse(world.contacts)
        world.add(bodies[0])
        world.step()
        self.assertFalse(bodies[0].sleeping)

    def test_external_changes_wake_immediately(self):
        world, _, (body,) = stack(1, sleep_time=0.025)
        for change in (
            body.wake_up,
            lambda: body.apply_force(Vector3(0, 5, 0)),
            lambda: body.apply_torque(Vector3(0, 1, 0)),
            lambda: setattr(body, "velocity", Vector3(1, 0, 0)),
            lambda: setattr(body, "angular_velocity", Vector3(1, 0, 0)),
            lambda: setattr(body, "rotation", body.rotation),
            lambda: setattr(body, "position", Vector3(1, 0.5, 0)),
            lambda: setattr(world, "gravity", Vector3(0, 2, 0)),
        ):
            body.velocity = body.angular_velocity = Vector3.zero()
            body.clear_forces()
            run_ticks(world, 4)
            self.assertTrue(body.sleeping)
            change()
            self.assertFalse(body.sleeping)
        world.step()
        self.assertGreater(body.velocity.y, 0)

    def test_no_sleep_in_free_fall_or_under_persistent_spin(self):
        world = PhysicsWorld3D(gravity=Vector3(0, -0.001, 0))
        falling = world.add(RigidBody3D(sphere()))
        run_ticks(world, 90)
        self.assertFalse(falling.sleeping)
        world.gravity = Vector3.zero()
        spin = RigidBody3D(sphere(x=2), angular_velocity=Vector3(0, 1, 0))
        world.add(spin)
        awake = world.add(RigidBody3D(sphere(x=4), allow_sleep=False))
        run_ticks(world, 90)
        self.assertFalse(spin.sleeping)
        self.assertFalse(awake.sleeping)

    def test_damping_uses_seconds_even_with_substeps(self):
        for hz in (60, 120):
            world = PhysicsWorld3D(gravity=Vector3.zero(), fixed_dt=1 / hz)
            ball = RigidBody3D(sphere(), linear_damping=1, angular_damping=2)
            world.add(ball)
            ball.velocity = Vector3(100, 0, 0)
            ball.angular_velocity = Vector3(0, 10, 0)
            run_ticks(world, hz)
            self.assertGreater(world.last_substeps, 1)
            self.assertAlmostEqual(ball.velocity.x, 100 * exp(-1))
            self.assertAlmostEqual(ball.angular_velocity.y, 10 * exp(-2))

    def test_settings_reject_invalid_values(self):
        for bad in (True, -1, nan, inf):
            for key in (
                "friction", "restitution", "linear_damping", "angular_damping"
            ):
                with self.assertRaises((TypeError, ValueError)):
                    RigidBody3D(sphere(), **{key: bad})
            for key in (
                "restitution_threshold",
                "sleep_time",
                "sleep_linear_threshold",
                "sleep_angular_threshold",
            ):
                with self.assertRaises((TypeError, ValueError)):
                    PhysicsWorld3D(**{key: bad})
        with self.assertRaises(ValueError):
            RigidBody3D(sphere(), restitution=1.01)
        with self.assertRaises(TypeError):
            RigidBody3D(sphere(), allow_sleep=1)
