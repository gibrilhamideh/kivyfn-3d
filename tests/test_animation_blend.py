"""Numerical weights, shared clips, independent players and graph fades."""

from dataclasses import FrozenInstanceError
from math import inf, nan
from unittest import TestCase
from unittest.mock import patch

from test_animation_graph import clip
from test_skinning import make_model

from kivyfn.three import AnimationGraph, Blend1D, Blend2D, SkeletonPose


def graph():
    g = AnimationGraph("gait", default_fade=1)
    g.add_parameter("speed", 0.0)
    g.add_parameter("side", 0.0)
    g.add_state("walk", clip(0, 4), loop=True)
    g.add_state("run", clip(10, 18, duration=2), loop=True)
    g.add_state("rest", clip(20))
    tree = Blend1D("speed", [(0, "walk"), (1, "run")], duration=2)
    g.add_state("gait", tree, loop=True)
    return g


class BlendWeightTests(TestCase):
    def test_sorted_thresholds_exact_keys_clamping_and_immutability(self):
        samples = [(2, "walk"), (6, "run"), (-1, "back")]
        tree = Blend1D("speed", samples)
        samples.clear()
        self.assertEqual(tree.weights(-3), (("back", 1.0),))
        self.assertEqual(tree.weights(2), (("walk", 1.0),))
        self.assertEqual(tree.weights(3), (("walk", 0.75), ("run", 0.25)))
        self.assertEqual(tree.weights(9), (("run", 1.0),))
        with self.assertRaises(FrozenInstanceError):
            tree.parameter = "other"

    def test_triangle_interpolation_and_nearest_boundary(self):
        points = [(0, 0, "rest"), (2, 0, "right"), (0, 2, "forward")]
        tree = Blend2D("x", "y", points)
        self.assertEqual(tree.weights(0, 0), (("rest", 1.0),))
        expected = {"rest": 0.25, "right": 0.25, "forward": 0.5}
        self.assertEqual(dict(tree.weights(0.5, 1)), expected)
        on_edge = {"right": 0.5, "forward": 0.5}
        self.assertEqual(dict(tree.weights(3, 3)), on_edge)
        self.assertEqual(dict(tree.weights(1, 1)), on_edge)
        self.assertEqual(tree.weights(-2, 6), (("forward", 1.0),))

    def test_grid_reproduces_points_and_linear_fields_in_any_input_order(self):
        points = [(x, y, str((x, y))) for x in range(3) for y in range(3)]
        xy = {s: (x, y) for x, y, s in points}
        tree = Blend2D("x", "y", points)
        other = Blend2D("x", "y", points[::-1])
        for x, y, name in points:
            self.assertEqual(tree.weights(x, y), ((name, 1.0),))
        for i in range(-2, 11):
            for j in range(-2, 11):
                x, y = i / 4, j / 4
                weights = tree.weights(x, y)
                self.assertEqual(weights, other.weights(x, y))
                self.assertLessEqual(len(weights), 3)
                self.assertTrue(all(w > 0 for _, w in weights))
                self.assertAlmostEqual(sum(w for _, w in weights), 1)
                for axis, goal in enumerate((x, y)):
                    actual = sum(xy[k][axis] * w for k, w in weights)
                    self.assertAlmostEqual(actual, min(2, max(0, goal)))

    def test_bad_definitions_and_nonfinite_inputs(self):
        for keys in ([], [(0, "a")], [(1, "a"), (1, "b")]):
            with self.assertRaises(ValueError):
                Blend1D("x", keys)
        with self.assertRaises(ValueError):
            Blend1D("x", [(0, "a"), (1, "b")], duration=0)
        with self.assertRaises(TypeError):
            Blend1D("x", [(False, "a"), (1, "b")])
        line = [(0, 0, "a"), (1, 0, "b")]
        for last in ((1, 0, "c"), (2, 0, "c"), (nan, 0, "c")):
            with self.assertRaises(ValueError):
                Blend2D("x", "y", [*line, last])
        tri = [*line, (0, 1, "c")]
        with self.assertRaises(ValueError):
            Blend2D("x", "x", tri)
        with self.assertRaises(ValueError):
            Blend2D("x", "y", tri).weights(inf, 0)
        with self.assertRaises(ValueError):
            Blend1D("x", [(0, "a"), (1, "b")]).weights(nan)


class TreePlaybackTests(TestCase):
    def test_clock_and_weights_are_per_player_and_reset_together(self):
        g = graph()
        a, b = g.bind(make_model()), g.bind(make_model())
        a.set_float("speed", 0.5)
        # At 25% the one-second clip is at 0.25 s, the other at 0.5 s.
        self.assertEqual(a.tick(0.5)[0].translation.x, 6.5)
        self.assertEqual(b.tick(0.5)[0].translation.x, 1)
        self.assertEqual(b.blend_weights, (("walk", 1.0),))
        weights = a.blend_weights
        self.assertEqual(a.tick(0, phase=1.5)[0].translation.x, 8)
        self.assertIs(a.blend_weights, weights)
        a.set_float("speed", 1)
        self.assertEqual(a.tick(0)[0].translation.x, 14)
        self.assertEqual(a.phase, 0.5)
        self.assertFalse(a.is_transitioning)
        a.reset()
        self.assertEqual(a.blend_weights, b.blend_weights)
        self.assertEqual(a.tick(0)[0].translation.x, 0)

    def test_three_way_pose_and_single_submission(self):
        g = graph()
        points = [(0, 0, "walk"), (1, 0, "run"), (0, 1, "rest")]
        g.add_state("plane", Blend2D("speed", "side", points), loop=True)
        model = make_model()
        player = g.bind(model)
        player.play("plane", fade=0)
        player.set_float("speed", 0.25)
        player.set_float("side", 0.25)
        with patch.object(model, "mark_bones_dirty") as dirty:
            pose = player.tick(0.5)
            dirty.assert_called_once_with()
        self.assertAlmostEqual(pose[0].translation.x, 9.5)

    def test_nested_shared_leaf_samples_once_and_skips_zero_weights(self):
        g = graph()
        points = [(0, 0, "gait"), (1, 0, "run"), (0, 1, "rest")]
        g.add_state("plane", Blend2D("speed", "side", points), loop=True)
        model = make_model()
        poses = {
            k: SkeletonPose(model.skin.skeleton)
            for k in ("walk", "run", "rest")
        }
        calls = []

        def sample(name, seconds):
            calls.append((name, seconds))
            return poses[name]

        p = g.bind(model, sample=sample)
        p.play("plane", fade=0)
        p.set_float("speed", 0.5)
        p.tick(0.25)
        self.assertCountEqual(calls, [("walk", 0.25), ("run", 0.5)])
        self.assertEqual(dict(p.blend_weights), {"walk": 0.25, "run": 0.75})
        calls.clear()
        p.set_float("speed", 1)
        p.tick(0)
        self.assertEqual(calls, [("run", 0.5)])

    def test_live_fade_preserves_both_poses_and_interrupts_cleanly(self):
        g = graph()
        other = Blend1D("side", [(0, "walk"), (1, "rest")])
        g.add_state("other", other, loop=True)
        p = g.bind(make_model())
        p.set_float("speed", 0.5)
        p.set_float("side", 0.5)
        p.tick(0.5)
        p.play("other")
        # Outgoing gait at phase 0.5 is 8. Incoming at phase 0.5 is 11.
        self.assertAlmostEqual(p.tick(0.5)[0].translation.x, 9.5)
        p.play("walk")
        self.assertEqual(p.tick(0)[0].translation.x, 9.5)
        self.assertEqual(p.blend_weights, ())

    def test_live_fade_at_shared_endpoint_uses_different_clocks(self):
        p = graph().bind(make_model())
        p.tick(1)
        p.play("walk")
        # Both sample walk. At the halfway fade their phases are .75 and .5.
        self.assertAlmostEqual(p.tick(0.5)[0].translation.x, 2.5)

    def test_one_shot_and_automatic_transition_to_a_tree(self):
        g = graph()
        tree = Blend1D("speed", [(0, "walk"), (1, "run")])
        g.add_state("once", tree, next_state="rest")
        g.add_trigger("start")
        g.add_transition("gait", "once", trigger="start", duration=0)
        p = g.bind(make_model())
        p.set_trigger("start")
        p.set_float("speed", 0.5)
        self.assertEqual(p.tick(1)[0].translation.x, 11)
        self.assertTrue(p.finished)
        p.tick(0.2)
        self.assertEqual(p.state, "rest")

    def test_missing_axis_bool_and_invalid_children_rejected_early(self):
        g = graph()
        g.add_parameter("flag", False)
        g.add_state("custom", None)
        for axis, source in (
            ("unknown", "walk"),
            ("flag", "walk"),
            ("speed", "missing"),
            ("speed", "custom"),
            ("speed", "cycle"),
        ):
            tree = Blend1D(axis, [(0, source), (1, "run")])
            with self.assertRaises(ValueError):
                g.add_state("cycle", tree)
