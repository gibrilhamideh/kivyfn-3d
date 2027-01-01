"""Verify marker timing independently of rendering and asset loading."""

from math import inf, nan
from unittest import TestCase
from unittest.mock import patch

from test_animation_graph import clip
from test_skinning import make_model

from kivyfn.three import AnimationGraph, Blend1D, Blend2D, SyncGroup


def graph(initial="walk"):
    g = AnimationGraph(initial, default_fade=1.0)
    g.add_parameter("speed", 0.5)
    g.add_state("walk", clip(0, 4), loop=True)
    g.add_state("run", clip(10, 18, duration=2), loop=True)
    g.add_state("jump", clip(50, 51))
    g.add_sync_group(
        "stride",
        reference="walk",
        markers={
            "walk": {"L": 0.25, "R": 0.75},
            "run": {"L": 0.5, "R": 0.875},
        },
    )
    tree = Blend1D("speed", [(0, "walk"), (1, "run")])
    g.add_state("gait", tree, loop=True)
    return g


class SyncGroupTests(TestCase):
    def test_cyclic_mapping_rotation_and_frozen_inputs(self):
        a = {"L": 0.1, "lift": 0.3, "R": 0.6}
        b = {"R": 0.3, "L": 0.8, "lift": 0.1}
        group = SyncGroup("g", "a", {"a": a, "b": b})
        b.clear()
        self.assertAlmostEqual(group.phase_for("a", 1.2), 0.2)
        self.assertAlmostEqual(group.phase_for("b", 0.1), 0.8)
        self.assertAlmostEqual(group.phase_for("b", 0.2), 0.95)
        self.assertAlmostEqual(group.phase_for("b", 0.3), 0.1)
        self.assertAlmostEqual(group.phase_for("b", 0.6), 0.3)
        self.assertAlmostEqual(group.phase_for("b", -0.15), 0.55)
        self.assertAlmostEqual(group.phase_for("b", 0.0), 0.7)
        with self.assertRaises(TypeError):
            group.markers["a"]["L"] = 0.0
        with self.assertRaises(ValueError):
            group.phase_for("missing", 0.25)

    def test_phase_only_and_single_marker_offset(self):
        g = AnimationGraph("a")
        g.add_state("a", clip(0, 1), loop=True)
        g.add_state("b", clip(0, 2, duration=2), loop=True)
        g.add_sync_group("pair", reference="a", markers={"a": {}, "b": {}})
        p = g.bind(make_model())
        p.tick(0.75)
        p.play("b", fade=0)
        self.assertEqual(p.tick(0)[0].translation.x, 1.5)
        self.assertIsNone(p.current_marker)
        self.assertEqual(p.crossed_markers, ())
        tracks = {"a": {"beat": 0.25}, "b": {"beat": 0.75}}
        single = SyncGroup("beats", "a", tracks)
        self.assertAlmostEqual(single.phase_for("b", 0.8), 0.3)

    def test_bad_order_labels_phases_and_reference(self):
        a = {"one": 0, "two": 0.25, "three": 0.5}
        for b in (
            {"one": 0},
            {"one": 0, "two": 0.6, "three": 0.5},
            {"one": 0, "two": 0.5, "three": 0.5},
            *(dict(a, one=t) for t in (-0.1, 1, nan, inf)),
        ):
            with self.assertRaises(ValueError):
                SyncGroup("g", "a", {"a": a, "b": b})
        with self.assertRaises(ValueError):
            SyncGroup("g", "absent", {"a": a})
        with self.assertRaises(TypeError):
            SyncGroup("g", "a", {"a": {"tick": True}})

    def test_rejected_registration_is_atomic_and_first_bind_freezes(self):
        g = graph()
        g.add_state("extra", clip(0), loop=True)
        g.add_state("custom", None, loop=True)
        for member in ("jump", "gait", "walk", "custom", "unknown"):
            with self.assertRaises(ValueError):
                g.add_sync_group(
                    "other",
                    reference="extra",
                    markers={"extra": {}, member: {}},
                )
        with self.assertRaises(ValueError):
            g.add_sync_group(
                "stride", reference="extra", markers={"extra": {}}
            )
        g.add_sync_group("other", reference="extra", markers={"extra": {}})
        g.bind(make_model(), sample=lambda name, time: None)
        with self.assertRaises(RuntimeError):
            g.add_sync_group("late", reference="extra", markers={"extra": {}})


class SyncPlaybackTests(TestCase):
    def test_same_group_live_fade_uses_one_clock_and_emits_once(self):
        g = graph()
        g.add_transition("walk", "run", duration=1, curve="linear")
        p = g.bind(make_model())
        p.tick(0.125)
        p.play("run")
        self.assertEqual(p.phase, 0.125)
        # Destination clock adds 0.25 / 2 cycles. Both sample their L key.
        pose = p.tick(0.25)
        self.assertEqual(p.phase, 0.25)
        self.assertAlmostEqual(pose[0].translation.x, 0.75 * 1 + 0.25 * 14)
        self.assertEqual(p.crossed_markers, ("L",))
        self.assertEqual(p.current_marker, "L")
        p.tick(0)
        self.assertEqual(p.crossed_markers, ())
        p.play("walk", fade=0)
        self.assertEqual(p.phase, 0.25)
        p.play("run", restart=True)
        self.assertEqual(p.phase, 0)

    def test_tree_uses_local_contact_times_and_one_pose_write(self):
        g = graph("gait")
        model = make_model()
        p = g.bind(model)
        self.assertEqual(p.sync_group.name, "stride")
        with patch.object(model, "mark_bones_dirty") as submit:
            pose = p.tick(0.25)
            submit.assert_called_once_with()
        self.assertEqual(pose[0].translation.x, 7.5)
        self.assertEqual(p.crossed_markers, ("L",))
        p.set_float("speed", 1.0)
        self.assertEqual(p.tick(0)[0].translation.x, 14.0)
        self.assertEqual(p.crossed_markers, ())
        self.assertEqual(p.tick(0.5)[0].translation.x, 17.0)
        self.assertEqual(p.crossed_markers, ("R",))

    def test_auto_selection_interruption_and_leaving_a_group(self):
        g = graph()
        g.add_trigger("faster")
        g.add_transition("walk", "gait", trigger="faster")
        p = g.bind(make_model())
        p.tick(0.2)
        p.set_trigger("faster")
        raw = p.tick(0.05, apply=False)[0].translation.x
        self.assertEqual(p.state, "gait")
        self.assertEqual(p.crossed_markers, ("L",))
        p.play("run")
        self.assertEqual(p.tick(0)[0].translation.x, raw)
        self.assertEqual(p.phase, 0.25)
        p.play("jump")
        p.tick(0.5)
        self.assertIsNone(p.sync_group)
        self.assertIsNone(p.current_marker)
        self.assertEqual(p.crossed_markers, ())
        p.play("gait")
        self.assertEqual(p.time, 0)

    def test_nested_2d_tree_and_incomplete_group_fallback(self):
        g = graph()
        g.add_parameter("x", 0)
        g.add_parameter("y", 0)
        g.add_state("nested", Blend1D("speed", [(0, "walk"), (1, "run")]))
        points = [(0, 0, "nested"), (1, 0, "walk"), (0, 1, "run")]
        g.add_state("plane", Blend2D("x", "y", points), loop=True)
        other = Blend1D("x", [(0, "run"), (1, "jump")])
        g.add_state("other", other, loop=True)
        p = g.bind(make_model())
        p.play("plane", fade=0)
        self.assertEqual(p.sync_group.name, "stride")
        self.assertEqual(p.tick(0.25)[0].translation.x, 7.5)
        p.play("nested", fade=0)
        self.assertIsNone(p.sync_group)
        self.assertEqual(p.tick(0.25)[0].translation.x, 6.5)
        p.play("other", fade=0)
        self.assertIsNone(p.sync_group)
        self.assertEqual(p.tick(0.25)[0].translation.x, 12)

    def test_external_clock_wrap_pause_reset_and_independence(self):
        g = graph("gait")
        a, b = g.bind(make_model()), g.bind(make_model())
        a.tick(0, phase=0.65)
        self.assertEqual(a.crossed_markers, ())
        a.tick(0, phase=0.25)
        self.assertEqual(a.crossed_markers, ("R", "L"))
        self.assertIs(a.sync_group, b.sync_group)
        self.assertEqual(b.crossed_markers, ())
        self.assertEqual(b.phase, 0)
        a.pause()
        a.tick(1, phase=0.9)
        self.assertEqual(a.crossed_markers, ())
        self.assertEqual(a.phase, 0.25)
        a.resume()
        a.tick(0, phase=0.75)
        self.assertEqual(a.crossed_markers, ("R",))
        a.reset()
        a.tick(0, phase=0.9)
        self.assertEqual(a.crossed_markers, ())
        a.stop()
        self.assertIsNone(a.tick(1))
        self.assertEqual(a.crossed_markers, ())

    def test_zero_marker_large_deltas_and_fractional_boundary(self):
        g = AnimationGraph("loop")
        g.add_state("loop", clip(0), loop=True)
        markers = {"loop": {"start": 0, "mid": 0.5}}
        g.add_sync_group("clock", reference="loop", markers=markers)
        p = g.bind(make_model())
        for _ in range(5):
            p.tick(0.1)
        self.assertEqual(p.crossed_markers, ("mid",))
        p.tick(500)
        self.assertEqual(p.crossed_markers, ("start", "mid"))
        p.tick(0.5)
        self.assertEqual(p.crossed_markers, ("start",))
        p.tick(0)
        self.assertEqual(p.crossed_markers, ())
