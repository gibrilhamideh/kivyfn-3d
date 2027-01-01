"""Use small, deterministic skeletal clips with no scheduler or window."""

from math import inf, nan
from unittest import TestCase
from unittest.mock import patch

from test_skinning import make_model

from kivyfn.three import (
    AnimationGraph,
    AnimationPlayer,
    AnimationState,
    SkeletonPose,
)
from kivyfn.three.animations.channel import AnimationChannel
from kivyfn.three.animations.clip import AnimationClip
from kivyfn.three.animations.interpolation import AnimationInterpolation
from kivyfn.three.animations.keyframe import AnimationKeyframe
from kivyfn.three.animations.sampler import AnimationSampler
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3


def clip(x, end=None, *, target=0, duration=1.0):
    first = Vector3(x, 0, 0)
    last = Vector3(x if end is None else end, 0, 0)
    keys = AnimationKeyframe(0, first), AnimationKeyframe(duration, last)
    sampler = AnimationSampler(keys, "linear", AnimationInterpolation.vector3)
    return AnimationClip(
        "test", (AnimationChannel(target, "translation", sampler),)
    )


def graph():
    states = AnimationGraph("a", default_fade=1)
    states.add_state("a", clip(0, 4), loop=True)
    states.add_state("b", clip(10, 18, duration=2), loop=True)
    states.add_state("c", clip(20, 24))
    return states


class AnimationGraphTests(TestCase):
    def test_binding_and_independent_clocks(self):
        states = graph()
        a, b = states.bind(make_model()), states.bind(make_model())
        self.assertIsInstance(a, AnimationPlayer)
        self.assertIsInstance(states.require("a"), AnimationState)
        self.assertIs(a.graph, b.graph)
        a.play("b", fade=0)
        first = a.tick(0.5)
        second = b.tick(0.75)
        self.assertEqual(first[0].translation.x, 12)
        self.assertEqual(second[0].translation.x, 3)
        self.assertEqual((a.phase, b.phase), (0.25, 0.75))
        self.assertIsNot(first, second)
        self.assertIs(a.tick(2), first)
        self.assertEqual(a.time, 0.5)
        with self.assertRaises(RuntimeError):
            states.add_state("extra", clip(2))
        with self.assertRaises(RuntimeError):
            states.add_transition("a", "b", duration=0.5)

    def test_both_clocks_advance_and_only_one_pose_is_submitted(self):
        states = graph()
        states.add_transition("a", "b", duration=1, curve="linear")
        model = make_model()
        player = states.bind(model)
        player.tick(0.25)
        player.play("b")
        self.assertEqual(player.previous_state, "a")
        with patch.object(model, "mark_bones_dirty") as dirty:
            pose = player.tick(0.25)
            dirty.assert_called_once_with()
        self.assertEqual(player.transition_weight, 0.25)
        self.assertEqual(pose[0].translation.x, 0.75 * 2 + 0.25 * 11)
        player.play("b")
        self.assertEqual(player.time, 0.25)
        player.tick(0.75)
        self.assertFalse(player.is_transitioning)
        self.assertIsNone(player.previous_state)
        self.assertEqual(player.transition_weight, 1)
        self.assertEqual(player.time, 1)

    def test_smoothstep_and_live_phase_override(self):
        player = graph().bind(make_model())
        player.play("b", fade=2)
        pose = player.tick(0.5, phase=0.75)
        self.assertEqual(player.time, 1.5)
        self.assertEqual(player.transition_weight, 0.15625)
        self.assertEqual(pose[0].translation.x, 3 + 13 * 0.15625)
        player.tick(2, phase=1.25)
        self.assertEqual(player.phase, 0.25)

    def test_interrupt_captures_raw_pose_even_after_ik(self):
        player = graph().bind(make_model())
        player.play("b")
        raw = player.tick(0.5, apply=False)
        self.assertEqual(raw[0].translation.x, 7)
        corrected = SkeletonPose(player.model.skin.skeleton)
        corrected.blend(raw, raw, 1)
        corrected[0].translation.x = 99
        corrected.apply(player.model)
        player.play("c")
        self.assertEqual(player.tick(0)[0].translation.x, 7)
        self.assertEqual(player.tick(0.5)[0].translation.x, 14.5)
        player.play("a")
        player.play("b")
        self.assertEqual(player.tick(0)[0].translation.x, 14.5)

    def test_multiple_requests_before_first_tick_and_exact_fade_boundary(self):
        player = graph().bind(make_model())
        player.play("b")
        player.play("c")
        self.assertEqual(player.tick(0)[0].translation.x, 0)
        for _ in range(10):
            player.tick(0.1)
        self.assertFalse(player.is_transitioning)
        self.assertEqual(player.transition_weight, 1)
        self.assertTrue(player.finished)
        self.assertEqual(player.time, 1.0)

    def test_snapshot_restart_and_control_flow(self):
        states = graph()
        states.add_transition("a", "b", duration=1, source="snapshot")
        player = states.bind(make_model())
        player.tick(0.25)
        player.play("b")
        self.assertEqual(player.tick(0.5)[0].translation.x, 6.5)
        player.pause()
        self.assertFalse(player.is_playing)
        with patch.object(player.model, "mark_bones_dirty") as dirty:
            player.tick(5)
            dirty.assert_not_called()
        player.resume()
        self.assertTrue(player.is_playing)
        player.tick(0.5)
        player.play("b", restart=True)
        self.assertEqual(player.time, 0)
        self.assertEqual(player.tick(0)[0].translation.x, 14)
        player.stop()
        self.assertIsNone(player.tick(1))
        player.play("c")
        self.assertFalse(player.is_transitioning)
        self.assertEqual(player.tick(2)[0].translation.x, 24)
        self.assertTrue(player.finished)
        player.reset()
        self.assertTrue(player.is_playing)
        self.assertEqual((player.state, player.time), ("a", 0))

    def test_one_shot_can_end_during_a_long_fade(self):
        player = graph().bind(make_model())
        player.play("c", fade=2)
        player.tick(1.5)
        self.assertTrue(player.is_playing)
        self.assertEqual(player.time, 1)
        self.assertEqual(player.tick(0.5)[0].translation.x, 24)
        self.assertFalse(player.is_playing)
        player.play("c")
        self.assertTrue(player.finished)
        player.play("c", restart=True, fade=0)
        self.assertFalse(player.finished)

    def test_sparse_channels_speed_and_bone_names(self):
        states = AnimationGraph("a")
        states.add_state("a", clip(0, 10, target="hand"), speed=2)
        states.add_state("b", clip(4, 5))
        player = states.bind(make_model())
        self.assertEqual(player.tick(0.25)[1].translation.x, 5)
        player.play("b", fade=0)
        self.assertEqual(player.tick(0)[1].translation, Vector3(0, 2, 0))

    def test_rotation_scale_and_shared_keys(self):
        q = Quaternion.from_axis_angle(Vector3(0, 1, 0), 90)
        k = AnimationKeyframe
        r = AnimationSampler(
            (k(0, q),), "linear", AnimationInterpolation.quaternion
        )
        v = Vector3(3, 3, 3)
        s = AnimationSampler(
            (k(0, v),), "linear", AnimationInterpolation.vector3
        )
        turning = AnimationClip(
            "turn",
            (
                AnimationChannel(0, "rotation", r),
                AnimationChannel(1, "scale", s),
            ),
        )
        states = graph()
        states.add_state("turn", turning)
        player = states.bind(make_model())
        player.play("turn")
        pose = player.tick(0.5)
        self.assertAlmostEqual(pose[0].rotation.to_axis_angle()[-1], 45)
        self.assertEqual(pose[1].scale, Vector3(2, 2, 2))
        self.assertEqual(v, Vector3(3, 3, 3))
        self.assertAlmostEqual(q.to_axis_angle()[-1], 90)

    def test_procedural_sources_and_bounded_sampling(self):
        states = AnimationGraph("idle")
        for name in ("idle", "move", "air"):
            states.add_state(name, None)
        model = make_model()
        with self.assertRaisesRegex(ValueError, "custom sampler"):
            states.bind(model)
        poses = {
            k: SkeletonPose(model.skin.skeleton)
            for k in ("idle", "move", "air")
        }
        calls = []

        def sample(name, time):
            calls.append(name)
            pose = poses[name]
            pose[0].translation.x = time
            return pose

        player = states.bind(model, sample=sample)
        player.tick(1)
        self.assertEqual(calls, ["idle"])
        calls.clear()
        player.play("move")
        player.tick(0.01)
        self.assertCountEqual(calls, ["move", "idle"])
        calls.clear()
        player.play("air")
        player.tick(0.02)
        self.assertEqual(calls, ["air"])
        self.assertIsNone(player.duration)

    def test_invalid_inputs_leave_playback_intact(self):
        states = graph()
        with self.assertRaises(ValueError):
            states.add_state("a", clip(0))
        with self.assertRaises(ValueError):
            states.add_state("invalid", clip(0), speed=0)
        with self.assertRaises(ValueError):
            states.add_transition("a", "bad", duration=1)
        with self.assertRaises(ValueError):
            states.add_transition("a", "b", duration=1, curve="unknown")
        with self.assertRaises(ValueError):
            AnimationGraph("absent").bind(make_model())
        missing = AnimationGraph("other")
        missing.add_state("other", clip(1, target=999))
        with self.assertRaisesRegex(ValueError, "No skeletal"):
            missing.bind(make_model())
        player = states.bind(make_model())
        with self.assertRaises(ValueError):
            player.play("missing")
        for bad in (-1, nan, inf):
            with self.assertRaises(ValueError):
                player.tick(bad)
            with self.assertRaises(ValueError):
                player.play("b", fade=bad)
        self.assertEqual((player.state, player.time), ("a", 0))


class AutomaticTransitionTests(TestCase):
    def test_parameters_are_local_read_only_and_reset_in_place(self):
        states = graph()
        states.add_parameter("speed", 0)
        states.add_parameter("ready", True)
        states.add_trigger("jump")
        a, b = states.bind(make_model()), states.bind(make_model())
        values = a.parameters
        with self.assertRaises(TypeError):
            values["speed"] = 1
        a.set_parameter("speed", 4)
        a.set_parameter("ready", False)
        a.set_trigger("jump")
        self.assertIsInstance(values["speed"], float)
        self.assertEqual(values, {"speed": 4.0, "ready": False})
        self.assertEqual(b.parameters, {"speed": 0.0, "ready": True})
        self.assertFalse(b.is_trigger_set("jump"))
        a.reset()
        self.assertIs(a.parameters, values)
        self.assertEqual(values, b.parameters)
        self.assertFalse(a.is_trigger_set("jump"))

    def test_parameter_errors_leave_inputs_intact(self):
        states = graph()
        states.add_parameter("speed", 0.5)
        states.add_parameter("ready", False)
        for bad in ("", " ", "speed"):
            with self.assertRaises(ValueError):
                states.add_trigger(bad)
        with self.assertRaises(ValueError):
            states.add_parameter("x", nan)
        player = states.bind(make_model())
        with self.assertRaises(RuntimeError):
            states.add_trigger("x")
        with self.assertRaises(RuntimeError):
            states.add_parameter("x", True)
        with self.assertRaises(ValueError):
            player.set_trigger("speed")
        with self.assertRaises(ValueError):
            player.set_bool("missing", True)
        for bad in (nan, inf, -inf):
            with self.assertRaises(ValueError):
                player.set_float("speed", bad)
        for name, bad in (("speed", "1"), ("speed", True), ("ready", 1)):
            with self.assertRaises(TypeError):
                player.set_parameter(name, bad)
        with self.assertRaises(TypeError):
            player.set_bool("ready", 1)
        with self.assertRaises(TypeError):
            player.set_float("speed", False)
        self.assertEqual(player.parameters, {"speed": 0.5, "ready": False})

    def test_only_outgoing_conditions_run_once_in_declaration_order(self):
        states = graph()
        states.add_parameter("speed", 0.0)
        calls = []

        def moving(values):
            calls.append(values)
            return values["speed"] > 0.1

        states.add_transition("a", "b", condition=moving, duration=0)
        states.add_transition("a", "c", condition=moving)
        states.add_transition("b", "a", condition=moving, duration=0)
        player = states.bind(make_model())
        player.tick(0)
        self.assertEqual(player.state, "a")
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0], player.parameters)
        player.set_float("speed", 1)
        self.assertEqual(player.tick(0.25)[0].translation.x, 11)
        self.assertEqual(player.state, "b")
        self.assertEqual(len(calls), 3)
        player.tick(0)
        self.assertEqual(player.state, "a")
        self.assertEqual(len(calls), 4)

    def test_priority_gating_and_consumption_of_only_the_winner(self):
        states = graph()
        states.add_trigger("low")
        states.add_trigger("high")
        states.add_parameter("ready", False)
        states.add_transition("a", "b", trigger="low")
        states.add_transition(
            "a",
            "c",
            condition=lambda p: p["ready"],
            trigger="high",
            priority=10,
        )
        player = states.bind(make_model())
        player.set_trigger("high")
        player.tick(0)
        self.assertTrue(player.is_trigger_set("high"))
        self.assertEqual(player.state, "a")
        player.set_trigger("high")
        player.set_trigger("low")
        player.set_bool("ready", True)
        player.tick(0.5)
        self.assertEqual(player.state, "c")
        self.assertEqual(player.transition_weight, 0.5)
        self.assertFalse(player.is_trigger_set("high"))
        self.assertTrue(player.is_trigger_set("low"))
        player.reset_trigger("low")
        player.play("a", fade=0)
        player.tick(0)
        player.tick(0)
        self.assertEqual(player.state, "a")

    def test_manual_play_pause_disable_and_stop(self):
        states = graph()
        states.add_trigger("go")
        states.add_transition("b", "c", trigger="go")
        player = states.bind(make_model())
        player.set_trigger("go")
        player.play("b", fade=0)
        player.pause()
        player.tick(1)
        player.resume()
        player.tick(0.25)
        player.play("b")
        player.tick(0.25)
        player.automatic = False
        player.tick(0.25)
        self.assertEqual((player.state, player.time), ("b", 0.75))
        self.assertTrue(player.is_trigger_set("go"))
        player.automatic = True
        player.tick(0)
        self.assertEqual(player.state, "c")
        player.set_trigger("go")
        player.stop()
        self.assertIsNone(player.tick(1))
        self.assertFalse(player.is_trigger_set("go"))

    def test_interruption_uses_pre_ik_pose_and_preserves_phase(self):
        states = graph()
        states.add_parameter("run", True)
        states.add_trigger("jump")
        states.add_transition("a", "b", condition=lambda p: p["run"])
        states.add_transition("b", "c", trigger="jump")
        model = make_model()
        player = states.bind(model)
        pose = player.tick(0.5, phase=0.25, apply=False)
        self.assertEqual(pose[0].translation.x, 6.5)
        model.skin.skeleton.set_bone_translation(0, Vector3(99, 0, 0))
        player.set_trigger("jump")
        with patch.object(model, "mark_bones_dirty") as dirty:
            self.assertEqual(player.tick(0)[0].translation.x, 6.5)
            dirty.assert_called_once_with()
        self.assertEqual(player.previous_state, "b")
        self.assertEqual(player.state, "c")

    def test_completed_clip_can_hold_until_a_trigger_arrives(self):
        states = graph()
        states.add_trigger("land")
        states.add_transition("c", "a", trigger="land", duration=0)
        player = states.bind(make_model())
        player.play("c", fade=0)
        pose = player.tick(1)
        self.assertTrue(player.finished)
        self.assertIs(player.tick(1), pose)
        player.set_trigger("land")
        player.pause()
        player.tick(1)
        self.assertTrue(player.is_trigger_set("land"))
        player.resume()
        self.assertEqual(player.tick(0.25)[0].translation.x, 1)
        self.assertFalse(player.finished)
        self.assertFalse(player.is_trigger_set("land"))

    def test_one_shot_finishes_incoming_fade_then_returns_to_idle(self):
        states = AnimationGraph("idle")
        states.add_state("action", clip(10, 14), next_state="idle")
        states.add_state("idle", clip(0), loop=True)
        states.add_transition("action", "idle", duration=1, curve="linear")
        player = states.bind(make_model())
        player.play("action", fade=2)
        player.tick(1)
        self.assertFalse(player.finished)
        self.assertEqual(player.tick(1)[0].translation.x, 14)
        self.assertTrue(player.finished)
        self.assertTrue(player.is_playing)
        self.assertEqual(player.tick(0.25)[0].translation.x, 10.5)
        self.assertEqual(player.state, "idle")

    def test_conditions_precede_completion_and_manual_edges_stay_manual(self):
        states = graph()
        states.add_state("act", clip(3), next_state="a")
        states.add_trigger("override")
        states.add_transition("act", "b", trigger="override")
        states.add_transition("b", "c", duration=0)
        player = states.bind(make_model())
        player.play("act", fade=0)
        player.tick(1)
        player.set_trigger("override")
        player.tick(1)
        player.tick(1)
        self.assertEqual(player.state, "b")

    def test_invalid_rules_and_unresolved_completion_targets(self):
        states = graph()
        with self.assertRaises(ValueError):
            states.add_state("loop", clip(1), loop=True, next_state="a")
        with self.assertRaises(ValueError):
            states.add_state("none", None, next_state="a")
        with self.assertRaises(ValueError):
            states.add_transition("a", "a", condition=lambda p: True)
        with self.assertRaises(ValueError):
            states.add_transition("a", "b", trigger="missing")
        with self.assertRaises(TypeError):
            states.add_transition("a", "b", condition=True)
        with self.assertRaises(TypeError):
            states.add_transition("a", "b", priority=0.1)
        states.add_state("act", clip(1), next_state="rest")
        with self.assertRaisesRegex(ValueError, "rest"):
            states.bind(make_model())
        states.add_state("rest", clip(0), loop=True)
        with self.assertRaises(ValueError):
            states.add_transition("act", "rest", condition=lambda p: True)
        states.bind(make_model())
