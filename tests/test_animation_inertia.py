"""Exercise finite-duration inertial transitions using small local poses."""

from unittest import TestCase
from unittest.mock import patch

from test_animation_graph import clip
from test_skinning import make_model

from kivyfn.three import AnimationGraph, Blend1D, SkeletonPose
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3


def graph():
    states = AnimationGraph("a", default_fade=0.2, default_source="inertial")
    states.add_state("a", clip(0, 4), loop=True)
    states.add_state("b", clip(0.4, 4.4), loop=True)
    states.add_state("c", clip(1))
    return states


def x(player, dt):
    return player.tick(dt, apply=False)[0].translation.x


def moving(states=None):
    player = (states or graph()).bind(make_model())
    x(player, 0.06)
    x(player, 0.04)
    return player


class InertialTests(TestCase):
    def test_matching_velocities_keep_moving_to_exact_target(self):
        player = moving()
        player.play("b")
        self.assertAlmostEqual(x(player, 0), 0.4)
        for i in range(1, 6):
            self.assertAlmostEqual(x(player, 0.04), 0.4 + 0.16 * i)
        self.assertFalse(player.is_transitioning)
        self.assertEqual(player.transition_weight, 1.0)
        self.assertAlmostEqual(x(player, 0.1), 1.6)

    def test_mutable_sampler_destination_only_and_single_submission(self):
        model = make_model()
        pose = SkeletonPose(model.skin.skeleton)
        calls = []

        def sample(name, time):
            calls.append(name)
            pose[0].translation.x = 2 * time if name == "a" else 1
            return pose

        states = AnimationGraph("a")
        states.add_state("a", None)
        states.add_state("b", None)
        states.add_transition("a", "b", source="inertial", duration=0.2)
        player = states.bind(model, sample=sample)
        x(player, 0.01)
        x(player, 0.09)
        # External post-processing should never become the outgoing pose.
        model.skin.skeleton.set_bone_translation(0, Vector3(99, 0, 0))
        player.play("b")
        with patch.object(model, "mark_bones_dirty") as dirty:
            value = player.tick(0.1)[0].translation.x
            dirty.assert_called_once_with()
        self.assertAlmostEqual(value, 0.7)
        self.assertEqual(calls, ["a", "a", "b"])
        self.assertAlmostEqual(x(player, 0.1), 1)
        self.assertEqual(pose[0].translation.x, 1)

    def test_short_rotation_arc_sign_flip_and_positive_scale(self):
        model = make_model()
        pose = SkeletonPose(model.skin.skeleton)
        axis = Vector3(0, 1, 0)

        def sample(name, time):
            angle = 170 + time * 100 if name == "a" else 180
            q = Quaternion.from_axis_angle(axis, angle)
            pose[0].rotation = -q if time > 0.09 else q
            pose[0].scale = Vector3(10 if time < 0.06 else 0.1, 1, 1)
            pose[1].rotation = -q if name == "b" else q
            return pose

        player = graph().bind(model, sample=sample)
        x(player, 0.05)
        x(player, 0.05)
        player.play("b")
        result = player.tick(0.1, apply=False)
        expected = Quaternion.from_axis_angle(axis, 185)
        for bone in result:
            self.assertAlmostEqual(abs(bone.rotation.dot(expected)), 1)
            self.assertAlmostEqual(bone.rotation.magnitude(), 1)
        self.assertGreater(result[0].scale.x, 0)
        self.assertLess(result[0].scale.x, 0.1)
        self.assertEqual(player.tick(0.1)[0].scale.x, 0.1)

    def test_interruption_uses_actual_mixed_velocity_before_ik(self):
        player = moving()
        player.play("c")
        a = x(player, 0.05)
        b = x(player, 0.02)
        player.play("a")
        self.assertAlmostEqual(x(player, 0), b)
        step = 1e-7
        self.assertAlmostEqual(
            (x(player, step) - b) / step, (b - a) / 0.02, places=4
        )
        self.assertEqual(player.previous_state, "c")
        self.assertAlmostEqual(x(player, 0.3), 4 * (step + 0.3))

    def test_pause_cut_reset_stop_and_long_frame(self):
        player = moving()
        player.play("b")
        player.pause()
        self.assertAlmostEqual(x(player, 2), 0.4)
        player.resume()
        self.assertAlmostEqual(x(player, 0.05), 0.6)
        player.play("a", fade=0)
        self.assertAlmostEqual(x(player, 0.05), 0.2)
        player.play("c")
        self.assertAlmostEqual(x(player, 0.1), 0.6)
        player.stop()
        self.assertIsNone(player.tick(1))
        player.play("b")
        self.assertAlmostEqual(x(player, 0.05), 0.6)
        player.reset()
        player.play("c")
        self.assertAlmostEqual(x(player, 0.1), 0.5)
        self.assertEqual(x(player, 2), 1)
        self.assertTrue(player.finished)

    def test_stationary_held_endpoint_and_discontinuous_samples(self):
        for dt in (0, 1e-9, 0.3):
            player = moving()
            before = x(player, dt)
            player.play("c")
            self.assertAlmostEqual(x(player, 0.1), (before + 1) / 2)
        states = graph()
        states.add_state("end", clip(0, 2))
        player = states.bind(make_model())
        player.play("end", fade=0)
        x(player, 0.95)
        x(player, 0.05)
        x(player, 0.02)
        player.play("c")
        self.assertAlmostEqual(x(player, 0.1), 1.5)

    def test_cut_then_fade_before_tick_discards_old_velocity(self):
        player = moving()
        player.play("c", fade=0)
        player.play("a")
        self.assertAlmostEqual(x(player, 0.1), 0.7)

    def test_toggle_does_not_change_an_active_blend_or_another_player(self):
        states = graph()
        a, b = moving(states), moving(states)
        a.inertialization_enabled = False
        a.play("b")
        b.play("b")
        b.inertialization_enabled = False
        self.assertAlmostEqual(x(a, 0.1), 0.6)
        self.assertAlmostEqual(x(b, 0.1), 0.8)
        b.inertialization_enabled = True
        b.play("c")
        self.assertAlmostEqual(x(b, 0.1), 0.9)

    def test_tree_clock_and_trigger_preserve_markers(self):
        states = graph()
        states.add_parameter("weight", 0.5)
        tree = Blend1D("weight", [(0, "a"), (1, "b")])
        states.add_state("gait", tree, loop=True)
        states.add_sync_group(
            "step", reference="a", markers={"a": {"L": 0.2}, "b": {"L": 0.2}}
        )
        states.add_trigger("go")
        states.add_transition("a", "gait", trigger="go")
        player = moving(states)
        player.set_trigger("go")
        pose = player.tick(0.1, phase=0.2, apply=False)
        self.assertAlmostEqual(pose[0].translation.x, 0.9)
        self.assertEqual(player.crossed_markers, ("L",))
        self.assertEqual(player.state, "gait")
        player.tick(0.1, phase=0.3)
        self.assertEqual(player.crossed_markers, ())
        self.assertAlmostEqual(player.phase, 0.3)

    def test_linear_inertia_rejected_and_other_modes_unchanged(self):
        states = graph()
        with self.assertRaises(ValueError):
            states.add_transition("a", "b", curve="linear")
        states.add_transition("a", "b", source="snapshot", curve="linear")
        states.add_transition("a", "c", source="live")
        player = moving(states)
        player.play("b")
        self.assertAlmostEqual(x(player, 0.1), 0.6)
        player = moving(states)
        player.play("c")
        self.assertAlmostEqual(x(player, 0.1), 0.9)
        simple = AnimationGraph("a")
        simple.add_state("a", clip(0))
        self.assertIsNone(simple.bind(make_model())._history)
