"""Timeline ordering, skipped events and independent camera samples."""

from unittest import TestCase

from kivyfn.three import (
    Camera,
    CameraKeyframe,
    CameraTrack,
    SequencePlayer,
    TimelineEvent,
)
from kivyfn.three.math.vector import Vector3
from kivyfn.three.timeline import Timeline


class SequenceTests(TestCase):
    def setUp(self):
        self.events = (
            TimelineEvent(0, "start"),
            TimelineEvent(1, "open", required=True),
            TimelineEvent(1, "sound"),
            TimelineEvent(2, "return", required=True),
        )

    def test_stable_order_across_stall_and_replay(self):
        a, b, c, d = self.events
        player = SequencePlayer(2, [d, b, a, c])
        self.assertEqual(player.advance(0), (a,))
        self.assertEqual(player.advance(0), ())
        self.assertEqual(player.advance(3), (b, c, d))
        self.assertTrue(player.finished)
        self.assertEqual(player.time, 2)
        self.assertEqual(player.advance(1), ())
        player.reset()
        self.assertEqual(player.advance(2), self.events)

    def test_identical_required_effects_at_every_skip_point(self):
        for t in (0, 0.5, 1, 1.5, 2):
            player = SequencePlayer(2, self.events)
            played = player.advance(t)
            skipped = player.skip()
            self.assertTrue(all(e.required for e in skipped))
            names = [e.name for e in played + skipped if e.required]
            self.assertEqual(names, ["open", "return"])
            self.assertEqual(player.skip(), ())
            self.assertTrue(player.finished)

    def test_fixed_steps_and_independent_clocks(self):
        player = SequencePlayer(2, self.events)
        other = SequencePlayer(2, self.events)
        cues = [e for _ in range(120) for e in player.advance(1 / 60)]
        self.assertEqual(tuple(cues), self.events)
        self.assertTrue(player.finished)
        self.assertEqual(other.time, 0)
        self.assertTrue(callable(Timeline.tween))

    def test_validation(self):
        with self.assertRaises(ValueError):
            SequencePlayer(1, self.events)
        for t in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                SequencePlayer(2).advance(t)
        with self.assertRaises(ValueError):
            TimelineEvent(0, " ")
        with self.assertRaises(TypeError):
            TimelineEvent(1, "cue", required=1)


def key(t, x, mode="linear"):
    return CameraKeyframe(t, Vector3(x, 2, 1), Vector3(x, 2, 0), 50 + x, mode)


class TrackTests(TestCase):
    def test_transition_into_key_and_cut_boundary(self):
        track = CameraTrack(
            [key(0, 0), key(1, 4), key(2, 8, "smoothstep"), key(3, 1, "cut")]
        )
        self.assertEqual(track.sample(-1).position.x, 0)
        self.assertEqual(track.sample(0.25).position.x, 1)
        self.assertEqual(track.sample(1.25).position.x, 4.625)
        self.assertEqual(track.sample(2.999).position.x, 8)
        self.assertEqual(track.sample(3).position.x, 1)
        self.assertEqual(track.sample(4).time, 3)

    def test_keys_samples_and_applied_camera_are_independent(self):
        first = key(0, 0)
        track = CameraTrack([first, key(1, 2)])
        first.position.x = 10
        frame = track.sample(0)
        frame.position.x = 5
        self.assertEqual(track.sample(0).position.x, 0)
        camera = Camera()
        frame = track.sample(0.5)
        frame.apply(camera)
        frame.position.x = 10
        self.assertEqual(camera.position, Vector3(1, 2, 1))
        self.assertEqual(camera.target, Vector3(1, 2, 0))
        self.assertEqual(camera.fov, 51)

    def test_opposing_directions_never_collapse(self):
        a = CameraKeyframe(0, Vector3.zero(), Vector3(0, 0, 1))
        b = CameraKeyframe(1, Vector3.zero(), Vector3(0, 0, -3))
        frame = CameraTrack([a, b]).sample(0.5)
        self.assertAlmostEqual(abs(frame.target.x), 2)
        self.assertAlmostEqual(frame.target.z, 0)

    def test_invalid_keys(self):
        for keys in ([], [key(0, 1)], [key(0, 1)] * 2, [key(1, 1), key(2, 2)]):
            with self.assertRaises(ValueError):
                CameraTrack(keys)
        with self.assertRaises(ValueError):
            key(1, 0, "missing")
        with self.assertRaises(ValueError):
            CameraKeyframe(0, Vector3.zero(), Vector3(0, 2, 0))
        with self.assertRaises(ValueError):
            key(0, 130)
