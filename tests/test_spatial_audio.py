"""Exercise spatial samples, timing, voice ownership and output failure."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from kivyfn.three import AudioClip, SpatialAudio
from kivyfn.three.math.vector import Vector3

ZERO = Vector3.zero()
RIGHT = Vector3(1, 0, 0)
UP = Vector3(0, 1, 0)
LOOK = Vector3(0, 0, -1)
SINK = "kivyfn.three.audio._sdl2.SDL2Output"


class MixerTests(TestCase):
    def setUp(self):
        self.mix = SpatialAudio(max_voices=2)
        self.addCleanup(self.mix.close)
        self.clip = AudioClip([0.5, 0.5])

    def loop(self, point=None, **options):
        return self.mix.play(self.clip, point, loop=True, **options)

    def test_follow_camera_and_rotate_up(self):
        cam = SimpleNamespace(position=ZERO, target=LOOK, up=UP)
        self.mix.listen(cam)
        self.loop(RIGHT)
        right = self.mix.mix(1)[0]
        self.assertEqual(tuple(right), (0, 16384))
        cam.target = -LOOK
        self.mix.listen(cam)
        block = self.mix.mix(240)
        np.testing.assert_array_equal(block[-1], right[::-1])
        self.assertTrue((np.diff(block[:, 0]) >= 0).all())
        self.assertTrue((np.diff(block[:, 1]) <= 0).all())
        cam.up = -UP
        self.mix.listen(cam)
        np.testing.assert_array_equal(self.mix.mix(240)[-1], right)

    def test_distance_range_height_and_reentry(self):
        voice = self.loop(RIGHT, min_distance=1, max_distance=5)
        self.assertEqual(self.mix.mix(1)[0, 1], 16384)
        voice.position = RIGHT * 3
        self.assertEqual(self.mix.mix(240)[-1, 1], 8192)
        voice.position = UP * 5
        self.assertFalse(self.mix.mix(241)[-1].any())
        self.assertEqual(voice.cursor, 0)
        self.mix.set_listener(UP * 5, LOOK)
        l, r = self.mix.mix(240)[-1]
        self.assertEqual(l, r)
        self.assertGreater(l, 0)

    def test_ambient_global_gain_and_clipping(self):
        self.mix.volume = 0.5
        v = self.loop(volume=0.5)
        self.mix.set_listener(RIGHT * 100, LOOK)
        np.testing.assert_array_equal(self.mix.mix(1), [[2896, 2896]])
        v.volume = 0
        self.assertFalse(self.mix.mix(240)[-1].any())
        self.mix.stop_all()
        self.mix.volume = 1
        for _ in range(2):
            self.mix.play(AudioClip([1, -1]))
        output = self.mix.mix(3)
        self.assertEqual(output.dtype, np.int16)
        np.testing.assert_equal(output[:, 0], [32767, -32767, 0])

    def test_loop_wrap_and_block_boundaries(self):
        cycle = AudioClip([1, -1, 0])
        v = self.mix.play(cycle, RIGHT, loop=True)
        actual = np.vstack([self.mix.mix(n) for n in (0, 2, 13, 1)])
        expected = np.resize([32767, -32767, 0], 16)
        np.testing.assert_equal(actual[:, 1], expected)
        self.assertEqual(v.cursor, 1)
        v.pause()
        self.assertFalse(self.mix.mix(11).any())
        self.assertEqual(v.cursor, 1)
        v.resume()
        self.assertEqual(self.mix.mix(1)[0, 1], -32767)

    def test_gain_ramp_is_independent_of_block_size(self):
        def transition(sizes):
            self.mix.stop_all()
            voice = self.loop(RIGHT)
            self.mix.mix(1)
            voice.position = -RIGHT
            return np.vstack([self.mix.mix(n) for n in sizes])

        a = transition([240])
        b = transition([32, 99, 72, 36, 1])
        np.testing.assert_allclose(a, b, atol=1)

    def test_pause_and_one_shot_completion_after_rate_conversion(self):
        v = self.mix.play(AudioClip([1, 0], 24000), RIGHT)
        self.mix.mix(1)
        self.mix.pause()
        self.assertFalse(v.playing)
        self.assertFalse(self.mix.mix(100).any())
        self.assertEqual(v.cursor, 1)
        self.mix.resume()
        data = self.mix.mix(5)
        np.testing.assert_equal(data[:, 1], [16384, 0, 0, 0, 0])
        self.assertTrue(v.stopped)
        v.resume()
        self.assertFalse(v.playing)
        self.assertEqual(self.mix.active_count, 0)

    def test_priority_and_ties_are_predictable(self):
        a = self.loop()
        b = self.loop()
        a.pause()
        self.assertIsNone(self.loop())
        self.assertIsNone(self.loop(priority=-1))
        c = self.loop(priority=1)
        self.assertTrue(a.stopped)
        self.assertTrue(b.playing and c.playing)
        self.assertEqual((self.mix.rejected, self.mix.stolen), (2, 1))
        c.stop()
        c.stop()
        self.assertEqual(self.mix.active_count, 1)
        self.mix.close()
        self.assertTrue(b.stopped)
        self.assertEqual(self.mix.active_count, 0)
        with self.assertRaises(RuntimeError):
            self.loop()

    def test_invalid_inputs_do_not_mutate_listener_or_steal(self):
        a = self.loop(RIGHT)
        b = self.loop()
        for bad in (UP, ZERO, Vector3(float("nan"), 0, 0)):
            with self.assertRaises(ValueError):
                self.mix.set_listener(RIGHT, bad)
        for kw in ({"min_distance": 30}, {"volume": -1}, {"max_distance": 0}):
            with self.assertRaises(ValueError):
                self.loop(priority=5, **kw)
        self.assertTrue(a.playing and b.playing)
        b.stop()
        self.assertEqual(tuple(self.mix.mix(1)[0]), (0, 16384))
        with self.assertRaises(ValueError):
            self.mix.mix(-1)
        with self.assertRaises(TypeError):
            SpatialAudio(max_voices=True)
        with self.assertRaises(ValueError):
            SpatialAudio(max_voices=0)

    def test_device_queue_uses_consumption_not_render_delta(self):
        device = Mock(queued_frames=0)
        with patch(SINK, return_value=device) as factory:
            self.assertTrue(self.mix.open_output(buffer_ms=50))
            self.assertTrue(self.mix.open_output())
            factory.assert_called_once_with(48000)
        v = self.loop(RIGHT)
        self.assertEqual(self.mix.pump(), 2400)
        device.pause.assert_called_once_with(False)
        device.queued_frames = 2400
        self.assertEqual(self.mix.pump(), 0)
        self.mix.pause()
        device.queued_frames = 1999
        self.assertEqual(self.mix.pump(), 0)
        self.assertEqual(v.cursor, 0)
        self.mix.resume()
        self.assertEqual(self.mix.pump(), 401)
        self.assertEqual(v.cursor, 1)
        self.mix.stop_all()
        device.clear.assert_called_once()
        device.pause.assert_called_with(True)
        self.assertTrue(v.stopped)
        self.mix.close()
        self.mix.close()
        device.close.assert_called_once()
        self.assertFalse(self.mix.output_active)

    def test_unavailable_then_failed_device_keeps_offline_mixer(self):
        self.loop(RIGHT)
        with patch(SINK, side_effect=OSError("busy")):
            self.assertFalse(self.mix.open_output())
        self.assertIn("busy", self.mix.output_error)
        self.assertEqual(self.mix.pump(), 0)
        self.assertTrue(self.mix.mix(2).any())
        device = Mock(queued_frames=0)
        device.write.side_effect = OSError("disconnected")
        with patch(SINK, return_value=device):
            self.assertTrue(self.mix.open_output())
        self.assertIsNone(self.mix.output_error)
        self.assertEqual(self.mix.pump(), 0)
        self.assertFalse(self.mix.output_active)
        device.close.assert_called_once()
        self.assertIn("disconnected", self.mix.output_error)
        self.assertTrue(self.mix.mix(2).any())
