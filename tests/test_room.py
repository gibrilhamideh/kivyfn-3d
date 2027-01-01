"""Impulse responses, damping, tail retirement and block continuity."""

from unittest import TestCase

import numpy as np

from kivyfn.three.audio.room import RoomReverb


class ReverbTests(TestCase):
    def test_early_reflections_and_decay_scale_with_sample_rate(self):
        for rate in (8000, 44100, 48000, 192000):
            with self.subTest(rate=rate):
                room = RoomReverb(rate)
                impulse = np.zeros(rate, np.float32)
                impulse[0] = 1
                out = room.process(impulse)
                self.assertEqual(out.shape, (rate, 2))
                self.assertEqual(out.dtype, np.float32)
                self.assertTrue(np.isfinite(out).all())
                first = np.flatnonzero(out[:, 0])[0] / rate
                self.assertAlmostEqual(first, 0.015, delta=0.001)
                self.assertLess(abs(np.corrcoef(out.T)[0, 1]), 0.12)
                power = np.sum(out * out, axis=0)
                self.assertTrue(np.all((power > 0.1) & (power < 0.3)))
                parts = np.array_split(out, 10)
                energy = np.array([np.sum(block**2) for block in parts])
                self.assertTrue((np.diff(energy) < 0).all())

    def test_feedback_damps_high_frequencies(self):
        room = RoomReverb(48000)
        impulse = np.zeros(24000, np.float32)
        impulse[0] = 1
        out = room.process(impulse)
        # The two-tap filter suppresses rapid sign changes in the tail.
        tail = out[9600:]
        changes = np.sum(np.diff(tail, axis=0) ** 2)
        self.assertLess(changes, np.sum(tail**2) * 0.5)

    def test_partial_blocks_and_repeated_wraps(self):
        room = RoomReverb(44100)
        rng = np.random.default_rng(17)
        signal = rng.uniform(-0.2, 0.2, 4096).astype(np.float32)
        original = signal.copy()
        signal = np.pad(signal, (9, 70000))
        signal[-50:] = original[:50]
        expected = room.process(signal)
        room.clear()
        offsets = np.cumsum([9, 1, 0, 207, 655, 21, 3407, 1153, 60123, 2817])
        actual = [room.process(part) for part in np.split(signal, offsets)]
        np.testing.assert_allclose(np.concatenate(actual), expected, atol=1e-6)
        np.testing.assert_array_equal(signal[9:4105], original)

    def test_retirement_clear_and_custom_decay(self):
        room = RoomReverb(8000, decay=0.3)
        self.assertFalse(room.active)
        room.process(np.array([1], np.float32))
        self.assertTrue(room.active)
        self.assertEqual(room.process([]).shape, (0, 2))
        self.assertTrue(room.active)
        self.assertTrue(room.process(np.zeros(1000)).any())
        self.assertTrue(room.active)
        tail = room.process(np.zeros(4000))
        self.assertFalse(room.active)
        self.assertTrue(tail.any())
        self.assertFalse(tail[-200:].any())
        room.process(np.ones(300))
        room.clear()
        self.assertFalse(room.active)
        self.assertFalse(room.process(np.zeros(4000)).any())

    def test_bad_settings(self):
        for decay in (0, -1, float("nan"), 5.1):
            with self.assertRaises(ValueError):
                RoomReverb(48000, decay=decay)
        with self.assertRaises(ValueError):
            RoomReverb(48000).process(np.zeros((128, 2)))
