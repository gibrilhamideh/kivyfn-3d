"""Verify sample ownership, conversion and WAV loading without a device."""

import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from kivyfn.three.audio.clip import AudioClip


class ClipTests(TestCase):
    def test_snapshot_is_contiguous_and_immutable(self):
        source = np.array([1, 0.5, 0, -0.5], dtype=np.float32)
        clip = AudioClip(source[::-1])
        source.fill(0)
        samples = clip.samples
        self.assertEqual(clip.sample_rate, 48000)
        self.assertEqual(len(clip), 4)
        self.assertEqual(clip.duration, 4 / 48000)
        self.assertEqual(samples.dtype, np.float32)
        self.assertTrue(samples.flags.c_contiguous)
        with self.assertRaises(ValueError):
            samples.setflags(write=True)
        samples.shape = (2, 2)
        np.testing.assert_array_equal(clip.samples, [-0.5, 0, 0.5, 1])

    def test_validate_before_narrowing_to_float32(self):
        for item in ([], 0, [[1]], [np.nan], [np.inf], [-2], [1 + 1e-10]):
            with self.subTest(item=item), self.assertRaises(ValueError):
                AudioClip(item)
        for item in ([True], [1j], ["0.5"]):
            with self.assertRaises(TypeError):
                AudioClip(item)

    def test_rates_checked_on_load_and_conversion(self):
        clip = AudioClip([0], np.int32(48000))
        self.assertIs(type(clip.sample_rate), int)
        for rate in (False, 48000.0, None, 0, -1, 384001):
            error = ValueError if type(rate) is int else TypeError
            with self.assertRaises(error):
                AudioClip([0], rate)
            with self.assertRaises(error):
                clip.resampled(rate)

    def test_resample_times_and_single_frame(self):
        clip = AudioClip([0, 1, 0], 24000)
        self.assertIs(clip.resampled(24000), clip)
        up = clip.resampled(48000)
        self.assertEqual(up.duration, clip.duration)
        np.testing.assert_array_equal(up.samples, [0, 0.5, 1, 0.5, 0, 0])
        down = up.resampled(24000)
        np.testing.assert_array_equal(down.samples, clip.samples)
        self.assertEqual(len(AudioClip([1]).resampled(8000)), 1)


class WaveTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.wav"

    def write(self, width, data, channels=1):
        with wave.open(str(self.path), "wb") as file:
            file.setparams((channels, width, 22050, 0, "NONE", ""))
            file.writeframes(data)

    def test_signed_and_unsigned_extrema_and_silence(self):
        for width in (1, 2, 3, 4):
            peak = 1 << (8 * width - 1)
            values = (0, 128, 255) if width == 1 else (-peak, 0, peak - 1)
            data = b"".join(
                n.to_bytes(width, "little", signed=width > 1) for n in values
            )
            self.write(width, data)
            clip = AudioClip.from_wav(self.path)
            self.assertEqual(clip.sample_rate, 22050)
            expected = np.array([-1, 0, 1 - 1 / peak], dtype=np.float32)
            np.testing.assert_array_equal(clip.samples, expected)

    def test_downmix_stereo_and_skip_padded_metadata(self):
        data = np.array([16384, -16384, 0, -32768], dtype="<i2")
        self.write(2, data.tobytes(), 2)
        raw = self.path.read_bytes()
        chunk = b"JUNK\x01\x00\x00\x00x\x00"
        body = raw[8:36] + chunk + raw[36:]
        self.path.write_bytes(b"RIFF" + len(body).to_bytes(4, "little") + body)
        clip = AudioClip.from_wav(str(self.path))
        np.testing.assert_array_equal(clip.samples, [0, -0.5])

    def test_reject_bad_headers_partial_frames_and_unsupported_formats(self):
        self.write(2, bytes(8))
        raw = self.path.read_bytes()
        for index, value in ((20, 3), (22, 3), (32, 4), (34, 12), (40, 7)):
            changed = bytearray(raw)
            changed[index] = value
            self.path.write_bytes(changed)
            with self.assertRaises(ValueError):
                AudioClip.from_wav(self.path)
        for invalid in (b"", b"bad input", raw[:-1], raw[:36]):
            self.path.write_bytes(invalid)
            with self.assertRaises(ValueError):
                AudioClip.from_wav(self.path)
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            AudioClip.from_wav(self.path)
