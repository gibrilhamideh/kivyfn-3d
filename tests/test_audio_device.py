"""SDL2 queue ownership, native stereo format and graceful rejection."""

import os
from time import monotonic, sleep
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from kivyfn.three.audio._sdl2 import SDL2Output
from kivyfn.three.graphics.gl import _sdl2


class AudioDeviceTests(TestCase):
    def setUp(self):
        self.sdl = sdl = Mock()
        sdl.SDL_InitSubSystem.return_value = 0
        sdl.SDL_OpenAudioDevice.return_value = 17
        sdl.SDL_QueueAudio.return_value = 0
        sdl.SDL_GetAudioDeviceStatus.return_value = 2
        sdl.SDL_GetQueuedAudioSize.return_value = 24
        sdl.SDL_GetError.return_value = b"device busy"
        loader = patch.object(_sdl2, "_loaded_sdl", return_value=sdl)
        loader.start()
        self.addCleanup(loader.stop)

    def test_missing_entry_point_never_starts_audio(self):
        self.sdl.SDL_QueueAudio = None
        with self.assertRaisesRegex(OSError, "SDL_QueueAudio"):
            SDL2Output(48000)
        self.sdl.SDL_InitSubSystem.assert_not_called()

    def test_offline_rate_never_opens_device(self):
        with self.assertRaises(OSError):
            SDL2Output(10)
        self.sdl.SDL_InitSubSystem.assert_not_called()

    def test_failed_initialization_releases_no_other_references(self):
        self.sdl.SDL_InitSubSystem.return_value = -1
        with self.assertRaisesRegex(OSError, "device busy"):
            SDL2Output(48000)
        self.sdl.SDL_OpenAudioDevice.assert_not_called()
        self.sdl.SDL_QuitSubSystem.assert_not_called()

    def test_failed_open_balances_subsystem(self):
        self.sdl.SDL_OpenAudioDevice.return_value = 0
        with self.assertRaisesRegex(OSError, "device busy"):
            SDL2Output(44100)
        self.sdl.SDL_CloseAudioDevice.assert_not_called()
        self.sdl.SDL_QuitSubSystem.assert_called_once_with(0x10)

    def test_queue_uses_byte_sizes_and_close_is_idempotent(self):
        out = SDL2Output(48000)
        self.sdl.SDL_InitSubSystem.assert_called_once_with(0x10)
        pcm = np.zeros((6, 2), np.int16)
        out.write(pcm)
        self.sdl.SDL_QueueAudio.assert_called_once_with(
            17, pcm.ctypes.data, pcm.nbytes
        )
        self.assertEqual(out.queued_frames, 6)
        out.pause(False)
        self.sdl.SDL_PauseAudioDevice.assert_called_once_with(17, 0)
        out.close()
        out.close()
        self.sdl.SDL_CloseAudioDevice.assert_called_once_with(17)
        self.sdl.SDL_QuitSubSystem.assert_called_once_with(0x10)
        with self.assertRaises(OSError):
            out.write(pcm)
        with self.assertRaises(OSError):
            out.pause(True)

    def test_invalid_buffers_never_reach_native_code(self):
        out = SDL2Output(48000)
        self.addCleanup(out.close)
        pcm = np.zeros((6, 2), np.int16)
        with self.assertRaises(TypeError):
            out.write(pcm.astype(np.float32))
        for bad in (pcm[::2], pcm.ravel(), pcm[:, :1]):
            with self.assertRaises(ValueError):
                out.write(bad)
        out.write(pcm[:0])
        self.sdl.SDL_QueueAudio.assert_not_called()

    def test_queue_error_and_disconnection(self):
        out = SDL2Output(48000)
        self.addCleanup(out.close)
        self.sdl.SDL_QueueAudio.return_value = -1
        with self.assertRaisesRegex(OSError, "device busy"):
            out.write(np.zeros((128, 2), np.int16))
        self.sdl.SDL_GetAudioDeviceStatus.return_value = 0
        with self.assertRaisesRegex(OSError, "stopped"):
            _ = out.queued_frames


@skipUnless(os.getenv("SDL_AUDIODRIVER") == "dummy", "Requires SDL dummy")
class AudioQueueSmokeTests(TestCase):
    def test_kivy_loaded_sdl2_pauses_drains_and_reopens(self):
        from kivy.core.window import Window

        self.assertIsNotNone(Window)
        for rate in (48000, 44100):
            out = SDL2Output(rate)
            try:
                out.write(np.zeros((2048, 2), np.int16))
                self.assertEqual(out.queued_frames, 2048)
                out.pause(False)
                deadline = monotonic() + 1
                while out.queued_frames and monotonic() < deadline:
                    sleep(0.01)
                self.assertEqual(out.queued_frames, 0)
                out.pause(True)
                out.write(np.zeros((512, 2), np.int16))
                self.assertEqual(out.queued_frames, 512)
                out.clear()
                self.assertEqual(out.queued_frames, 0)
            finally:
                out.close()
