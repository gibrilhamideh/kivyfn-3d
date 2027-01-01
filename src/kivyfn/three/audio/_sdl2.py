"""Queue stereo PCM through Kivy's SDL2 without native Python callbacks."""

import ctypes as ct
import sys

import numpy as np

_AUDIO = 0x10
_S16 = 0x8010 if sys.byteorder == "little" else 0x9010
_FRAME_BYTES = 4


class _AudioSpec(ct.Structure):
    _fields_ = [
        ("freq", ct.c_int),
        ("format", ct.c_uint16),
        ("channels", ct.c_uint8),
        ("silence", ct.c_uint8),
        ("samples", ct.c_uint16),
        ("padding", ct.c_uint16),
        ("size", ct.c_uint32),
        ("callback", ct.c_void_p),
        ("userdata", ct.c_void_p),
    ]


def _functions():
    # Resolve the complete API before acquiring a subsystem reference.
    from kivyfn.three.graphics.gl._sdl2 import _loaded_sdl

    sdl = _loaded_sdl()
    spec = ct.POINTER(_AudioSpec)
    u, i = ct.c_uint32, ct.c_int
    for name, result, args in (
        ("SDL_GetError", ct.c_char_p, []),
        ("SDL_InitSubSystem", i, [u]),
        ("SDL_QuitSubSystem", None, [u]),
        ("SDL_OpenAudioDevice", u, [ct.c_char_p, i, spec, spec, i]),
        ("SDL_PauseAudioDevice", None, [u, i]),
        ("SDL_GetAudioDeviceStatus", i, [u]),
        ("SDL_GetQueuedAudioSize", u, [u]),
        ("SDL_ClearQueuedAudio", None, [u]),
        ("SDL_QueueAudio", i, [u, ct.c_void_p, u]),
        ("SDL_CloseAudioDevice", None, [u]),
    ):
        function = getattr(sdl, name, None)
        if function is None:
            raise OSError(f"Missing SDL2 entry point {name}.")
        function.restype, function.argtypes = result, args
    return sdl


def _error(sdl):
    message = sdl.SDL_GetError() or b"SDL2 audio unavailable."
    return OSError(message.decode("utf-8", errors="replace"))


class SDL2Output:
    """One initially paused playback device owned by the calling thread."""

    def __init__(self, sample_rate: int):
        # Keep even low-rate playback blocks short. Tiny rates used for
        # offline mixing would make SDL's device shutdown wait for seconds.
        if not 8000 <= sample_rate <= 384000:
            raise OSError("SDL2 output requires 8000 to 384000 Hz.")
        samples = 512 if sample_rate >= 32000 else 256
        if sample_rate < 16000:
            samples = 128
        spec = _AudioSpec(
            freq=sample_rate, format=_S16, channels=2, samples=samples
        )
        sdl = self._sdl = _functions()
        self._device = 0
        if sdl.SDL_InitSubSystem(_AUDIO) != 0:
            raise _error(sdl)
        try:
            # Let SDL convert to the hardware format if necessary. A null
            # callback enables its copy-on-submit queue.
            self._device = sdl.SDL_OpenAudioDevice(
                None, 0, ct.byref(spec), None, 0
            )
            if not self._device:
                raise _error(sdl)
        finally:
            if not self._device:
                sdl.SDL_QuitSubSystem(_AUDIO)

    @property
    def _id(self) -> int:
        if not self._device:
            raise OSError("Audio output is closed.")
        return self._device

    @property
    def queued_frames(self) -> int:
        device = self._id
        if not self._sdl.SDL_GetAudioDeviceStatus(device):
            raise OSError("SDL2 audio device stopped.")
        return self._sdl.SDL_GetQueuedAudioSize(device) // _FRAME_BYTES

    def write(self, pcm: np.ndarray) -> None:
        device = self._id
        if not isinstance(pcm, np.ndarray) or pcm.dtype != np.int16:
            raise TypeError("Expected a native int16 array.")
        if (
            pcm.ndim != 2
            or pcm.shape[1] != 2
            or not pcm.flags.c_contiguous
            or pcm.nbytes >= 2**32
        ):
            raise ValueError("Expected a contiguous stereo frame buffer.")
        if not pcm.size:
            return
        if self._sdl.SDL_QueueAudio(device, pcm.ctypes.data, pcm.nbytes):
            raise _error(self._sdl)

    def pause(self, paused: bool) -> None:
        self._sdl.SDL_PauseAudioDevice(self._id, int(paused))

    def clear(self) -> None:
        self._sdl.SDL_ClearQueuedAudio(self._id)

    def close(self) -> None:
        if self._device:
            device, self._device = self._device, 0
            self._sdl.SDL_CloseAudioDevice(device)
            self._sdl.SDL_QuitSubSystem(_AUDIO)
