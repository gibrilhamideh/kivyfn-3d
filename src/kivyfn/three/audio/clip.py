"""Immutable mono samples for sharing among spatial audio sources."""

from __future__ import annotations

from numbers import Integral
from pathlib import Path
from struct import unpack_from

import numpy as np
from numpy.typing import ArrayLike, NDArray


def check_rate(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("Expected an integer sample rate.")
    if not 1 <= value <= 384000:
        raise ValueError("Sample rate must be between 1 and 384000 Hz.")
    return int(value)


def _pcm(data, bits):
    if bits == 8:
        values = np.frombuffer(data, np.uint8).astype(np.float32)
        return (values - 128) / 128
    if bits == 24:
        # Shift into the high bytes of a signed int32 to preserve the sign.
        packed = np.frombuffer(data, np.uint8).reshape(-1, 3)
        wide = np.zeros((len(packed), 4), np.uint8)
        wide[:, 1:] = packed
        data, bits = wide, 32
    values = np.frombuffer(data, "<i2" if bits == 16 else "<i4")
    return values.astype(np.float32) * (2.0 ** (1 - bits))


def _wav(raw):
    # Check the actual bit depth and block alignment before decoding. The
    # standard wave reader rounds up sample widths and drops partial frames.
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Expected a little-endian WAV file.")
    end = 8 + unpack_from("<I", raw, 4)[0]
    if end > len(raw):
        raise ValueError("Truncated WAV file.")
    offset = 12
    fmt = None
    while offset + 8 <= end:
        name, size = unpack_from("<4sI", raw, offset)
        offset += 8
        if offset + size > end:
            raise ValueError("Truncated WAV chunk.")
        if name == b"fmt ":
            if size < 16 or fmt is not None:
                raise ValueError("Invalid WAV format chunk.")
            fmt = unpack_from("<HHIIHH", raw, offset)
        elif name == b"data":
            if fmt is None:
                raise ValueError("Missing WAV format chunk.")
            kind, channels, rate, speed, stride, bits = fmt
            if kind != 1 or bits not in (8, 16, 24, 32):
                raise ValueError("Expected 8, 16, 24 or 32-bit integer PCM.")
            if channels not in (1, 2):
                raise ValueError("Expected mono or stereo audio.")
            check_rate(rate)
            if stride != channels * (bits // 8) or speed != rate * stride:
                raise ValueError("Invalid WAV frame layout.")
            if not size or size % stride:
                raise ValueError("Expected complete WAV frames.")
            samples = _pcm(memoryview(raw)[offset : offset + size], bits)
            if channels == 2:
                samples = samples.reshape(-1, 2).mean(axis=1)
            return samples, rate
        offset += size + (size & 1)
    raise ValueError("Missing WAV data chunk.")


class AudioClip:
    """A reusable, normalized mono clip resident in memory."""

    __slots__ = ("_samples", "_sample_rate")

    def __init__(self, samples: ArrayLike, sample_rate: int = 48000):
        self._sample_rate = check_rate(sample_rate)
        values = np.asarray(samples)
        if values.ndim != 1 or not values.size:
            raise ValueError("Expected a nonempty mono sample array.")
        if values.dtype.kind not in "iuf":
            raise TypeError("Samples must be real numbers.")
        if not (values.min() >= -1 and values.max() <= 1):
            raise ValueError("Samples must be finite and in [-1, 1].")
        data = values.astype(np.float32, copy=False).tobytes()
        self._samples = np.frombuffer(data, np.float32)

    @classmethod
    def from_wav(cls, path: str | Path) -> AudioClip:
        """Decode integer PCM and average stereo channels to mono."""
        return cls(*_wav(Path(path).read_bytes()))

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def samples(self) -> NDArray[np.float32]:
        """Read-only mono samples. This view has an independent shape."""
        return self._samples.view()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def duration(self) -> float:
        """Duration in seconds."""
        return len(self) / self._sample_rate

    def resampled(self, sample_rate: int) -> AudioClip:
        """Prepare a clip at another rate using linear interpolation."""
        rate = check_rate(sample_rate)
        if rate == self._sample_rate:
            return self
        count = max(1, round(len(self) * rate / self._sample_rate))
        times = np.arange(count, dtype=np.float64) * (self._sample_rate / rate)
        samples = np.interp(times, np.arange(len(self)), self._samples)
        return AudioClip(samples, rate)
