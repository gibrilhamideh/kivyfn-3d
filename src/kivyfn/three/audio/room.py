"""Stereo reverb with a shared eight-line feedback delay network."""

from __future__ import annotations

import numpy as np

from kivyfn.three.math._validation import number

from .clip import check_rate

# Uneven first reflections, in samples at 48 kHz. Use the same travel times
# at other rates. The two orthogonal pickups give each ear different echoes.
_DELAYS = (709, 911, 1091, 1277, 1499, 1697, 1879, 2137)
_SEND = (1, 1, -1, 1, 1, -1, 1, 1)
_LEFT = (1, 1, -1, -1, -1, 1, 1, -1)
_RIGHT = (1, -1, -1, -1, 1, -1, -1, -1)


def check_decay(decay):
    decay = number(decay)
    if not 0.1 <= decay <= 5.0:
        raise ValueError("Reverb decay must be in [0.1, 5] seconds.")
    return decay


class RoomReverb:
    """Return wet stereo from a mono send. Decay is low-band RT60 in seconds.

    The first reflections arrive after about 15 ms. An orthogonal junction
    scatters each echo into all eight delay lines. Per-line attenuation sets
    the decay time and a two-tap low-pass darkens successive reflections.
    """

    def __init__(self, rate: int, *, decay: float = 0.72):
        rate = check_rate(rate)
        decay = check_decay(decay)
        delays = np.rint(np.array(_DELAYS) * (rate / 48000)).astype(np.intp)
        delays = np.maximum(delays, 1)
        self._step = int(delays.min())
        self._size = int(delays.max())
        self._tail = self._size + round(1.8 * decay * rate)
        # Precompute the eight read heads for every position in the ring.
        frame = np.arange(self._size)[:, None]
        self._read = ((frame - delays) % self._size) * 8 + np.arange(8)
        self._ring = np.zeros(self._size * 8, np.float32)
        self._write = self._ring.reshape(-1, 8)
        self._last = np.zeros(8, np.float32)
        self._at = self._remaining = 0

        # A normalized Hadamard transform conserves energy before damping.
        # Fold the 1/2 for the two-tap average into the feedback gains.
        pair = np.array([[1, 1], [1, -1]])
        scatter = np.kron(np.kron(pair, pair), pair)
        gain = 0.5 * 10.0 ** (-3.0 * delays / (rate * decay))
        feedback = scatter * gain[:, None]
        matrix = np.column_stack((feedback, _LEFT, _RIGHT))
        self._mix = (matrix / np.sqrt(8)).astype(np.float32)
        self._send = (np.array(_SEND) / np.sqrt(8)).astype(np.float32)

    @property
    def active(self) -> bool:
        """Whether an earlier input still has a pending tail."""
        return self._remaining > 0

    def clear(self) -> None:
        """Discard the current tail, including filter history."""
        self._ring.fill(0)
        self._last.fill(0)
        self._at = self._remaining = 0

    def process(self, mono: np.ndarray) -> np.ndarray:
        """Advance exactly one block, including silence after a sound ends."""
        mono = np.asarray(mono, dtype=np.float32)
        if mono.ndim != 1:
            raise ValueError("Expected a mono reverb send.")
        wet = np.zeros((len(mono), 2), np.float32)
        start = 0
        while start < len(mono):
            if not self._remaining:
                if not mono[start:].any():
                    break
                self._remaining = self._tail

            # No output in this chunk can depend on a write to this chunk.
            at = self._at
            n = min(self._step, self._size - at, self._remaining)
            block = mono[start:start + n]
            end = at + len(block)
            echoes = self._ring[self._read[at:end]] @ self._mix
            wet[start:start + len(block)] = echoes[:, 8:]
            line = self._write[at:end]
            line[0] = self._last
            line[1:] = echoes[:-1, :8]
            self._last[:] = echoes[-1, :8]
            line += echoes[:, :8]
            line += block[:, None] * self._send
            self._at = end % self._size
            start += len(block)

            # Retire after roughly 108 dB of decay, measured from the
            # final nonzero sample, independent of audio callback size.
            if block[-1]:
                self._remaining = self._tail
            elif block.any():
                self._remaining = self._tail - int(np.argmax(block[::-1] != 0))
            else:
                self._remaining -= len(block)
                if not self._remaining:
                    self.clear()
        return wet
