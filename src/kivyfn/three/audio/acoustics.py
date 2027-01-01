"""Control smoothing and a streaming direct-path obstruction filter."""

from __future__ import annotations

import numpy as np


class Fade:
    """A linear ramp that can change target partway through a block."""

    def __init__(self, value=None):
        self.value = self.target = value
        self.remaining = 0

    def block(self, target, frames, ramp):
        if self.value is None:
            self.value = self.target = target
        if target != self.target:
            self.target = target
            self.remaining = len(ramp)
        if not self.remaining:
            return target
        n = min(frames, self.remaining)
        gains = np.full(frames, target, np.float32)
        slope = (target - self.value) / self.remaining
        gains[:n] = self.value + ramp[:n] * slope
        self.remaining -= n
        self.value = self.value + slope * n if self.remaining else target
        return gains


def low_pass(rate):
    # Truncate an 850 Hz one-pole response after about five time constants.
    t = np.arange(max(2, round(rate * 0.001))) / rate
    kernel = np.exp(-2 * np.pi * 850 * t)
    return (kernel / kernel.sum()).astype(np.float32)


class Obstruction:
    """Crossfade to a quieter, muffled copy with a short FIR history."""

    def __init__(self, kernel, initial):
        self.fade = Fade(initial)
        self.kernel = kernel
        self.history = np.zeros(len(kernel) - 1, np.float32)

    @property
    def active(self):
        return self.fade.value != 0 or self.fade.remaining > 0

    def process(self, samples, amount, ramp):
        signal = np.concatenate((self.history, samples))
        self.history[:] = signal[-len(self.history):]
        muffled = np.convolve(signal, self.kernel, mode="valid")
        blend = self.fade.block(amount, len(samples), ramp)
        return samples + blend * (0.32 * muffled - samples)
