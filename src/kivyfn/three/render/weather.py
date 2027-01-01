"""Renderer-independent weather values driven by the simulation clock."""

from __future__ import annotations

from dataclasses import dataclass

from kivyfn.three.math._validation import number


@dataclass(frozen=True, slots=True, kw_only=True)
class Weather:
    """Independent normalized precipitation, low mist and cloud cover."""

    rain: float = 0.0
    mist: float = 0.0
    overcast: float = 0.0

    def __post_init__(self):
        for name in ("rain", "mist", "overcast"):
            level = number(getattr(self, name))
            if not 0 <= level <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")
            object.__setattr__(self, name, level)


class WeatherController:
    """Interpolate from the current conditions, including on interruption."""

    def __init__(self, initial: Weather = Weather()):
        self._current = initial
        self.transition_to(initial)

    @property
    def current(self) -> Weather:
        return self._current

    @property
    def target(self) -> Weather:
        return self._target

    def transition_to(self, target: Weather, duration: float = 0.0) -> None:
        """Reach target in duration seconds. Zero switches immediately."""
        if not isinstance(target, Weather):
            raise TypeError("Expected a Weather target.")
        duration = number(duration)
        if duration < 0:
            raise ValueError("Duration must be nonnegative.")
        self._target = target
        self._start = self._current if duration else target
        self._current = self._start
        self._elapsed = 0.0
        self._duration = duration if target != self._current else 0.0

    def tick(self, dt: float) -> Weather:
        """Advance by elapsed seconds, returning the new immutable sample."""
        dt = number(dt)
        if dt < 0:
            raise ValueError("Elapsed seconds must be nonnegative.")
        if not self._duration or not dt:
            return self._current
        self._elapsed += dt
        if self._elapsed >= self._duration:
            self._current = self._target
            self._duration = 0.0
        else:
            t = self._elapsed / self._duration
            t = t * t * (3 - 2 * t)
            a, b = self._start, self._target
            self._current = Weather(
                rain=a.rain + t * (b.rain - a.rain),
                mist=a.mist + t * (b.mist - a.mist),
                overcast=a.overcast + t * (b.overcast - a.overcast),
            )
        return self._current
