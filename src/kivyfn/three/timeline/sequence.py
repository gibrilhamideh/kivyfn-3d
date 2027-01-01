"""Timed events and perspective shots, driven by the application's clock."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from math import atan2, cos, hypot, remainder, sin, tau
from typing import Literal

from ..math._validation import number, vector
from ..math.vector import Vector3
from ..views.camera import Camera


@dataclass(frozen=True, slots=True)
class TimelineEvent:
    """A named cue. Required events also fire when skipping past them."""

    time: float
    name: str
    required: bool = False

    def __post_init__(self):
        if number(self.time) < 0:
            raise ValueError("Event time must be nonnegative.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Expected an event name.")
        if type(self.required) is not bool:
            raise TypeError("Expected a boolean required flag.")


class SequencePlayer:
    """Consume crossed events in order, including time zero on first step."""

    def __init__(self, duration: float, events: Iterable[TimelineEvent] = ()):
        self._duration = number(duration)
        if self._duration <= 0:
            raise ValueError("Duration must be positive.")
        cues = tuple(events)
        for cue in cues:
            if not isinstance(cue, TimelineEvent):
                raise TypeError("Expected TimelineEvent objects.")
            if cue.time > self.duration:
                raise ValueError("Event lies beyond the end.")
        self._events = tuple(sorted(cues, key=lambda e: e.time))
        self.reset()

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def time(self) -> float:
        return self._time

    @property
    def finished(self) -> bool:
        return self.time == self.duration

    def reset(self) -> None:
        self._time = self._carry = 0.0
        self._next = 0

    def _consume(self, skip):
        start = self._next
        while self._next < len(self._events):
            if self._events[self._next].time > self.time:
                break
            self._next += 1
        cues = self._events[start : self._next]
        return tuple(e for e in cues if e.required) if skip else cues

    def advance(self, dt: float) -> tuple[TimelineEvent, ...]:
        dt = number(dt)
        if dt < 0:
            raise ValueError("Time cannot run backwards.")
        if dt and not self.finished:
            step = dt + self._carry
            end = self.time + step
            self._carry = step - (end - self.time)
            self._time = min(self.duration, end)
        return self._consume(False)

    def skip(self) -> tuple[TimelineEvent, ...]:
        """Finish now, returning outstanding required events exactly once."""
        self._time = self.duration
        return self._consume(True)


@dataclass(frozen=True, slots=True)
class CameraKeyframe:
    """Y-up camera pose. The transition describes arrival at this key."""

    time: float
    position: Vector3
    target: Vector3
    fov: float = 60.0
    transition: Literal["linear", "smoothstep", "cut"] = "smoothstep"

    def __post_init__(self):
        if number(self.time) < 0 or not 0 < number(self.fov) < 180:
            raise ValueError("Invalid key time or field of view.")
        if self.transition not in ("linear", "smoothstep", "cut"):
            raise ValueError("Unknown camera transition.")
        x, _, z = vector(self.position)
        tx, _, tz = vector(self.target)
        if hypot(tx - x, tz - z) < 1e-6:
            raise ValueError("Camera direction must be distinct from up.")

    def apply(self, camera: Camera) -> None:
        camera.set_look_at(self.position.copy(), self.target.copy())
        camera.fov = self.fov


def _angles(key):
    d = key.target - key.position
    return atan2(d.x, -d.z), atan2(d.y, hypot(d.x, d.z)), d.length


class CameraTrack:
    """Snapshot keys for random access without advancing timeline events."""

    def __init__(self, keys: Iterable[CameraKeyframe]):
        frames = []
        for key in keys:
            if not isinstance(key, CameraKeyframe):
                raise TypeError("Expected CameraKeyframe objects.")
            if frames and key.time <= frames[-1].time:
                raise ValueError("Key times must increase strictly.")
            frames.append(self._copy(key, number(key.time)))
        if len(frames) < 2 or frames[0].time != 0:
            raise ValueError("Expected at least two keys starting at zero.")
        self._frames = tuple(frames)
        self._times = tuple(k.time for k in frames)
        self._angles = tuple(map(_angles, frames))

    @staticmethod
    def _copy(key, time):
        return CameraKeyframe(
            time,
            key.position.copy(),
            key.target.copy(),
            number(key.fov),
            key.transition,
        )

    @property
    def duration(self) -> float:
        return self._times[-1]

    def sample(self, time: float) -> CameraKeyframe:
        t = max(0.0, min(number(time), self.duration))
        i = bisect_right(self._times, t) - 1
        a = self._frames[i]
        if t == a.time:
            return self._copy(a, t)
        b = self._frames[i + 1]
        if b.transition == "cut":
            return self._copy(a, t)
        u = (t - a.time) / (b.time - a.time)
        if b.transition == "smoothstep":
            u = u * u * (3 - 2 * u)
        eye = a.position.lerp(b.position, u)
        # Interpolate orientation rather than crossing the eye when
        # consecutive shots face opposite directions.
        yaw, pitch, distance = self._angles[i]
        y, p, d = self._angles[i + 1]
        yaw += remainder(y - yaw, tau) * u
        pitch += (p - pitch) * u
        distance += (d - distance) * u
        flat = cos(pitch) * distance
        aim = Vector3(sin(yaw) * flat, sin(pitch) * distance, -cos(yaw) * flat)
        fov = a.fov + (b.fov - a.fov) * u
        return CameraKeyframe(t, eye, eye + aim, fov, b.transition)
