"""Bounded point sources and stereo mixing independent of the audio device."""

from __future__ import annotations

from math import sqrt
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.vector import Vector3

from .acoustics import Fade, Obstruction, low_pass
from .clip import AudioClip, check_rate
from .room import RoomReverb, check_decay

if TYPE_CHECKING:
    from kivyfn.three.collision import CollisionWorld3D
    from kivyfn.three.collision.shapes import ShapeCollider
    from kivyfn.three.views.camera import Camera


def _unit(value):
    value = number(value)
    if not 0 <= value <= 1:
        raise ValueError("Audio level must be between zero and one.")
    return value


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("Expected an integer.")
    return int(value)


class AudioVoice:
    """One playback handle. Set position to None for a centered sound."""

    def __init__(self, owner, clip, point, volume, loop, near, far, priority):
        self._owner = owner
        self._clip = clip
        self._position = point
        self._volume = volume
        self._loop = loop
        self._near = near
        self._far = far
        self._priority = priority
        self._cursor = 0
        self._paused = False
        self._gain = self._target = None
        self._remaining = 0
        self._occlusion = self._send = 0.0
        self._filter = None

    @property
    def playing(self) -> bool:
        return not self.stopped and not self._paused and not self._owner.paused

    @property
    def stopped(self) -> bool:
        return self._owner is None

    @property
    def cursor(self) -> int:
        """Next sample in mixer frames, before device latency."""
        return self._cursor

    @property
    def priority(self) -> int:
        return self._priority

    @property
    def position(self) -> Vector3 | None:
        if self._position is not None:
            return Vector3(*self._position)
        return None

    @position.setter
    def position(self, point: Vector3 | None) -> None:
        self._position = None if point is None else vector(point)
        if point is None:
            self._occlusion = 0.0

    @property
    def occlusion(self) -> float:
        """Blend from clear (0) to muffled (1), manually or via raycasts."""
        return self._occlusion

    @occlusion.setter
    def occlusion(self, amount: float) -> None:
        self._occlusion = _unit(amount)

    @property
    def reverb_send(self) -> float:
        """Fraction sent to the shared room after distance attenuation."""
        return self._send

    @reverb_send.setter
    def reverb_send(self, level: float) -> None:
        self._send = _unit(level)

    @property
    def volume(self) -> float:
        return self._volume

    @volume.setter
    def volume(self, value: float) -> None:
        self._volume = _unit(value)

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def stop(self) -> None:
        if self._owner is not None:
            del self._owner._voices[self]
            self._owner = None

    def _gains(self):
        gain = self._owner.volume * self._volume
        send = self._send * self._volume
        pan = 0.0
        if self._position is not None:
            x, y, z = self._position
            px, py, pz = self._owner._position
            dx, dy, dz = x - px, y - py, z - pz
            distance = sqrt(dx * dx + dy * dy + dz * dz)
            if distance >= self._far:
                return 0.0, 0.0, 0.0
            if distance > self._near:
                t = (distance - self._near) / (self._far - self._near)
                weight = 1 - t * t * (3 - 2 * t)
                gain *= weight
                send *= weight
            if distance:
                rx, ry, rz = self._owner._right
                side = (dx * rx + dy * ry + dz * rz) / distance
                pan = max(-1.0, min(1.0, side))
        # Equal power across the listener's right axis.
        gain *= sqrt(0.5)
        return gain * sqrt(1 - pan), gain * sqrt(1 + pan), send

    def _add(self, out, bus):
        if self._paused:
            return
        clip = self._clip
        size = len(clip)
        start = self._cursor
        count = len(out) if self._loop else min(len(out), size - start)
        end = start + count
        self._cursor = end % size if self._loop else end
        target = self._gains()
        first = self._gain is None
        if first:
            self._gain = self._target = target
        elif self._target != target:
            self._target = target
            self._remaining = len(self._owner._ramp)

        if self._remaining or any(target):
            if end <= size:
                samples = clip.samples[start:end]
            else:
                # A short loop can wrap many times inside a single block.
                samples = clip.samples[np.arange(start, end) % size]
            if self._occlusion and self._filter is None:
                initial = self._occlusion if first else 0.0
                self._filter = Obstruction(self._owner._kernel, initial)
            if self._filter is not None:
                samples = self._filter.process(
                    samples, self._occlusion, self._owner._ramp
                )
                if not self._filter.active:
                    self._filter = None
            self._accumulate(samples, out[:count], bus)
        if not self._loop and end == size:
            self.stop()

    def _accumulate(self, samples, out, bus):
        # Carry a five millisecond linear ramp across block boundaries.
        n = min(len(samples), self._remaining)
        if n:
            fraction = self._owner._ramp[:n] / self._remaining
            left, right, send = self._gain
            dl, dr = self._target[0] - left, self._target[1] - right
            out[:n, 0] += samples[:n] * (left + fraction * dl)
            out[:n, 1] += samples[:n] * (right + fraction * dr)
            ds = self._target[2] - send
            if bus is not None and (send or ds):
                bus[:n] += samples[:n] * (send + fraction * ds)
            step = n / self._remaining
            self._remaining -= n
            if self._remaining:
                self._gain = (
                    left + dl * step,
                    right + dr * step,
                    send + ds * step,
                )
            else:
                self._gain = self._target
        if n < len(samples):
            out[n:, 0] += samples[n:] * self._gain[0]
            out[n:, 1] += samples[n:] * self._gain[1]
            if bus is not None and self._gain[2]:
                bus[n:len(samples)] += samples[n:] * self._gain[2]


class SpatialAudio:
    """Mix mono clips into stereo. Device playback is explicitly opt-in.

    Use mix() for deterministic blocks or open_output() and pump() for
    playback on Kivy's main thread. Use one clock at a time.
    """

    def __init__(
        self,
        *,
        max_voices=32,
        sample_rate=48000,
        volume=1.0,
        reverb=0.0,
        reverb_decay=0.72,
    ):
        self._limit = _integer(max_voices)
        if self._limit <= 0:
            raise ValueError("Voice limit must be positive.")
        self._rate = check_rate(sample_rate)
        self.volume = volume
        self.reverb = reverb
        self._decay = check_decay(reverb_decay)
        self._kernel = low_pass(self._rate)
        self._return = Fade()
        self._room = None
        self._position = (0.0, 0.0, 0.0)
        self._right = (1.0, 0.0, 0.0)
        self._voices: dict[AudioVoice, None] = {}
        steps = max(1, round(self._rate * 0.005))
        self._ramp = np.arange(1, steps + 1, dtype=np.float32)
        self._paused = False
        self._closed = False
        self._output = None
        self._primed = False
        self.output_error: str | None = None
        self.rejected = self.stolen = 0

    @property
    def sample_rate(self) -> int:
        return self._rate

    @property
    def max_voices(self) -> int:
        return self._limit

    @property
    def active_count(self) -> int:
        """Number of reserved slots, including paused voices."""
        return len(self._voices)

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def volume(self) -> float:
        return self._volume

    @volume.setter
    def volume(self, value: float) -> None:
        self._volume = _unit(value)

    @property
    def reverb(self) -> float:
        """Shared stereo return level. Zero bypasses the room after a fade."""
        return self._reverb

    @reverb.setter
    def reverb(self, level: float) -> None:
        self._reverb = _unit(level)

    @property
    def reverb_active(self) -> bool:
        """Whether the room holds a pending tail, even without voices."""
        return self._room is not None and self._room.active

    def _require_open(self):
        if self._closed:
            raise RuntimeError("This mixer is closed.")

    def set_listener(
        self, position: Vector3, forward: Vector3, up: Vector3 | None = None
    ) -> None:
        """Snapshot a world pose. Forward and up must span a plane."""
        point = vector(position)
        direction = Vector3(*vector(forward))
        vertical = Vector3(0, 1, 0) if up is None else Vector3(*vector(up))
        right = direction.normalize().cross(vertical.normalize())
        if right.length < 1e-6:
            raise ValueError("Expected independent forward and up vectors.")
        self._position = point
        self._right = tuple(right.normalize())

    def listen(self, camera: Camera) -> None:
        """Call after moving the camera, including during view changes."""
        eye = camera.position
        self.set_listener(eye, camera.target - eye, camera.up)

    def update_occlusion(
        self,
        world: CollisionWorld3D | None,
        *,
        layer_mask: int = -1,
        ignore: ShapeCollider | None = None,
    ) -> int:
        """Cast once per audible point source. Return the number of rays.

        Pass None to clear positional occlusion. Centered sounds retain
        manual settings. Run on the simulation clock, outside mix and pump.
        """
        self._require_open()
        origin = Vector3(*self._position)
        rays = 0
        for voice in self._voices:
            if voice._position is None:
                continue
            if world is None:
                voice._occlusion = 0.0
                continue
            if not self.volume or not voice.playing:
                continue
            delta = voice.position - origin
            distance = delta.length
            if not voice.volume or not 0.02 < distance < voice._far:
                voice._occlusion = 0.0
                continue
            # Trim each end by 1 cm to exclude contacts at source or ear.
            direction = delta / distance
            hit = world.raycast(
                origin + direction * 0.01,
                direction,
                distance - 0.02,
                layer_mask=layer_mask,
                include_triggers=False,
                ignore=ignore,
            )
            voice._occlusion = float(hit is not None)
            rays += 1
        return rays

    def play(
        self,
        clip: AudioClip,
        position: Vector3 | None = None,
        *,
        volume: float = 1.0,
        loop: bool = False,
        min_distance: float = 1.0,
        max_distance: float = 30.0,
        priority: int = 0,
        occlusion: float = 0.0,
        reverb_send: float = 0.0,
    ) -> AudioVoice | None:
        """Higher priority replaces the oldest lowest-priority voice.

        Equal or lower priority returns None when all slots are occupied.
        Spatial gain is full through min_distance and zero at max_distance.
        """
        self._require_open()
        if not isinstance(clip, AudioClip) or type(loop) is not bool:
            raise TypeError("Expected an AudioClip and a boolean loop flag.")
        point = None if position is None else vector(position)
        volume = _unit(volume)
        priority = _integer(priority)
        occlusion = _unit(occlusion)
        reverb_send = _unit(reverb_send)
        near, far = number(min_distance), number(max_distance)
        if not 0 <= near < far:
            raise ValueError("Expected 0 <= min_distance < max_distance.")
        victim = None
        if self.active_count == self._limit:
            victim = min(self._voices, key=lambda voice: voice.priority)
            if priority <= victim.priority:
                self.rejected += 1
                return None
        clip = clip.resampled(self._rate)
        voice = AudioVoice(
            self, clip, point, volume, loop, near, far, priority
        )
        voice._occlusion = occlusion
        voice._send = reverb_send
        if victim is not None:
            victim.stop()
            self.stolen += 1
        self._voices[voice] = None
        return voice

    def mix(self, frames: int) -> np.ndarray:
        """Render signed 16-bit stereo PCM without opening a sound device."""
        self._require_open()
        frames = _integer(frames)
        if frames < 0:
            raise ValueError("Frame count cannot be negative.")
        idle = not self._voices and not self.reverb_active
        if not frames or self._paused or idle:
            return np.zeros((frames, 2), dtype=np.int16)
        out = np.zeros((frames, 2), dtype=np.float32)
        bus = None
        if self.reverb and any(
            v._send or (v._gain and v._gain[2]) for v in self._voices
        ):
            bus = np.zeros(frames, np.float32)
        for voice in tuple(self._voices):
            voice._add(out, bus)
        if self.reverb_active or (bus is not None and bus.any()):
            self._add_reverb(out, bus)
        np.clip(out, -1, 1, out=out)
        np.rint(out * 32767, out=out)
        return out.astype(np.int16)

    def _add_reverb(self, out, bus):
        if self._room is None:
            self._room = RoomReverb(self._rate, decay=self._decay)
        if bus is None:
            bus = np.zeros(len(out), np.float32)
        wet = self._room.process(bus)
        level = self.reverb * self.volume
        gain = self._return.block(level, len(out), self._ramp)
        if isinstance(gain, np.ndarray):
            gain = gain[:, None]
        out += wet * gain
        if not self.reverb and not self._return.remaining:
            self._room.clear()

    def pause(self) -> None:
        self._paused = True
        self._pause_device(True)

    def resume(self) -> None:
        self._paused = False
        if self._primed:
            self._pause_device(False)

    def stop_all(self) -> None:
        """Stop every voice and discard queued frames on a scene reset."""
        for voice in tuple(self._voices):
            voice.stop()
        self._room = None
        self._return = Fade()
        if self._primed:
            self._pause_device(True)
            if self.output_active:
                self._output.clear()
            self._primed = False

    def close(self) -> None:
        self.close_output()
        self.stop_all()
        self._closed = True

    @property
    def output_active(self) -> bool:
        return self._output is not None

    def open_output(self, *, buffer_ms: float = 60) -> bool:
        """Open a paused stereo device. Failure leaves mix() available."""
        self._require_open()
        if self.output_active:
            return True
        if not 10 <= number(buffer_ms) <= 500:
            raise ValueError("Expected 10 to 500 milliseconds of buffering.")
        self._buffer = round(self._rate * buffer_ms / 1000)
        try:
            from ._sdl2 import SDL2Output

            self._output = SDL2Output(self._rate)
        except (ImportError, OSError) as error:
            self.output_error = str(error)
            return False
        self.output_error = None
        return True

    def _pause_device(self, paused):
        if self.output_active:
            try:
                self._output.pause(paused)
            except OSError as error:
                self.output_error = str(error)
                self.close_output()

    def pump(self) -> int:
        """Top up only the frames consumed by the device."""
        if not self.output_active or self._paused:
            return 0
        try:
            count = self._buffer - self._output.queued_frames
            if count <= 0:
                return 0
            self._output.write(self.mix(count))
            if not self._primed:
                self._output.pause(False)
                self._primed = True
            return count
        except OSError as error:
            self.output_error = str(error)
            self.close_output()
            return 0

    def close_output(self) -> None:
        """Release queued audio and the device, preserving mixer state."""
        if self.output_active:
            self._output.close()
            self._output = None
            self._primed = False
