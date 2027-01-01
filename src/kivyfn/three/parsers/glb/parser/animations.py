# kivyfn/three/parsers/glb/parser/animations.py

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import ClassVar, cast

import numpy as np

from kivyfn.three.animations.channel import AnimationChannel
from kivyfn.three.animations.clip import AnimationClip
from kivyfn.three.animations.interpolation import AnimationInterpolation
from kivyfn.three.animations.keyframe import AnimationKeyframe
from kivyfn.three.animations.library import AnimationLibrary
from kivyfn.three.animations.sampler import AnimationSampler
from kivyfn.three.animations.types import (
    AnimationInterpolator,
    AnimationPath,
    AnimationValue,
    InterpolationMode,
)
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3
from kivyfn.three.parsers.glb.parser.accessors import GlbAccessor
from kivyfn.three.parsers.glb.parser.context import GlbContext
from kivyfn.three.parsers.glb.parser.data import (
    GlbAnimationChannelData,
    GlbAnimationData,
    GlbAnimationSamplerData,
)


@dataclass(frozen=True, slots=True)
class _CubicSampler(AnimationSampler):
    """Hermite interpolation with per-second glTF derivatives."""

    incoming: tuple[tuple[float, ...], ...]
    outgoing: tuple[tuple[float, ...], ...]

    def sample(self, time: float) -> AnimationValue:
        i = bisect_left(self.times, time)
        if i == len(self.times):
            return self.keyframes[-1].value
        if i == 0 or self.times[i] == time:
            return self.keyframes[i].value

        dt = self.times[i] - self.times[i - 1]
        t = (time - self.times[i - 1]) / dt
        blend = t * t * (3 - 2 * t)
        start = dt * t * (1 - t) ** 2
        end = dt * t * t * (t - 1)
        left, right = self.keyframes[i - 1].value, self.keyframes[i].value
        assert isinstance(left, (Vector3, Quaternion, tuple))
        assert isinstance(right, (Vector3, Quaternion, tuple))
        parts = zip(left, right, self.outgoing[i - 1], self.incoming[i])
        result = tuple(
            a + blend * (b - a) + start * u + end * v for a, b, u, v in parts
        )
        if isinstance(left, Quaternion):
            # Only the interpolated quaternion is normalized. The magnitude
            # and sign of each derivative are part of the authored curve.
            return Quaternion(*result).normalize()
        if isinstance(left, Vector3):
            return Vector3(*result)
        return result


class GlbAnimations:
    supported_paths: ClassVar = {
        "translation",
        "rotation",
        "scale",
        "weights",
    }

    def __init__(
        self,
        context: GlbContext,
        accessor: GlbAccessor,
    ) -> None:
        self.context = context
        self.accessor = accessor

    def load(
        self,
    ) -> AnimationLibrary | None:
        gltf = self.context.gltf
        raw_animations = list(gltf.animations or [])

        if not raw_animations:
            return None

        library = AnimationLibrary()

        for index, raw_animation in enumerate(raw_animations):
            data = GlbAnimationData(
                raw_animation,
            )

            clip = self.clip(
                index=index,
                data=data,
            )

            if clip is None:
                continue

            if library.get(clip.name) is not None:
                suffix = 1
                while library.get(f"{clip.name}.{suffix:03d}") is not None:
                    suffix += 1
                name = f"{clip.name}.{suffix:03d}"
                clip = AnimationClip(name, clip.channels)
            library.add(clip)

        if library.is_empty:
            return None

        return library

    def clip(
        self,
        *,
        index: int,
        data: GlbAnimationData,
    ) -> AnimationClip | None:
        name = (
            data.name
            or f"animation_{index}"
        )

        channels: list[AnimationChannel] = []

        for raw_channel in data.channels:
            channel = GlbAnimationChannelData(
                raw_channel,
            )

            loaded = self.channel(
                channel=channel,
                animation=data,
            )

            if loaded is None:
                continue

            channels.append(loaded)

        if not channels:
            return None

        # All samplers in a glTF animation use the same time origin.
        # A channel with a delayed first key holds that value until then.
        return AnimationClip(name=name, channels=tuple(channels))

    def channel(
        self,
        *,
        channel: GlbAnimationChannelData,
        animation: GlbAnimationData,
    ) -> AnimationChannel | None:
        if channel.target_node_index is None:
            return None

        if channel.target_path not in self.supported_paths:
            return None

        path = cast(AnimationPath, channel.target_path)
        node = channel.target_node_index
        if not 0 <= node < len(self.context.gltf.nodes):
            raise ValueError(f"Invalid animation target node {node}.")
        samplers = animation.samplers
        if not 0 <= channel.sampler_index < len(samplers):
            raise ValueError(f"Invalid sampler index {channel.sampler_index}.")
        data = GlbAnimationSamplerData(samplers[channel.sampler_index])
        sampler = self.sampler(data=data, path=path)
        return AnimationChannel(target=node, path=path, sampler=sampler)

    def sampler(
        self,
        *,
        data: GlbAnimationSamplerData,
        path: AnimationPath,
    ) -> AnimationSampler:
        limit = len(self.context.gltf.accessors)
        for index in (data.input_index, data.output_index):
            if index is None or not 0 <= index < limit:
                raise ValueError(f"Invalid animation accessor {index}.")
        times = self.accessor.read(data.input_index)
        values = self.accessor.read(data.output_index)
        if times is None or times.shape[1] != 1 or values is None:
            raise ValueError("Expected scalar key times and animation data.")
        times = times.ravel()
        if not len(times) or times[0] < 0 or np.any(times[1:] <= times[:-1]):
            raise ValueError("Key times must be nonnegative and increasing.")
        if not np.isfinite(times).all() or not np.isfinite(values).all():
            raise ValueError("GLB animation keys must be finite.")

        mode = self.interpolation(data.interpolation)
        cubic = mode == "cubic_spline"
        count = len(times) * (3 if cubic else 1)
        # glTF packs all morph components into one SCALAR accessor.
        if path == "weights" and values.size and values.size % count == 0:
            values = values.reshape(count, -1)
        if len(values) != count:
            raise ValueError(f"Invalid number of {path} samples.")
        if cubic and len(times) < 2:
            raise ValueError("CUBICSPLINE needs at least two keys.")
        samples = values[1::3] if cubic else values
        keys: list[AnimationKeyframe] = []
        for time, row in zip(times, samples):
            value = self.value(row=row, path=path)
            keys.append(AnimationKeyframe(time=float(time), value=value))

        interpolate = self.interpolator(path)
        if cubic:
            incoming = tuple(tuple(map(float, v)) for v in values[::3])
            outgoing = tuple(tuple(map(float, v)) for v in values[2::3])
            return _CubicSampler(
                tuple(keys), mode, interpolate, incoming, outgoing
            )
        return AnimationSampler(tuple(keys), mode, interpolate)

    def interpolation(self, value: str) -> InterpolationMode:
        match value.upper():
            case "STEP":
                return "step"
            case "LINEAR":
                return "linear"
            case "CUBICSPLINE":
                return "cubic_spline"
            case _:
                raise ValueError(f"Unsupported GLB interpolation {value!r}.")

    def interpolator(
        self,
        path: AnimationPath,
    ) -> AnimationInterpolator:
        match path:
            case "translation" | "scale":
                return AnimationInterpolation.vector3
            case "rotation":
                return AnimationInterpolation.quaternion
            case "weights":
                return AnimationInterpolation.weights

    def value(self, *, row: np.ndarray, path: AnimationPath) -> AnimationValue:
        if path == "weights":
            return tuple(map(float, row))
        if path == "rotation" and len(row) == 4:
            return Quaternion(*map(float, row)).normalize()
        if path in ("translation", "scale") and len(row) == 3:
            return Vector3(*map(float, row))
        raise ValueError(f"Invalid {path} animation sample.")


__all__ = ("GlbAnimations",)
