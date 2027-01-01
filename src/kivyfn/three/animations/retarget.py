"""Compile skeletal clips for another rest pose with compatible joint roles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite
from types import MappingProxyType

from ..math.quaternion import Quaternion
from ..math.vector import Vector3
from ..skinning.skeleton import Skeleton
from .blend import _number
from .channel import AnimationChannel
from .clip import AnimationClip
from .keyframe import AnimationKeyframe


def _unit(q):
    if not isfinite(q.dot(q)) or q.dot(q) <= 0:
        raise ValueError("Expected a nonzero finite rotation.")
    return q.normalize()


def _index(skeleton, name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Map joints by nonempty bone names.")
    if skeleton.bone_names.count(name) != 1:
        raise ValueError(f"Missing or ambiguous bone {name!r}.")
    return skeleton.bone_names.index(name)


def _rest(skeleton):
    # Each root starts in the shared model coordinate system.
    worlds = []
    parents = []
    for parent, local in zip(
        skeleton.parent_bone_indices, skeleton.bone_local_transforms
    ):
        q, size = worlds[parent] if parent >= 0 else (Quaternion.identity(), 1)
        scale = local.scale
        if (
            not all(map(isfinite, scale))
            or scale.x <= 0
            or max(scale) - min(scale) > scale.x * 1e-4
        ):
            raise ValueError("Retargeting requires positive uniform scales.")
        parents.append((q, size))
        worlds.append((_unit(q * local.rotation), size * scale.x))
    return parents


def _ancestor(skeleton, index, mapped):
    parent = int(skeleton.parent_bone_indices[index])
    while parent >= 0 and parent not in mapped:
        parent = int(skeleton.parent_bone_indices[parent])
    return parent


@dataclass(frozen=True, slots=True)
class _Joint:
    target: int
    left: Quaternion
    right: Quaternion
    source_origin: Vector3
    target_origin: Vector3
    scale: float | None

    def rotation(self, value):
        return _unit(self.left * _unit(value) * self.right)

    def translation(self, value):
        offset = self.left.rotate_vector(value - self.source_origin)
        return self.target_origin + offset * self.scale

    def derivative(self, values):
        if len(values) == 4:
            # Derivative magnitudes and signs are part of a cubic spline.
            return tuple(self.left * Quaternion(*values) * self.right)
        return tuple(self.left.rotate_vector(Vector3(*values)) * self.scale)


def _convert(sampler, joint, path, duration):
    if not sampler.keyframes:
        raise ValueError("A retargeted track needs keyframes.")
    convert = joint.rotation if path == "rotation" else joint.translation
    keys = tuple(
        AnimationKeyframe(k.time, convert(k.value)) for k in sampler.keyframes
    )
    # Keep the original loop period even if a discarded track ended later.
    extend = sampler.duration < duration
    extra = {}
    if sampler.interpolation == "cubic_spline":
        if not hasattr(sampler, "incoming") or not hasattr(
            sampler, "outgoing"
        ):
            raise ValueError(
                "Cubic tracks require incoming/outgoing tangents."
            )
        incoming = tuple(map(joint.derivative, sampler.incoming))
        outgoing = tuple(map(joint.derivative, sampler.outgoing))
        if extend:
            zero = (0.0,) * len(incoming[-1])
            incoming += (zero,)
            outgoing = outgoing[:-1] + (zero, zero)
        extra = dict(incoming=incoming, outgoing=outgoing)
    if extend:
        keys += (AnimationKeyframe(duration, keys[-1].value.copy()),)
    return replace(sampler, keyframes=keys, **extra)


class AnimationRetargeter:
    """Map rest-relative rotations and selected translation tracks once."""

    def __init__(
        self,
        source: Skeleton,
        target: Skeleton,
        joints: Mapping[str, str] | None = None,
        *,
        translations: Mapping[str, float] | None = None,
        alignment: Quaternion | None = None,
    ):
        if joints is None:
            names = set(target.bone_names)
            joints = {n: n for n in source.bone_names if n in names}
        if not joints:
            raise ValueError("No common bones. Supply a source-to-target map.")
        pairs = {
            _index(source, a): _index(target, b) for a, b in joints.items()
        }
        targets = set(pairs.values())
        if len(targets) != len(pairs):
            raise ValueError("Each target bone can be mapped only once.")
        translations = translations or {}
        if translations.keys() - joints.keys():
            raise ValueError("Translation tracks need mapped source names.")
        align = (
            Quaternion.identity() if alignment is None else _unit(alignment)
        )
        src, dst = _rest(source), _rest(target)
        self.joints = MappingProxyType(dict(joints))
        self._tracks = {}
        for i, j in pairs.items():
            name = source.bone_names[i]
            parent = _ancestor(source, i, pairs)
            if pairs.get(parent, -1) != _ancestor(target, j, targets):
                raise ValueError(f"Incompatible mapped ancestry for {name!r}.")
            a = source.bone_local_transforms[i]
            b = target.bone_local_transforms[j]
            # Change the rotation delta into the target parent's rest axes.
            left = _unit(dst[j][0].conjugate() * align * src[i][0])
            right = _unit((left * a.rotation).conjugate() * b.rotation)
            scale = None
            if name in translations:
                scale = _number(translations[name]) * src[i][1] / dst[j][1]
                if not isfinite(scale) or scale <= 0:
                    raise ValueError("Translation factors must be positive.")
            joint = _Joint(
                target.bone_indices[j],
                left,
                right,
                a.translation.copy(),
                b.translation.copy(),
                scale,
            )
            self._tracks[name] = self._tracks[source.bone_indices[i]] = joint

    def clip(self, source: AnimationClip) -> AnimationClip:
        """Return a standalone target clip, leaving the input keys intact."""
        channels = []
        seen = set()
        for item in source.channels:
            joint = self._tracks.get(item.target)
            if joint is None or item.path not in ("translation", "rotation"):
                continue
            if item.path == "translation" and joint.scale is None:
                continue
            key = joint.target, item.path
            if key in seen:
                raise ValueError(f"Repeated animation track {key!r}.")
            seen.add(key)
            sampler = _convert(item.sampler, joint, item.path, source.duration)
            channels.append(AnimationChannel(joint.target, item.path, sampler))
        if not channels:
            raise ValueError(
                f"No transferable tracks in clip {source.name!r}."
            )
        return AnimationClip(source.name, tuple(channels))
