"""Sample dense bone tracks with a shared timeline and action-local buffers."""

from __future__ import annotations

from bisect import bisect_left
from itertools import pairwise
from math import isfinite
from typing import cast

import numpy as np

from kivyfn.three.animations.channel import BoundAnimationChannel
from kivyfn.three.animations.keyframe import AnimationKeyframe
from kivyfn.three.animations.pose import _pose_model
from kivyfn.three.animations.target import BoneAnimationTarget
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3

# NumPy setup outweighs the savings on short channel lists.
_MIN_BONES = 32
_SCALARS = (float, int)


def _normalize(q, scratch, lengths):
    np.multiply(q, q, out=scratch)
    np.sum(scratch, axis=0, out=lengths)
    np.sqrt(lengths, out=lengths)
    zero = lengths == 0
    if zero.any():
        q[:, zero] = 0
        q[3, zero] = 1
        lengths[zero] = 1
    q /= lengths


class PackedPose:
    """One action owns its scratch space. Samplers and clips stay shareable."""

    @classmethod
    def create(
        cls, channels: tuple[BoundAnimationChannel, ...]
    ) -> PackedPose | None:
        """Use the ordinary path for small, partial or mixed actions."""
        if type(channels) is not tuple or len(channels) < 3 * _MIN_BONES:
            return None
        model = _pose_model(channels)
        if model is None:
            return None

        transforms = model.skin.skeleton.bone_local_transforms
        times = channels[0].sampler.times
        if type(transforms) is not tuple or len(times) < 2:
            return None
        if not all(type(t) in _SCALARS and isfinite(t) for t in times):
            return None
        if any(a >= b for a, b in pairwise(times)):
            return None

        groups = {}
        for channel in channels:
            sampler = channel.sampler
            if sampler.interpolation != "linear" or sampler.times != times:
                return None
            target = cast(BoneAnimationTarget, channel.target)
            group = groups.setdefault(target.bone_index, {})
            if channel.path in group or type(sampler.keyframes) is not tuple:
                return None
            group[channel.path] = sampler.keyframes

        if len(channels) != 3 * len(groups):
            return None

        # No input may depend on a write made earlier in the same action.
        outputs = []
        members = set()
        for index in groups:
            bone = transforms[index]
            t, r, s = bone.translation, bone.rotation, bone.scale
            if type(t) is not Vector3 or type(s) is not Vector3:
                return None
            if type(r) is not Quaternion:
                return None
            outputs.append((index, bone, t, r, s))
            members.update((id(t), id(r), id(s)))
        if len(members) != len(channels):
            return None
        for channel in channels:
            kind = Quaternion if channel.path == "rotation" else Vector3
            for key in channel.sampler.keyframes:
                if type(key) is not AnimationKeyframe:
                    return None
                if type(key.value) is not kind or id(key.value) in members:
                    return None
        tracks = [
            (g["translation"], g["rotation"], g["scale"])
            for g in groups.values()
        ]
        return cls(channels, model, times, tracks, outputs)

    def __init__(self, channels, model, times, tracks, outputs):
        self.channels = channels
        self.model = model
        self.skin = model.skin
        self.skeleton = self.skin.skeleton
        self.transforms = self.skeleton.bone_local_transforms
        self.bindings = tuple(
            (c, c.target, c.target.bone_index, c.path, c.sampler)
            for c in channels
        )
        self.times = times
        self.tracks = tracks
        self.outputs = outputs
        count = len(tracks)
        # Columns are bones. Rows are translation, quaternion and scale.
        self.start = np.empty((10, count))
        self.end = np.empty_like(self.start)
        self.pose = np.empty_like(self.start)
        self.scratch = np.empty((4, count))
        self.lengths = np.empty(count)
        self.indices = np.array([row[0] for row in outputs], dtype=np.intp)
        self.matrices = np.empty((count, 4, 4), dtype=np.float32)
        self.basis = self.matrices.transpose(1, 2, 0)
        self.rows = tuple(self.matrices)

    def _matches(self, channels):
        if channels is not self.channels or self.model.skin is not self.skin:
            return False
        if self.skin.skeleton is not self.skeleton:
            return False
        if self.skeleton.bone_local_transforms is not self.transforms:
            return False
        for channel, target, index, path, sampler in self.bindings:
            if (
                channel.target is not target
                or target.model is not self.model
                or type(target.bone_index) is not int
                or target.bone_index != index
                or channel.path != path
                or channel.sampler is not sampler
            ):
                return False
        for _, bone, t, r, s in self.outputs:
            if (
                bone.translation is not t
                or bone.rotation is not r
                or bone.scale is not s
            ):
                return False
        return True

    def _read(self, index, values) -> bool:
        # Keyframes are frozen but their vectors and quaternions are mutable.
        # Fill just the active endpoints, with no copy of the entire clip.
        v = memoryview(values)
        for i, (positions, rotations, scales) in enumerate(self.tracks):
            t = positions[index].value
            r = rotations[index].value
            s = scales[index].value
            # Promoting e.g. float32 to float64 can flip the sign of a
            # nearly zero dot product, reversing the interpolation arc.
            if (
                type(t.x) not in _SCALARS
                or type(t.y) not in _SCALARS
                or type(t.z) not in _SCALARS
                or type(r.x) not in _SCALARS
                or type(r.y) not in _SCALARS
                or type(r.z) not in _SCALARS
                or type(r.w) not in _SCALARS
                or type(s.x) not in _SCALARS
                or type(s.y) not in _SCALARS
                or type(s.z) not in _SCALARS
            ):
                return False
            v[0, i], v[1, i], v[2, i] = t.x, t.y, t.z
            v[3, i], v[4, i], v[5, i], v[6, i] = r.x, r.y, r.z, r.w
            v[7, i], v[8, i], v[9, i] = s.x, s.y, s.z
        return True

    def _interpolate(self, alpha):
        a = self.start[3:7]
        b = self.end[3:7]
        q = self.pose[3:7]
        # Match Quaternion.slerp's shortest arc and near-linear branch.
        np.multiply(a, b, out=self.scratch)
        dot = self.lengths
        np.sum(self.scratch, axis=0, out=dot)
        np.negative(b, out=b, where=dot < 0)
        np.abs(dot, out=dot)
        np.subtract(self.end, self.start, out=self.pose)
        self.pose *= alpha
        self.pose += self.start

        curved = dot <= 0.9995
        if curved.any():
            # Use a safe angle for the linear cases, where the sine
            # could be zero. Only the curved results are copied back.
            dot[~curved] = 0
            base, theta, left, right = self.scratch
            np.arccos(dot, out=base)
            np.multiply(base, alpha, out=theta)
            np.sin(base, out=base)
            np.cos(theta, out=left)
            np.sin(theta, out=right)
            left -= dot * right / base
            right /= base
            a *= left
            b *= right
            np.add(a, b, out=q, where=curved)
        _normalize(q, self.scratch, self.lengths)

    def apply(
        self, channels: tuple[BoundAnimationChannel, ...], time: float
    ) -> bool:
        """Decline unsupported edits before touching any public state."""
        if type(time) not in _SCALARS or not isfinite(time):
            return False
        if not self._matches(channels):
            return False
        times = self.times
        if time <= times[0] or time >= times[-1]:
            index = 0 if time <= times[0] else -1
            if not self._read(index, self.pose):
                return False
        else:
            right = bisect_left(times, time)
            left = right - 1
            if not self._read(left, self.start) or not self._read(
                right, self.end
            ):
                return False
            interval = times[right] - times[left]
            self._interpolate((time - times[left]) / interval)

        # Transform.set_rotation normalizes again after interpolation.
        _normalize(self.pose[3:7], self.scratch, self.lengths)
        Transform._write_basis(self.basis, *self.pose[3:])
        self.basis[:3, 3] = self.pose[:3]
        self.skeleton.bone_local_array[self.indices] = self.matrices
        # Public vectors and matrices may be held by application code.
        rows = zip(self.outputs, self.rows, self.pose.T.tolist())
        for (_, bone, t, r, s), matrix, row in rows:
            t.x, t.y, t.z, r.x, r.y, r.z, r.w, s.x, s.y, s.z = row
            bone.matrix.values[:] = matrix
        self.model.mark_bones_dirty()
        return True
