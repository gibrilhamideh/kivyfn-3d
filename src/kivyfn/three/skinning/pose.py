"""Editable snapshots of local bone transforms."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3

from .skeleton import Skeleton
from .skinned_model import SkinnedModel3D


@dataclass(slots=True)
class BonePose:
    translation: Vector3
    rotation: Quaternion
    scale: Vector3


def _layout(skeleton: Skeleton):
    return tuple(skeleton.bone_names), tuple(skeleton.parent_bone_indices)


def _weight(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("Expected a numeric bone weight.")
    if not 0 <= value <= 1:
        raise ValueError("Bone weights must be between 0 and 1.")
    return float(value)


@dataclass(frozen=True, slots=True, init=False)
class BoneMask:
    """Resolve named weights once. Descendants inherit the nearest weight."""

    _layout: tuple
    weights: tuple[float, ...]

    def __init__(
        self,
        skeleton: Skeleton,
        weights: Mapping[str, float],
        *,
        descendants: bool = True,
    ):
        layout = _layout(skeleton)
        names, parents = layout
        for name in weights:
            if not name or names.count(name) != 1:
                raise ValueError(f"Missing or ambiguous bone {name!r}.")
        resolved = []
        for name, parent in zip(names, parents):
            if name in weights:
                resolved.append(_weight(weights[name]))
            elif descendants and parent >= 0:
                resolved.append(resolved[parent])
            else:
                resolved.append(0.0)
        object.__setattr__(self, "_layout", layout)
        object.__setattr__(self, "weights", tuple(resolved))


class SkeletonPose:
    """Capture, edit and mix poses in the skeleton's flat bone order."""

    def __init__(self, skeleton: Skeleton):
        self._layout = _layout(skeleton)
        self._bones = tuple(
            BonePose(t.translation.copy(), t.rotation.copy(), t.scale.copy())
            for t in skeleton.bone_local_transforms
        )

    def __len__(self) -> int:
        return len(self._bones)

    def __getitem__(self, index: int) -> BonePose:
        return self._bones[index]

    def blend(
        self, start: SkeletonPose, end: SkeletonPose, weight: float
    ) -> None:
        """Write a blend into this pose. Either input may be the output."""
        if not 0 <= weight <= 1:
            raise ValueError("Pose weight must be between 0 and 1.")
        if start._layout != self._layout or end._layout != self._layout:
            raise ValueError("Pose bone names and parents must match.")
        for out, a, b in zip(self._bones, start._bones, end._bones):
            if weight == 0 or weight == 1:
                source = a if weight == 0 else b
                out.translation = source.translation.copy()
                out.rotation = source.rotation.copy()
                out.scale = source.scale.copy()
            else:
                out.translation = a.translation.lerp(b.translation, weight)
                out.scale = a.scale.lerp(b.scale, weight)
                left = a.rotation.normalize()
                right = b.rotation.normalize()
                out.rotation = left.slerp(right, weight)

    def layer(
        self,
        base: SkeletonPose,
        overlay: SkeletonPose,
        mask: BoneMask,
        weight: float = 1.0,
        *,
        reference: SkeletonPose | None = None,
    ) -> None:
        """Override masked locals or add a delta from a reference pose."""
        weight = _weight(weight)
        inputs = (base, overlay, mask, reference)
        if any(p._layout != self._layout for p in inputs if p is not None):
            raise ValueError("Layer bone names and parents must match.")
        if not weight:
            if self is not base:
                self.blend(base, base, 1)
            return
        for i, (out, factor) in enumerate(zip(self._bones, mask.weights)):
            a, b = base[i], overlay[i]
            t = factor * weight
            if not t or (reference is None and t == 1):
                source = b if t else a
                if out is not source:
                    out.translation = source.translation.copy()
                    out.rotation = source.rotation.copy()
                    out.scale = source.scale.copy()
            elif reference is None:
                out.translation = a.translation.lerp(b.translation, t)
                out.scale = a.scale.lerp(b.scale, t)
                left, right = a.rotation.normalize(), b.rotation.normalize()
                out.rotation = left.slerp(right, t)
            else:
                ref = reference[i]
                out.translation = (
                    a.translation + (b.translation - ref.translation) * t
                )
                out.scale = a.scale + (b.scale - ref.scale) * t
                delta = (b.rotation * ref.rotation.inverse()).normalize()
                offset = Quaternion.identity().slerp(delta, t)
                out.rotation = (offset * a.rotation).normalize()

    def apply(self, model: SkinnedModel3D) -> None:
        """Compose each bone once and queue a single model update."""
        skeleton = model.skin.skeleton
        if _layout(skeleton) != self._layout:
            raise ValueError("Pose bone names and parents must match.")
        transforms = skeleton.bone_local_transforms
        local = skeleton.bone_local_array
        if len(transforms) != len(self) or len(local) != len(self):
            raise ValueError("Incomplete local bone storage.")
        for i, bone in enumerate(self._bones):
            transform = transforms[i]
            transform.set_translation(bone.translation)
            transform._copy_rotation(bone.rotation)
            transform.set_scale(bone.scale)
            local[i] = transform.matrix.values
        model.mark_bones_dirty()
