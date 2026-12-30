"""Combine built-in bone tracks without changing their sampling order."""

from __future__ import annotations

from typing import cast

from kivyfn.three.animations.channel import BoundAnimationChannel
from kivyfn.three.animations.interpolation import AnimationInterpolation
from kivyfn.three.animations.sampler import AnimationSampler
from kivyfn.three.animations.target import BoneAnimationTarget
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3
from kivyfn.three.skinning.skeleton import Skeleton
from kivyfn.three.skinning.skin import Skin
from kivyfn.three.skinning.skinned_model import SkinnedModel3D


def _pose_model(
    channels: tuple[BoundAnimationChannel, ...],
) -> SkinnedModel3D | None:
    # Bound channels and their targets can change between samples. Check
    # the live bindings before deferring any observable matrix writes.
    if type(channels) is not tuple or len(channels) < 2:
        return None
    first = channels[0]
    if type(first) is not BoundAnimationChannel:
        return None
    if type(first.target) is not BoneAnimationTarget:
        return None
    model = first.target.model
    if type(model) is not SkinnedModel3D or type(model.skin) is not Skin:
        return None
    skeleton = model.skin.skeleton
    if type(skeleton) is not Skeleton:
        return None
    transforms = skeleton.bone_local_transforms
    owners: dict[Transform, int] = {}
    for channel in channels:
        if type(channel) is not BoundAnimationChannel:
            return None
        target = channel.target
        if type(target) is not BoneAnimationTarget:
            return None
        if target.model is not model:
            return None
        index = target.bone_index
        if type(index) is not int or not 0 <= index < len(transforms):
            return None
        transform = transforms[index]
        if type(transform) is not Transform:
            return None
        # Shared transforms require an immediate snapshot for each bone.
        if owners.setdefault(transform, index) != index:
            return None
        sampler = channel.sampler
        if type(sampler) is not AnimationSampler:
            return None
        if channel.path == "rotation":
            if sampler.interpolator is not AnimationInterpolation.quaternion:
                return None
        elif channel.path in ("translation", "scale"):
            if sampler.interpolator is not AnimationInterpolation.vector3:
                return None
        else:
            return None
    return model


def apply_bone_pose(
    channels: tuple[BoundAnimationChannel, ...], time: float
) -> bool:
    """Return False before sampling if ordinary channel dispatch is needed."""
    model = _pose_model(channels)
    if model is None:
        return False

    skeleton = model.skin.skeleton
    transforms = skeleton.bone_local_transforms
    local = skeleton.bone_local_array
    # Translation updates the last column directly. Rotation and scale
    # share the linear block, even when their channels are interleaved.
    linear: dict[int, bool] = {}
    try:
        for channel in channels:
            index = cast(BoneAnimationTarget, channel.target).bone_index
            transform = transforms[index]
            value = channel.sampler.sample(time)
            if channel.path == "translation":
                transform.set_translation(cast(Vector3, value))
                linear.setdefault(index, False)
            elif channel.path == "rotation":
                transform._copy_rotation(cast(Quaternion, value))
                linear[index] = True
            else:
                transform._copy_scale(cast(Vector3, value))
                linear[index] = True
    finally:
        # Keep earlier successful writes visible if a later sample fails.
        for index, rebuild in linear.items():
            transform = transforms[index]
            if rebuild:
                transform._write_linear_matrix()
            local[index] = transform.matrix.values
        if linear:
            model.mark_bones_dirty()
    return True
