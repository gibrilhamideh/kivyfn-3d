"""Finite-duration corrections to a moving local pose, before foot IK."""

from math import atan2, cos, pi, sin, sqrt

from ..math.quaternion import Quaternion
from ..math.vector import Vector3
from ..skinning.pose import SkeletonPose


def _angular_step(old, new, rate):
    # Left multiplication expresses angular motion in the parent frame.
    delta = new * old.conjugate()
    if delta.w < 0:
        delta = -delta
    x, y, z = delta.x, delta.y, delta.z
    length = sqrt(x * x + y * y + z * z)
    if length < 1e-10:
        return None
    # Keep half angles throughout. Bound extrapolation across discontinuities.
    angle = min(atan2(length, delta.w) * rate, pi / 4)
    return x / length, y / length, z / length, angle


def _scale_step(old, new, rate):
    # Preserve the sign of each predicted scale, even on a tiny bone.
    def step(a, b):
        return max(-abs(b), min(abs(b), (b - a) * rate))

    return Vector3(step(old.x, new.x), step(old.y, new.y), step(old.z, new.z))


class PoseHistory:
    """Keep one frame behind the player's last output, independent of IK."""

    def __init__(self, skeleton):
        self.previous = tuple(SkeletonPose(skeleton))
        self.dt = 0.0

    def remember(self, pose, dt):
        # Samplers may reuse and mutate every part of the supplied pose.
        self.dt = dt if pose is not None else 0.0
        if not self.dt:
            return
        for dst, src in zip(self.previous, pose):
            a, b = dst.translation, src.translation
            a.x, a.y, a.z = b.x, b.y, b.z
            a, b = dst.rotation, src.rotation
            a.x, a.y, a.z, a.w = b.x, b.y, b.z, b.w
            a, b = dst.scale, src.scale
            a.x, a.y, a.z = b.x, b.y, b.z

    def capture(self, pose, duration):
        """Estimate velocity once, scaled to the prediction interval."""
        if not 1e-6 <= self.dt <= 0.2:
            return None
        # Long fades must not extrapolate a short sample indefinitely.
        horizon = min(duration, 0.2, 20 * self.dt)
        rate = horizon / self.dt
        steps = []
        for i, (old, new) in enumerate(zip(self.previous, pose)):
            move = resize = None
            if old.translation.distance_sq(new.translation) > 0:
                move = (new.translation - old.translation) * rate
            if old.scale.distance_sq(new.scale) > 0:
                resize = _scale_step(old.scale, new.scale, rate)
            turn = _angular_step(old.rotation, new.rotation, rate)
            if move is not None or turn is not None or resize is not None:
                steps.append((i, move, turn, resize))
        return (horizon, steps) if steps else None


def carry_velocity(pose, motion, elapsed):
    """Add the decaying velocity term to a smoothstep snapshot blend."""
    horizon, steps = motion
    if not 0 < elapsed < horizon:
        return
    t = elapsed / horizon
    # t * (1 - smoothstep(t)) has unit initial slope and ends at rest.
    amount = t * (1 - t) ** 2 * (1 + 2 * t)
    for i, move, turn, resize in steps:
        bone = pose[i]
        if move is not None:
            bone.translation += move * amount
        if resize is not None:
            bone.scale += resize * amount
        if turn is not None:
            x, y, z, angle = turn
            half = angle * amount
            s = sin(half)
            delta = Quaternion(x * s, y * s, z * s, cos(half))
            bone.rotation = (delta * bone.rotation).normalize()
