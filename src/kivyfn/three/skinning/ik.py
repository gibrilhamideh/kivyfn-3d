"""Analytic two-bone inverse kinematics for a sampled pose."""

from __future__ import annotations

from math import isfinite, sqrt

from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3

from .pose import BonePose


def _offset(point, origin):
    # Joint positions often come from float32 matrices. Do the projection
    # in double precision so roundoff cannot define the pole direction.
    return Vector3(
        float(point.x) - float(origin.x),
        float(point.y) - float(origin.y),
        float(point.z) - float(origin.z),
    )


def _perpendicular(v):
    # Use a well separated axis even for a vertical or axial limb.
    if abs(v.x) < abs(v.y):
        return Vector3(0, -v.z, v.y).normalize()
    return Vector3(-v.z, 0, v.x).normalize()


def _swing(start, end):
    """Shortest rotation between unit directions, including a half turn."""
    axis = start.cross(end)
    dot = start.dot(end)
    if dot >= 0:
        return Quaternion(axis.x, axis.y, axis.z, 1 + dot).normalize()
    # Near a half turn 1 + dot loses precision. Use sin(angle) instead.
    length = axis.length
    if length < 1e-12:
        axis = _perpendicular(start)
        return Quaternion(axis.x, axis.y, axis.z, 0)
    sine = sqrt((1 - dot) * 0.5)
    axis = axis * (sine / length)
    return Quaternion(axis.x, axis.y, axis.z, length / (2 * sine))


def _bend(axis, pole, arm, reach):
    if pole is not None:
        offset = axis.cross(pole).cross(axis)
        if offset.length_sq > pole.length_sq * 1e-14:
            return offset * (1 / offset.length)

    # Transport the existing bend plane as the goal moves. Projecting the
    # old elbow directly onto the new plane can flip it during a large turn.
    length = reach.length
    old = reach * (1 / length) if length > 0 else axis
    offset = old.cross(arm).cross(old)
    if offset.length_sq <= 1e-14:
        return _perpendicular(axis)
    rise = offset * (1 / offset.length)
    return _swing(old, axis).rotate_vector(rise)


class TwoBoneIK:
    """Non-stretching IK for an arm, leg or other two-segment chain."""

    @staticmethod
    def solve(
        root: Vector3,
        mid: Vector3,
        tip: Vector3,
        target: Vector3,
        hint: Vector3 | None = None,
    ) -> tuple[Quaternion, Quaternion]:
        """Return world rotation deltas for the original upper and lower bones.

        All arguments are positions in the same space. An optional pole
        point guides the elbow or knee. Targets outside the reachable
        distance range are clamped. Each segment must have positive length.
        """
        arm, forearm = _offset(mid, root), _offset(tip, mid)
        goal = _offset(target, root)
        pole = _offset(hint, root) if hint is not None else None
        a, b, distance = arm.length, forearm.length, goal.length
        if not isfinite(a + b + distance) or (
            pole is not None and not isfinite(pole.length_sq)
        ):
            raise ValueError("IK positions must be finite.")
        if a == 0 or b == 0:
            raise ValueError("IK segments must have positive length.")

        start = arm * (1 / a)
        if distance == 0:
            # Fold back on the nearer reach limit. When both bones have
            # equal length the joint is free to point toward the hint.
            aim = start
            if a == b and pole is not None and pole.length_sq > 0:
                aim = pole * (1 / pole.length)
            end = -aim
        else:
            axis = goal * (1 / distance)
            if distance >= a + b:
                aim = end = axis
            elif distance <= abs(a - b):
                aim = axis if a > b else -axis
                end = -aim
            else:
                bend = _bend(axis, pole, start, arm + forearm)
                along = (distance + (a - b) * (a + b) / distance) * 0.5
                height = sqrt(max(0, (a - along) * (a + along)))
                joint = axis * along + bend * height
                aim = joint * (1 / a)
                end = (goal - joint) * (1 / b)

        upper = _swing(start, aim)
        # Carry the upper rotation into the lower segment before bending
        # it. Two unrelated shortest arcs would discard the inherited twist.
        carried = upper.rotate_vector(forearm * (1 / b))
        lower = _swing(carried, end) * upper
        return upper, lower

    @staticmethod
    def apply(
        upper: Quaternion,
        lower: Quaternion,
        parent_rotation: Quaternion,
        root: BonePose,
        mid: BonePose,
        tip: BonePose | None = None,
        tip_delta: Quaternion | None = None,
    ) -> None:
        """Convert solve's world deltas into local pose rotations in place.

        Supply the world rotation of the root's parent. Pass a tip bone
        to retain its original world orientation or add a world tip delta.
        Omit the tip to let it follow the lower bone.
        """
        if tip_delta is not None and tip is None:
            raise ValueError("A tip delta requires a tip bone.")
        world_root = parent_rotation * root.rotation
        world_mid = world_root * mid.rotation
        new_root = upper * world_root
        new_mid = lower * world_mid
        root.rotation = (parent_rotation.conjugate() * new_root).normalize()
        mid.rotation = (new_root.conjugate() * new_mid).normalize()
        if tip is not None:
            world_tip = world_mid * tip.rotation
            if tip_delta is not None:
                world_tip = tip_delta * world_tip
            tip.rotation = (new_mid.conjugate() * world_tip).normalize()
