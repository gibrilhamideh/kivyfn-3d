"""Small coupled impulse solves for rigid joints in a collision substep."""

from __future__ import annotations

from math import cos, radians, sin

import numpy as np

from kivyfn.three.math.vector import Vector3

from .body import _turn
from .joints import BallJoint3D, DistanceJoint3D, FixedJoint3D, HingeJoint3D

_XYZ = np.eye(3)


def _jacobian(arm, directions, angular):
    """Map center velocity and spin to relative speed at an anchor."""
    rows = np.zeros((len(directions) + len(angular), 6))
    rows[:len(directions), :3] = directions
    x, y, z = arm
    cross = ((0, -z, y), (z, 0, -x), (-y, x, 0))
    rows[:len(directions), 3:] = directions @ np.transpose(cross)
    if len(angular):
        rows[len(directions):, 3:] = angular
    return rows


def _response(body, rows):
    """Columns of inverse mass times the transposed Jacobian."""
    response = rows.T.copy()
    response[:3] *= body._inv_mass
    if isinstance(body._inverse, float):
        response[3:] *= body._inverse
    else:
        inverse = [tuple(body._inverse_inertia(Vector3(*v))) for v in _XYZ]
        response[3:] = np.transpose(inverse) @ response[3:]
    return response


def _hinge_basis(axis):
    x, y, z = axis
    side = Vector3(-y, x, 0) if abs(x) > abs(z) else Vector3(0, -z, y)
    u = side.normalize()
    return np.array([tuple(u), tuple(axis.cross(u)), tuple(axis)])


class _BallStops:
    """Solve angular stops while keeping the pivot closed."""

    def __init__(self, joint):
        self.joint = joint
        self.swing = None
        self.twist = None
        if joint.swing_limit is not None and joint.swing_limit < 180:
            self.swing = radians(joint.swing_limit)
        if joint.twist_limits is not None:
            self.twist = tuple(map(radians, joint.twist_limits))
        self.accumulated = [0.0, 0.0, 0.0]
        self.rows = []

    def prepare(self, mass, inverse):
        # Each angular impulse needs a linear reaction at an offset pivot.
        # Eliminate the three pivot rows once per substep. The remaining
        # inverse inertia maps angular impulses to relative spin.
        self.coupling = mass[3:, :3]
        self.reaction = inverse @ mass[:3, 3:]
        self.response = mass[3:, 3:] - self.coupling @ self.reaction

    def sample(self):
        self.rows.clear()
        swing, angle = self.joint._swing_twist()
        size = swing.length
        normal = swing * (1 / size) if size else Vector3.zero()
        if self.swing == 0:
            for i, axis in enumerate(_hinge_basis(self.joint.axis)[:2]):
                self.rows.append((i, axis, axis @ tuple(swing), 0))
        elif self.swing is not None and size and size >= self.swing - 1e-9:
            offset = max(0.0, size - self.swing)
            self.rows.append((0, np.array(tuple(normal)), offset, -1))

        if self.twist is None:
            return
        low, high = self.twist
        if low + 1e-9 < angle < high - 1e-9:
            return
        side = 1 if angle <= low + 1e-9 else -1
        if low == high:
            side = 0
        # The twist gradient points along the bisector of the two axes.
        # Project angular error onto its unit direction, accounting for
        # the gradient's length 1 / cos(swing / 2).
        axis = self.joint.axis
        scale = cos(size / 2)
        direction = axis * scale + normal.cross(axis) * sin(size / 2)
        offset = (angle - min(high, max(low, angle))) * scale
        self.rows.append((2, np.array(tuple(direction)), offset, side))

    def impulse(self, linear, speed):
        angular = np.zeros(3)
        if self.rows:
            spin = self.coupling @ linear
            if speed is not None:
                spin += speed
            for i, axis, error, side in self.rows:
                response = self.response @ axis
                weight = axis @ response
                if weight <= 0:
                    continue
                residual = axis @ spin
                if speed is None:
                    residual += error
                old = self.accumulated[i] if speed is not None else 0.0
                change = -residual / weight
                if side and (old + change) * side < 0:
                    change = -old
                if speed is not None:
                    self.accumulated[i] = old + change
                angular += axis * change
                spin += response * change
            linear -= self.reaction @ angular
        return np.concatenate((linear, angular))


class JointSolver:
    """Factor the joint once, then iterate alongside the contact impulses."""

    def __init__(self, joint):
        self.joint = joint
        a, b = joint.body_a, joint.body_b
        start, end = joint.anchor_a, joint.anchor_b
        directions = _XYZ
        self.angular = ()
        self.limits = None
        self.stop_impulse = 0.0
        self.ball = None
        if isinstance(joint, DistanceJoint3D):
            delta = start - end
            length = delta.length
            axis = delta * (1 / length) if length else Vector3(1, 0, 0)
            directions = np.array([tuple(axis)])
        elif isinstance(joint, FixedJoint3D):
            self.angular = _XYZ
        elif isinstance(joint, BallJoint3D):
            if joint.swing_limit is not None or joint.twist_limits is not None:
                self.angular = _XYZ
                self.ball = _BallStops(joint)
        elif isinstance(joint, HingeJoint3D):
            self.angular = _hinge_basis(joint.axis)
            if joint.limits is None:
                self.angular = self.angular[:2]
            else:
                self.limits = tuple(map(radians, joint.limits))

        rows = _jacobian(start - a._position, directions, self.angular)
        response = _response(a, rows)
        if b is not None:
            other = -_jacobian(end - b._position, directions, self.angular)
            rows = np.hstack((rows, other))
            response = np.vstack((response, _response(b, other)))

        # Solve the whole pivot at once. Independent axes converge poorly
        # on small spheres with long lever arms. Angular motion uses world
        # inertia, while the velocity state stores angular momentum.
        mass = rows @ response
        block = mass[:3, :3] if self.ball else mass
        try:
            self.inverse = np.linalg.inv(block)
        except np.linalg.LinAlgError:
            self.inverse = np.linalg.pinv(block, hermitian=True)
        if self.ball:
            self.ball.prepare(mass, self.inverse)
        self.pose = response
        self.kick = rows.T.copy()
        for i in range(0, rows.shape[1], 6):
            self.kick[i:i + 3] = response[i:i + 3]

    def _errors(self):
        # Read live arms because earlier constraints may have changed the
        # pose. An off-center anchor moves with both translation and spin.
        joint = self.joint
        a, b = joint.body_a, joint.body_b
        start, end = joint.anchor_a, joint.anchor_b
        gap = start - end
        spin = a.angular_velocity
        speed = a._velocity + spin.cross(start - a._position)
        if b is not None:
            omega = b.angular_velocity
            speed -= b._velocity + omega.cross(end - b._position)
            spin -= omega
        if isinstance(joint, DistanceJoint3D):
            length = gap.length
            axial = speed.dot(gap) / length if length else speed.x
            return [length - joint.length], [axial], None
        if isinstance(joint, FixedJoint3D):
            return [*gap, *joint._angular_error()], [*speed, *spin], None
        if self.ball:
            self.ball.sample()
            if self.ball.rows:
                stops = [row[2] for row in self.ball.rows]
                return [*gap, *stops], [*speed, *spin], None
        if not isinstance(joint, HingeJoint3D):
            return list(gap), list(speed), None

        swing, angle = joint._swing_twist()
        tilt = self.angular[:2] @ tuple(swing)
        errors = [*gap, *tilt]
        speeds = [*speed, *(self.angular @ tuple(spin))]
        if self.limits is None:
            return errors, speeds, None
        low, high = self.limits
        errors.append(angle - min(high, max(low, angle)))
        if low == high:
            return errors, speeds, None
        if angle <= low + 1e-9:
            return errors, speeds, 1
        if angle >= high - 1e-9:
            return errors, speeds, -1
        return errors, speeds, 0

    def _impulse(self, error, stop, velocity):
        if self.ball:
            linear = -(self.inverse @ error[:3])
            spin = error[3:] if velocity else None
            return self.ball.impulse(linear, spin)
        impulse = -(self.inverse @ error)
        if stop is None:
            return impulse
        # The last row is the hinge twist. A stop may push inward but
        # cannot hold a load in the other direction. Releasing that row
        # also changes the pivot reactions through the same inverse mass.
        old = self.stop_impulse if velocity else 0.0
        total = old + impulse[-1]
        if not stop or (velocity and total * stop < 0):
            impulse -= self.inverse[:, -1] * (total / self.inverse[-1, -1])
            total = 0.0
        if velocity:
            self.stop_impulse = total
        return impulse

    def solve(self):
        a, b = self.joint.body_a, self.joint.body_b
        errors, speed, stop = self._errors()
        correct = max(map(abs, errors)) > 1e-10
        free = stop is not None and stop * speed[-1] >= 0
        active = speed[:-1] if free and not self.stop_impulse else speed
        kick = max(map(abs, active)) > 1e-10
        if kick:
            change = self.kick @ self._impulse(speed, stop, True)
            self._apply(a, change, True)
            if b is not None:
                self._apply(b, change[6:], True)
        if correct:
            change = self.pose @ self._impulse(errors, stop, False)
            self._apply(a, change, False)
            if b is not None:
                self._apply(b, change[6:], False)
        return correct or kick

    @staticmethod
    def _apply(body, change, velocity):
        x, y, z, u, v, w = change[:6].tolist()
        linear, angular = Vector3(x, y, z), Vector3(u, v, w)
        if velocity:
            body._velocity += linear
            body._momentum += angular
        else:
            body._position += linear
            if angular.length_sq:
                body._rotation = _turn(body._rotation, angular, 1.0)
