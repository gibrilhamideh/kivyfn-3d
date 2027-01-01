"""Buoyancy, current response and a procedural humanoid swimming cycle."""

from __future__ import annotations

from math import cos, exp, hypot, sin, tau

from .math._validation import number, vector
from .math.quaternion import Quaternion
from .math.vector import Vector3
from .skinning.pose import SkeletonPose


class SwimmingController:
    """Generate world-space displacement for a collision controller.

    Call update at each physics step with a WaterSample (or None on land),
    the actual foot height and a horizontal input vector. While swimming
    apply the result with CharacterController3D.move. In shallow water
    keep walking and multiply land speed by wade_scale. Distances are in
    metres, times in seconds. Call reset after a teleport.
    """

    def __init__(
        self,
        *,
        immersion=1.31,
        speed=2.55,
        fast_speed=3.65,
        vertical_speed=2.5,
        drag=5.5,
        buoyancy=9.0,
    ):
        for name, value in (
            ("immersion", immersion),
            ("speed", speed),
            ("fast_speed", fast_speed),
            ("vertical_speed", vertical_speed),
            ("drag", drag),
            ("buoyancy", buoyancy),
        ):
            value = number(value)
            if value <= 0:
                raise ValueError(f"{name} must be positive.")
            setattr(self, name, value)
        self.reset()

    def reset(self):
        self.velocity = Vector3.zero()
        self.swimming = self.diving = self.wading = False
        self.wade_scale = 1.0
        self.effort = 0.0
        self._target = self.immersion

    def update(
        self, dt, feet_y, water, direction, *, vertical=0, running=False
    ) -> Vector3:
        """Use negative vertical input to dive and positive to surface.

        Releasing input underwater maintains depth. Near the surface the
        swimmer returns to the floating equilibrium instead.
        """
        dt = number(dt)
        if dt < 0:
            raise ValueError("dt must be nonnegative.")
        feet_y = number(feet_y)
        x, _, z = vector(direction)
        vertical = max(-1.0, min(1.0, number(vertical)))
        depth = 0.0 if water is None else number(water.depth)
        wet = 0.0 if water is None else number(water.level) - feet_y
        # Hysteresis keeps small bank irregularities from toggling modes.
        threshold = self.immersion * (0.8 if self.swimming else 0.94)
        if min(wet, depth) < threshold:
            self.reset()
            self.wading = min(wet, depth) > 0
            if self.wading:
                self.wade_scale -= 0.45 * min(wet, depth) / self.immersion
            return Vector3.zero()

        self.swimming, self.wading = True, False
        self.wade_scale = 1.0
        speed = self.fast_speed if running else self.speed
        magnitude = hypot(x, z)
        speed /= max(1, magnitude)
        flow_x, _, flow_z = vector(water.flow)
        vx = flow_x + x * speed
        vz = flow_z + z * speed
        velocity = self.velocity
        response = 1.0 - exp(-self.drag * dt)
        velocity.x += (vx - velocity.x) * response
        velocity.z += (vz - velocity.z) * response

        self._target -= vertical * self.vertical_speed * dt
        if dt and not vertical and self._target < self.immersion * 1.28:
            self._target = self.immersion
        # Leave clearance for the capsule at the bed. The collision
        # controller still resolves slopes and submerged obstacles.
        self._target = max(self.immersion, min(depth - 0.08, self._target))
        self.diving = wet > self.immersion * 1.28
        # Exact critically damped spring for a fixed target over this step.
        omega = self.buoyancy
        offset = self._target - wet
        term = velocity.y + omega * offset
        decay = exp(-omega * dt)
        dy = (offset + term * dt) * decay - offset
        velocity.y = (velocity.y - omega * term * dt) * decay
        lift = velocity.y / self.vertical_speed
        stroke = min(1.0, hypot(magnitude, lift))
        self.effort += (stroke - self.effort) * response
        return Vector3(velocity.x * dt, dy, velocity.z * dt)


def _align(source, target):
    """Shortest rotation between two unit vectors, including opposites."""
    axis = source.cross(target)
    w = 1.0 + source.dot(target)
    if w < 1e-7:
        other = Vector3(1, 0, 0) if abs(source.x) < 0.8 else Vector3(0, 1, 0)
        return Quaternion(*source.cross(other).normalize(), 0)
    return Quaternion(*axis, w).normalize()


def _direction(side, pitch, spread):
    return Vector3(
        side * sin(spread),
        -cos(pitch) * cos(spread),
        -sin(pitch) * cos(spread),
    )


class SwimPose:
    """Sample sculling, breaststroke arms and alternating kicks.

    Create before playback from a skeleton in its rest pose. Each limb
    is a tuple of three flat bone indices, from shoulder to wrist or hip
    to ankle. Omit chains unavailable on a partial skin. The optional
    basis rotates skeleton space into Y-up, -Z-forward character space.
    Pitch the character root separately to orient it in the water.
    """

    def __init__(
        self,
        skeleton,
        *,
        left_arm=None,
        right_arm=None,
        left_leg=None,
        right_leg=None,
        head=None,
        basis=None,
    ):
        self.pose = SkeletonPose(skeleton)
        rotations = []
        parents = skeleton.parent_bone_indices
        basis = Quaternion.identity() if basis is None else basis.normalize()
        for i, bone in enumerate(self.pose):
            parent = parents[i]
            rotation = basis if parent < 0 else rotations[parent]
            rotations.append((rotation * bone.rotation).normalize())

        def parent_of(i):
            parent = parents[i]
            return basis if parent < 0 else rotations[parent]

        self._limbs = []
        used = set()
        for chain, side, arm in (
            (left_arm, -1, True),
            (right_arm, 1, True),
            (left_leg, -1, False),
            (right_leg, 1, False),
        ):
            if chain is None:
                continue
            valid = range(len(parents))
            if len(chain) != 3 or any(i not in valid for i in chain):
                raise ValueError("Each limb requires three bone indices.")
            a, b, c = chain
            if parents[b] != a or parents[c] != b or used.intersection(chain):
                raise ValueError("Expected separate, direct limb chains.")
            used.update(chain)
            upper = self.pose[b].translation.normalize()
            lower = self.pose[c].translation.normalize()
            if not upper.length or not lower.length:
                raise ValueError("Limb segments must have positive length.")
            segments = []
            for i, axis in ((a, upper), (b, lower)):
                rest = rotations[i]
                segments.append((i, rest, rest.rotate_vector(axis)))
            self._limbs.append((side, arm, parent_of(a), segments))
        self._head = None
        if head is not None:
            if head not in range(len(parents)) or head in used:
                raise ValueError("Expected a separate head bone.")
            self._head = head, parent_of(head).inverse(), rotations[head]

    def sample(self, phase, effort, *, diving=False) -> SkeletonPose:
        """Write a reusable local pose. One cycle spans phase 0 through 1."""
        t = tau * (number(phase) % 1.0)
        drive = number(effort)
        if not 0 <= drive <= 1:
            raise ValueError("effort must be between 0 and 1.")
        for side, arm, parent, segments in self._limbs:
            if arm:
                # Extend, pull out to the sides, then recover under the chest.
                scull = 0.42 + 0.18 * sin(t)
                stroke = 1.56 + 1.18 * cos(t)
                pitch = scull + drive * (stroke - scull)
                width = 0.89 + 0.21 * cos(t)
                spread = width + drive * (0.2 + 1.06 * max(0, sin(t)) - width)
                bend = 0.72 + drive * (0.14 - 0.64 * cos(t))
                end = _direction(side, pitch + bend, spread * 0.65 - 0.16)
            else:
                kick = side * sin(t * 2)
                pitch = 0.22 * (1 - drive) + 0.29 * kick
                spread = 0.19 - 0.12 * drive
                bend = 0.46 - 0.24 * drive + 0.19 * kick
                end = _direction(side, pitch - bend, spread)
            start = _direction(side, pitch, spread)
            for (i, rest, axis), target in zip(segments, (start, end)):
                orientation = _align(axis, target) * rest
                self.pose[i].rotation = parent.inverse() * orientation
                parent = orientation
        if self._head is not None:
            i, inverse, rest = self._head
            angle = drive * (0.16 if diving else 0.36)
            lift = Quaternion(sin(angle), 0, 0, cos(angle))
            self.pose[i].rotation = inverse * lift * rest
        return self.pose
