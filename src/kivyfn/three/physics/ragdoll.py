"""Transfer a live skeletal pose to rigid bodies and blend back to a clip."""

from __future__ import annotations

from math import ceil, degrees, hypot

from kivyfn.three.collision import SphereCollider
from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3
from kivyfn.three.skinning.pose import SkeletonPose
from kivyfn.three.skinning.skinned_model import SkinnedModel3D

from .body import RigidBody3D, _nonnegative
from .joints import BallJoint3D, FixedJoint3D, HingeJoint3D
from .ragdoll_rig import RagdollRig
from .world import PhysicsWorld3D


def _scale(value):
    x, y, z = vector(value)
    if min(x, y, z) <= 0 or max(abs(x - y), abs(x - z)) > x * 1e-4:
        raise ValueError("Ragdolls require positive uniform scale.")
    return x


def _rotation(value):
    norm = hypot(*(number(v) for v in value))
    if not norm:
        raise ValueError("Ragdoll pose has a zero rotation.")
    return value / norm


def _frame(model):
    # The scene may not have flushed parent transforms yet.
    chain = []
    while model is not None:
        chain.append(model)
        model = model.parent
    p, q, scale = Vector3.zero(), Quaternion.identity(), 1.0
    for node in reversed(chain):
        rotation = _rotation(node.rotation)
        size = _scale(node.scale)
        offset = node.translation
        if not node.origin.is_zero():
            offset += node.origin - rotation.rotate_vector(node.origin) * size
        p += q.rotate_vector(offset) * scale
        q *= rotation
        scale *= size
    return p, q, scale


def _frames(frame, pose, parents):
    result = []
    for bone, parent in zip(pose, parents):
        p, q, s = result[parent] if parent >= 0 else frame
        point = p + q.rotate_vector(bone.translation) * s
        rotation = q * _rotation(bone.rotation)
        result.append((point, rotation, s * _scale(bone.scale)))
    return result


def _shapes(start, span, spec):
    """Approximate a segment with up to four overlapping collision spheres."""
    length = span.length
    if length < 1e-7:
        raise ValueError(f"Zero-length ragdoll segment {spec.name!r}.")
    radius = length * spec.radius
    extent = length * (1 + spec.extension)
    if extent <= 2 * radius:
        center = start + span * (0.5 * extent / length)
        return (SphereCollider(center, radius),)
    count = min(4, ceil(extent / (1.8 * radius)))
    step = (extent - 2 * radius) / (count - 1)
    return tuple(
        SphereCollider(start + span * ((radius + i * step) / length), radius)
        for i in range(count)
    )


def _link(spec, body, parent, pose, span, previous):
    anchor, rotation, _ = pose[spec.start]
    if spec.joint == "fixed":
        return FixedJoint3D(body, parent, anchor=anchor)
    axis = None
    if spec.axis is not None:
        axis = rotation.rotate_vector(spec.axis)
    if spec.joint == "hinge":
        if axis is None:
            # Let positive flexion follow the bend at handoff. Straight
            # limbs use a stable perpendicular or a caller-supplied axis.
            unit = span.normalize()
            axis = previous.normalize().cross(unit)
            if axis.length < 1e-4:
                right = rotation.rotate_vector(Vector3(1, 0, 0))
                axis = right - unit * right.dot(unit)
                if axis.length < 1e-4:
                    axis = unit.cross(rotation.rotate_vector(Vector3(0, 1, 0)))
        return HingeJoint3D(
            body, parent, anchor=anchor, axis=axis, limits=spec.limits
        )
    if spec.swing_limit is None and spec.limits is None:
        return BallJoint3D(body, parent, anchor=anchor)
    return BallJoint3D(
        body,
        parent,
        anchor=anchor,
        axis=span if axis is None else axis,
        swing_limit=spec.swing_limit,
        twist_limits=spec.limits,
    )


def _bounded_rotation(joint, spec):
    """Remove residual solver drift from the skin without adding energy."""
    if spec.joint == "fixed":
        return Quaternion.identity()
    if joint._axis is None:
        return joint._relative()
    # At activation both body orientations are identity. Rebuild the
    # relative rotation in the physical parent's initial frame.
    swing, angle = joint._swing_twist()
    twist = degrees(angle)
    if spec.limits is not None:
        low, high = spec.limits
        twist = min(high, max(low, twist))
    rotation = Quaternion.from_axis_angle(joint._axis, twist)
    if spec.joint == "hinge" or swing.length < 1e-12:
        return rotation
    tilt = degrees(swing.length)
    if spec.swing_limit is not None:
        tilt = min(tilt, spec.swing_limit)
    axis = joint.body_b.rotation.conjugate().rotate_vector(swing)
    return Quaternion.from_axis_angle(axis, tilt) * rotation


class Ragdoll3D:
    """One model in a caller-stepped world. No scene or clock ownership."""

    def __init__(
        self,
        world: PhysicsWorld3D,
        model: SkinnedModel3D,
        rig: RagdollRig,
        *,
        mass: float = 70.0,
        friction: float = 0.65,
        linear_damping: float = 0.35,
        angular_damping: float = 2.4,
        layer: int = 0,
        layer_mask: int = -1,
    ):
        if not isinstance(world, PhysicsWorld3D):
            raise TypeError("Expected a PhysicsWorld3D.")
        if not isinstance(model, SkinnedModel3D):
            raise TypeError("Expected a SkinnedModel3D.")
        if not isinstance(rig, RagdollRig):
            raise TypeError("Expected a RagdollRig.")
        rig.validate(model.skin.skeleton)
        self._world = world
        self._model = model
        self._rig = rig
        self._mass = number(mass)
        if self._mass <= 0:
            raise ValueError("Total mass must be positive.")
        self._options = dict(
            friction=_nonnegative(friction, "friction"),
            linear_damping=_nonnegative(linear_damping, "linear_damping"),
            angular_damping=_nonnegative(angular_damping, "angular_damping"),
            layer_mask=layer_mask,
        )
        self._layer = layer
        self._indices = {spec.name: i for i, spec in enumerate(rig.bones)}
        self._bodies = ()
        self._joints = ()
        self._state = "animated"
        self._weight = 0.0

    @property
    def state(self) -> str:
        return self._state

    @property
    def weight(self) -> float:
        """Physics contribution to the output pose, from zero to one."""
        return self._weight

    @property
    def bodies(self) -> tuple[RigidBody3D, ...]:
        return self._bodies

    @property
    def joints(self):
        return self._joints

    def body(self, name: str) -> RigidBody3D:
        """Look up a live body by the rig's logical name."""
        if not self._bodies:
            raise RuntimeError("The ragdoll is not simulating.")
        return self._bodies[self._indices[name]]

    @property
    def displacement(self) -> Vector3:
        """World travel of the mapped root since animation released it."""
        if self._state == "animated":
            return Vector3.zero()
        if self._bodies:
            return self._root_point() - self._start
        return self._frozen_point - self._start

    def _root_point(self):
        root = self._bodies[0]
        return root.position + root.rotation.rotate_vector(self._offset)

    def start(self, *, velocity: Vector3 | None = None) -> None:
        """Capture the currently applied animation, then enable physics."""
        if self._state != "animated":
            raise RuntimeError("Finish recovery or close before restarting.")
        skeleton = self._model.skin.skeleton
        self._rig.validate(skeleton)
        entry = SkeletonPose(skeleton)
        frames = _frames(
            _frame(self._model), entry, skeleton.parent_bone_indices
        )
        bodies, joints, spans = [], [], []
        total = sum(spec.mass for spec in self._rig.bones)
        for spec, parent in zip(self._rig.bones, self._rig.parents):
            start = frames[spec.start][0]
            span = frames[spec.end][0] - start
            shapes = _shapes(start, span, spec)
            for shape in shapes:
                shape.layer = self._layer
            body = RigidBody3D(
                shapes,
                mass=self._mass * spec.mass / total,
                velocity=velocity,
                **self._options,
            )
            if parent >= 0:
                joint = _link(
                    spec, body, bodies[parent], frames, span, spans[parent]
                )
                joints.append(joint)
            bodies.append(body)
            spans.append(span)

        # All geometry and limits have been checked before registration.
        try:
            for body in bodies:
                self._world.add(body)
            for joint in joints:
                self._world.add_joint(joint)
        except Exception:
            for body in reversed(bodies):
                if body._world is self._world:
                    self._world.remove(body)
            raise
        self._entry = entry
        self._output = SkeletonPose(skeleton)
        self._physics = SkeletonPose(skeleton)
        self._initial = tuple(frames[s.start][1] for s in self._rig.bones)
        self._start = frames[self._rig.bones[0].start][0]
        self._offset = self._start - bodies[0].position
        self._bodies = tuple(bodies)
        self._joints = tuple(joints)
        self._state = "simulating"
        self._weight = 1.0

    def _rotations(self):
        deltas = [self._bodies[0].rotation]
        for i, joint in enumerate(self._joints, 1):
            parent = deltas[self._rig.parents[i]]
            delta = _bounded_rotation(joint, self._rig.bones[i])
            deltas.append(parent * delta)
        return {
            spec.start: (delta * initial).normalize()
            for spec, delta, initial in zip(
                self._rig.bones, deltas, self._initial
            )
        }

    def _write(self, point, rotations):
        # Drive only the root translation and mapped rotations. Keeping
        # other local offsets intact prevents visible bone stretch.
        pose = self._physics
        frame = _frame(self._model)
        root = self._rig.bones[0].start
        parents = self._model.skin.skeleton.parent_bone_indices
        frames = []
        for i, parent in enumerate(parents):
            p, q, s = frames[parent] if parent >= 0 else frame
            bone = pose[i]
            if i == root:
                bone.translation = q.conjugate().rotate_vector(point - p)
                bone.translation *= 1.0 / s
            if i in rotations:
                bone.rotation = (q.conjugate() * rotations[i]).normalize()
            position = p + q.rotate_vector(bone.translation) * s
            rotation = (q * bone.rotation).normalize()
            frames.append((position, rotation, s * bone.scale.x))

    def _release(self):
        for body in reversed(self._bodies):
            if body._world is self._world:
                self._world.remove(body)
        self._bodies = ()
        self._joints = ()

    def recover(
        self, duration: float = 0.9, *, floor_y: float | None = None
    ) -> None:
        """Freeze the last physics pose and release its bodies immediately."""
        duration = _nonnegative(duration, "duration")
        if self._state != "simulating":
            raise RuntimeError("Recovery requires active simulation.")
        if not duration:
            self.close()
            return
        self._floor = None if floor_y is None else number(floor_y)
        self._frozen_point = self._root_point()
        self._frozen_rotations = self._rotations()
        if self._floor is not None:
            self._write(self._frozen_point, self._frozen_rotations)
            self._parents = self._model.skin.skeleton.parent_bone_indices
            root = self._rig.bones[0].start
            subtree = {root}
            for i, parent in enumerate(self._parents):
                if parent in subtree:
                    subtree.add(i)
            self._subtree = tuple(subtree)
            frame = _frame(self._model)
            positions = _frames(frame, self._physics, self._parents)
            self._low = self._lowest(positions)
        self._duration = duration
        self._elapsed = 0.0
        self._release()
        self._state = "recovering"

    def _lowest(self, frames):
        return min(frames[i][0].y for i in self._subtree)

    def _clear_floor(self, target, blend):
        # Interpolated limbs can sweep below both endpoint poses. Lift
        # only the mapped subtree and preserve the exact two endpoints.
        frame = _frame(self._model)
        poses = _frames(frame, self._output, self._parents)
        low = self._lowest(poses)
        if low >= self._floor:
            return
        end = self._lowest(_frames(frame, target, self._parents))
        limit = (1 - blend) * min(self._floor, self._low)
        limit += blend * min(self._floor, end)
        if low < limit:
            root = self._rig.bones[0].start
            parent = self._parents[root]
            _, q, scale = poses[parent] if parent >= 0 else frame
            lift = Vector3(0, (limit - low) / scale, 0)
            self._output[root].translation += q.conjugate().rotate_vector(lift)

    def update(self, dt: float, *, animation: SkeletonPose | None = None):
        """Apply physics or blend toward a freshly sampled local pose."""
        dt = _nonnegative(dt, "dt")
        if self._state == "animated":
            if animation is not None:
                animation.apply(self._model)
            return
        if self._state == "simulating":
            self._write(self._root_point(), self._rotations())
            self._physics.apply(self._model)
            return
        elapsed = min(self._duration, self._elapsed + dt)
        if elapsed >= self._duration * (1 - 1e-12):
            elapsed = self._duration
        t = elapsed / self._duration
        blend = t * t * (3 - 2 * t)
        self._write(self._frozen_point, self._frozen_rotations)
        target = self._entry if animation is None else animation
        self._output.blend(self._physics, target, blend)
        if self._floor is not None and 0 < t < 1:
            self._clear_floor(target, blend)
        self._output.apply(self._model)
        self._elapsed = elapsed
        self._weight = 1 - blend
        if t == 1:
            self._state = "animated"

    def close(self) -> None:
        """Cancel any handoff, restore the entry pose and release bodies."""
        if self._state != "animated":
            self._release()
            self._entry.apply(self._model)
            self._state = "animated"
            self._weight = 0.0
