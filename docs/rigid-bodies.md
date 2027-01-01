# Rigid bodies, joints and ragdolls in 7I.5

A PhysicsWorld3D advances independently of the renderer. Use the world
space of your existing collision index. Reserve one physics simulation
per index. KivyFN does not advance it automatically.

```python
from kivyfn.three import (
    BoxCollider,
    PhysicsWorld3D,
    RigidBody3D,
    SphereCollider,
)
from kivyfn.three.math.vector import Vector3

world = PhysicsWorld3D()
floor = BoxCollider(Vector3(0, -0.5, 0), Vector3(10, 1, 10))
world.collisions.add(floor)

parts = (
    SphereCollider(Vector3(-0.5, 2, 0), 0.5),
    SphereCollider(Vector3(0.5, 2, 0), 0.5),
)
body = RigidBody3D(
    parts,
    mass=2,
    friction=0.3,
    restitution=0.4,
    linear_damping=0.3,
    angular_damping=1.6,
)
world.add(body)
body.apply_impulse(Vector3(0, 0, 3), point=parts[1].center)


def update(dt):
    world.advance(dt)
    return body.position, body.rotation
```

For the interactive example, run `uv run playground 3d physics` in
kivyfn-playground. The mint sphere transfers momentum to a rigid pair.
The renderer reads the live part centers. Press S for a stack of three
independent spheres. Wait for 3/3 asleep and press W to launch the top
sphere. Space replays the current setup from the same view.

## Ownership and shape support

- Use `PhysicsWorld3D(existing_index)` to share a CollisionWorld3D.
  The world treats existing boxes, upright capsules, spheres and finite
  terrain as fixed obstacles. CharacterController3D remains kinematic.
  A character can query the new shapes but receives no solver impulses.
- Supply one unregistered SphereCollider or a sequence of them per
  RigidBody3D. Their initial world centers set the body's shape and center
  of mass. Each solid sphere contributes in proportion to its volume at
  uniform density, including overlaps. A rigid compound has fixed local
  offsets and a full inertia tensor. No internal contacts are generated.
- Set the body's position or rotation to teleport. Do not move or
  unregister individual attached colliders. A pose assignment preserves
  world momentum. Use the position and rotation getters to drive a visual
  with a pivot at the mass center. The initial rotation is identity.
- Set layer on each sphere and layer_mask on the body. Both moving bodies
  must allow the other's layer. Disabled spheres and triggers do not
  block motion. Triggers can still be queried with CollisionWorld3D.
  Filtering never changes the mass distribution.
- `world.remove(body)` unregisters its parts, discards pending forces
  and leaves its velocities intact. `world.clear()` resets the clock and
  detaches all moving bodies. The caller retains its static obstacles.
  Remove those separately when the scene is destroyed.

## Time and forces

Use meters, kilograms and seconds. Gravity defaults to (0, -9.81, 0).
Velocities are world vectors, with angular velocity in radians per second.
Rotation uses the engine Quaternion. Pose and velocity getters return copies.

`step()` runs one fixed tick (default 1/120 s). `advance(dt)` consumes
frame seconds and returns the tick count. Choose one clock. With
`max_steps=8`, excess whole ticks are discarded and counted in
`dropped_time` in seconds. Fractional time carries forward. Stop calling
advance when paused. Avoid submitting the full pause duration on resume.

- `apply_impulse(impulse, point=...)` changes momentum immediately.
- `apply_force(force, point=...)` and `apply_torque(torque)` accumulate
  until the next fixed tick and are then consumed once. The optional
  point is in world space and defaults to the center of mass. Use
  `clear_forces()` to cancel queued forces and torques.
- For a sustained force, call apply_force before each step in a fixed
  simulation loop. A render frame can contain zero or multiple ticks.

## Joints

Create the bodies, attach them to the same world and describe each
attachment in **world space**. The engine converts anchors to body-local
coordinates at joint construction. With no second body, the second
endpoint stays fixed in the world. This example hangs a sphere one meter
below a pivot and launches it sideways.

```python
from kivyfn.three import (
    HingeJoint3D,
    PhysicsWorld3D,
    RigidBody3D,
    SphereCollider,
)
from kivyfn.three.math.vector import Vector3

world = PhysicsWorld3D(iterations=8)
bob = world.add(RigidBody3D(SphereCollider(Vector3(0, 1, 0), 0.2)))
hinge = HingeJoint3D(
    bob,
    anchor=Vector3(0, 2, 0),
    axis=Vector3(0, 0, 1),
    limits=(-35, 35),
)
world.add_joint(hinge)
bob.apply_impulse(Vector3(4, 0, 0))
world.step()
print(hinge.angle, hinge.error)
```

| Constructor with two bodies | Constraint |
|---|---|
| `FixedJoint3D(a, b)` | Keep the initial relative position and orientation. Optional `anchor` defaults to the center of A. |
| `BallJoint3D(a, b, anchor=p)` | Keep the two points together and allow free relative rotation. |
| `DistanceJoint3D(a, b)` | Keep the initial distance between the centers. Optional `anchor_a`, `anchor_b` and positive `length` override these defaults. |
| `HingeJoint3D(a, b, anchor=p, axis=n)` | Keep the pivot together and allow relative rotation around the supplied nonzero axis. |

A world distance joint requires a fixed `anchor_b`. Distance constraints
resist compression as well as extension. For zero separation, use a ball
joint. All four constructors accept `collide_connected=False`. With the
default, the solver skips contacts between the linked bodies. Their
colliders stay visible to queries and can still hit other bodies.
Set `collide_connected=True` on every joint between two bodies to permit
contact subject to ordinary masks and triggers.

For hinges, the initial orientation defines zero. Positive rotation follows
the right-hand rule for A relative to B. The axis moves with B. Supply
`limits=(low, high)` in degrees with `-180 <= low <= 0 <= high <= 180`.
Omit limits for free rotation. The signed `angle` wraps at a half-turn
on an unlimited hinge. A limited hinge stops outward rotation and allows
immediate motion back into range. Read `axis` for the current world axis.

Every joint exposes `body_a`, `body_b`, `anchor_a`, `anchor_b` and `error`.
Anchor getters return current world points. Error is the absolute distance
from the requested length in meters, or the separation of the two pivot
points for the other joint types. It measures positional drift only.

- `world.add_joint(joint)` returns the joint. `world.joints` reports a
  tuple in solver order. Call `world.remove_joint(joint)` to release a
  constraint without resetting the velocities. Re-adding a joint preserves
  its original attachment frames. Construct a new joint to capture a new
  pose.
- Removing a body also detaches its incident joints. Clearing the world
  removes all joints. Linked bodies sleep and wake together. A world
  attachment can support a hanging group under gravity. Adding or removing
  a joint wakes its endpoints.
- The solver iterates joints with contacts. It uses the body's mass and
  full inertia tensor. Pose correction is separate from momentum changes.
  Long chains, extreme mass ratios and contradictory constraints can
  leave residual errors. Increase solver iterations or reduce the fixed
  time step for demanding setups. Limited joints request extra substeps
  for rapid relative spin, subject to the same world cap as translation.
  Very fast rotation beyond that cap can still skip a stop.

In Playground, `uv run playground 3d joints` shows a limited pendulum
and a chain using the other three joint types. The rods, stand and angle
marks are visual guides. Only the spheres have colliders. Motors and
breakable joints remain open.

### Ball joint rotation limits

An optional world-space `axis` defines the twist direction, carried by B.
Supply `swing_limit=45` to constrain tilt to a 45° cone, or
`twist_limits=(-20, 30)` to bound spin around that direction, or both.
Swing ranges from 0° to 180°. Twist limits use the same signed range
as hinges. The initial relative orientation is zero. Read `swing_angle`
and `twist_angle` in degrees. At an exact 180° swing, twist is undefined
and reports zero. Without an axis both readings are zero and rotation
is free. Existing ball joints keep their original behavior.

## Ragdolls and animation handoff

Run `uv run playground 3d ragdoll --character pilot` from Playground.
The gallery applies an impulse to the torso of an existing animated
character. It demonstrates the following workflow for a SkinnedModel3D
called `model` and its already playing AnimationPlayer called `player`.

```python
from kivyfn.three import BoxCollider, PhysicsWorld3D, Ragdoll3D, RagdollRig
from kivyfn.three.math.vector import Vector3

world = PhysicsWorld3D(iterations=8)
world.collisions.add(BoxCollider(Vector3(0, -0.1, 0), Vector3(20, 0.2, 20)))
rig = RagdollRig.humanoid(model.skin.skeleton)
rag = Ragdoll3D(world, model, rig, mass=70)


def hit(velocity):
    if rag.state == "animated":
        rag.start(velocity=velocity)
        rag.body("torso").apply_impulse(Vector3(0, 12, -108))


def update(dt):
    world.advance(dt)
    if rag.state == "simulating":
        rag.update(dt)
    else:
        rag.update(dt, animation=player.tick(dt, apply=False))


def recover(actor_root):
    if rag.state == "simulating":
        delta = rag.displacement
        rag.recover(duration=0.9, floor_y=0)
        actor_root.translate_by(Vector3(delta.x, 0, delta.z))
        rag.update(0, animation=player.tick(0, apply=False))
```

- Capture the applied clip before impact. Supply an optional world linear
  velocity in meters per second to all segments. Angular motion comes from
  the simulation. Each segment starts with identity body rotation and
  collision geometry aligned with the current pose.
- Step the world once per frame for all actors, then call each ragdoll's
  `update`. Avoid another animator, IK pass or controller writing the
  same pose. Synchronize any attached props after updating the pose.
  The ragdoll controls the mapped root translation and the segment
  rotations. Helpers and local bone lengths retain their captured values.
- `displacement` is world travel of the mapped root since impact, in
  meters. The example moves a top-level actor on a flat plane. Convert
  the offset into the parent's frame for nested actors. Resolve the
  landing point against gameplay obstacles before moving a controller.
  The engine leaves origin placement and re-enabling gameplay to you.
- `recover` freezes the fallen pose in world space and removes its bodies
  and joints immediately. `weight` falls smoothly from one to zero as the
  skin blends toward the fresh pose. Without a target it returns to the
  entry pose. Optional `floor_y` lifts the mapped subtree to limit dips
  of joint centers below a flat floor during interpolation. It preserves
  both endpoint poses, including any original penetration. This does
  not test mesh vertices or supply a stand-up clip.
- Use `recover(0)` for immediate restoration or `close()` to cancel any
  active handoff and release its bodies. Reuse the ragdoll after it is
  animated again. Its `bodies` and `joints` tuples are live only while
  simulating. Leave their registration to the ragdoll.

### Fitting and tuning

`RagdollRig.humanoid` matches common names and checks the parent paths.
Supply exact names for ambiguous roles, for example
`joints={"pelvis": "MainHip", "left_forearm": "Elbow.L"}`. Supported
roles are pelvis, spine, neck, head, optional head_end, and left/right
variants of upper_arm, forearm, hand, thigh, shin and foot. A spine must
lie between pelvis and neck. Positive uniform scales are required for
the model, its ancestors and bones. A missing or ambiguous role, a
zero-length segment or a disconnected chain fails before registration.

The standard mapping creates 11 bodies. The pelvis is the root. The
torso, head, upper arms and thighs have limited ball joints. Forearms
and shins use hinges. Limits are relative to the captured pose. For
straight limbs with ambiguous flexion, supply a local axis explicitly.
Reuse a rig on an equivalent skeleton with the same names and parents.

```python
from dataclasses import replace

bones = [
    replace(bone, limits=(-10, 80)) if bone.name == "left_shin" else bone
    for bone in rig.bones
]
custom = RagdollRig(model.skin.skeleton, bones)
```

For other skeletons, supply your own `RagdollBone` definitions with
unique names and start indices in the flat, parent-first skeleton.
Each end must descend from its start without crossing another mapped
start. Each segment attaches to its nearest mapped ancestor. Specify
one `root`, then `fixed`, `ball` or `hinge` connections. The mass values
are relative weights. Radius and any extension beyond the end are
fractions of segment length. Each segment uses up to four spheres.
The optional axis is local to the start bone. The default ball axis
follows the segment. A hinge uses the current bend or a perpendicular
fallback. `limits` controls hinge angle or ball twist. `swing_limit`
applies only to a ball.

The iterative solver can drift briefly at impact. The skin bounds
relative angles separately without changing physical momentum. Expect
small differences between the skin and its collision proxies. Tune the
mass, collider sizes, axes, limits and collision layers for each rig.

## Contact response

Choose the following read-only settings when creating a body.

| RigidBody3D option | Default | Units and meaning |
|---|---|---|
| friction | 0 | Nonnegative Coulomb coefficient for sticking and sliding |
| restitution | 0 | Normal rebound ratio from 0 (inelastic) to 1 (elastic) |
| linear_damping | 0 | Linear velocity decay rate in inverse seconds |
| angular_damping | 0 | Angular momentum decay rate in inverse seconds |
| allow_sleep | True | Allow the body to rest with its connected contacts |

For fixed obstacles the moving body supplies both coefficients. For two
moving bodies the solver uses the geometric mean of their friction and
the greater restitution. Give both bodies positive friction to transmit
tangential impulses. A zero setting on either makes the pair frictionless.

The closing speed at the point of impact includes rotation. Rebound uses
this speed before the solver starts. Set the world's
`restitution_threshold` in m/s (default 0.5). At or below the threshold
the solver removes closing speed without rebound to limit chatter.
The solver projects the total tangential impulse onto a disk of radius
friction times the normal impulse. Surface friction can create rolling.
A rolling sphere can continue moving once slip reaches zero.

Damping acts even in free flight. The world applies each multiplier
`exp(-rate * fixed_dt)` once per fixed step, after forces. This gives
independent control of rolling distance and spin decay. The example
uses damping for a tabletop feel.

## Rest and stacking

The world iterates contact impulses (default `iterations=6`) and corrects
overlap separately from velocity. For persistent, slow contacts it can
reuse the previous tick's normal impulses. High-speed impacts and ticks
with multiple motion substeps skip this reuse. For tall stacks, increase
iterations or decrease fixed_dt to reduce residual compression.

Set the following keywords on PhysicsWorld3D to tune sleeping.

| Option | Default | Meaning |
|---|---|---|
| sleep_time | 0.5 | Quiet seconds, rounded up to whole fixed ticks, at least one |
| sleep_linear_threshold | 0.02 | Center speed in m/s |
| sleep_angular_threshold | 0.05 | Angular speed in radians/s |

All members of a touching group must allow sleep and stay below or at
both thresholds for the quiet interval. With gravity, a group also needs
a supporting static contact or a world joint. Static surfaces do not connect separate
stacks. A sleeping body has zero velocity, retains its pose and stays in
the collision index. Check `body.sleeping` or call `body.wake_up()` to
reactivate its whole group. Use `allow_sleep=False` to preserve deliberate
slow movement below the thresholds.

A nonzero impulse, force or torque, a pose, velocity or layer-mask
assignment, removal of a group member or an active impact wakes the group.
Changing gravity wakes all bodies. The next tick checks the shared index
for changes to static support and collider filters before applying gravity.
Sleep skips integration and contact solving, while keeping overlap queries
available. A quiet group can fall asleep again after waking.

## Collision optimization

`PhysicsWorld3D(optimize_collisions=True)` is the default. For each
moving sphere the world filters the spatial index, rejects excluded
and duplicate pairs, then computes penetration once per remaining
candidate. It orders contacts by collider registration before solving.
This keeps the same impulse order even when the grid returns a set.

The world remembers the collision index revision at the end of each
tick. An unchanged revision lets sleepers keep their recorded supports.
External edits to membership, position, enabled state, trigger state or
layer cause a fresh comparison before gravity. Moving bodies still test
for impacts against sleepers. Unrelated edits can cost an extra check
without waking resting groups. Edit the index between ticks and use the
public shape setters.

Set `optimize_collisions=False` at construction for the reference path.
It queries overlaps before computing penetration and checks every
sleeping body's support each tick. Read `world.optimize_collisions` to
inspect the choice. Both paths use the same solver, grid arithmetic,
sleep thresholds and adaptive substep limits.

Run `uv run playground benchmarks physics` from kivyfn-playground to
check the two paths together. Compare CPU time per fixed tick against
the time available to the physics system on your own hardware.

## Contact reports and limits

`world.contacts` contains PhysicsContact3D snapshots in detection order
for the last step or advance call. Each exposes collider, other, normal
(pointing away from other), point, depth, applied normal impulse
(`impulse`) and the world-space `friction_impulse` vector. The total
impulse on the first body is `normal * impulse + friction_impulse`.
Active resting pairs and repeat contacts across substeps are included.
Sleeping-only contacts and frames without ticks produce no reports.

The world subdivides fast motion based on predicted sphere travel,
capped at `max_substeps=16` per fixed tick. `last_substeps` reports the
last tick's count. This is discrete detection. Very fast or grazing
contacts may tunnel. Reduce fixed_dt or increase the cap where needed.
Use collision casts for exact sweeps against stationary obstacles.
Deep interpenetrations and dense stacks can take multiple ticks to
settle. Only spheres and rigid groups of spheres can move. A centered
column tests support and wake-up. Off-center spheres can roll off.
Moving boxes and freely rotating capsules remain open.
