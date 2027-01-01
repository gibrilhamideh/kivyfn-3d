# Mixing bone poses

For reusable playback states and interruptible crossfades, see
[animation graphs](animation-graph.md).

Use `SkeletonPose` to mix skeletal animation, scripted poses and procedural
motion. A pose captures each bone's current translation, rotation and scale
relative to its parent. Capture after sampling a clip to save its result.
Each snapshot owns its values, so editing one leaves the rig unchanged.

```python
from kivyfn.three import SkeletonPose
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.vector import Vector3

skeleton = actor.skin.skeleton
rest = SkeletonPose(skeleton)
look = SkeletonPose(skeleton)
result = SkeletonPose(skeleton)
head = skeleton.bone_names.index("Head")
turn = Quaternion.from_axis_angle(Vector3(0, 1, 0), 30)
look[head].rotation = rest[head].rotation * turn


def update_look(weight):
    result.blend(rest, look, weight)
    result.apply(actor)
```

Pass a `SkinnedModel3D` as `actor`. Indices refer to the skeleton's bone
order. A skin may list its joints in a different order. Independent actors
can share a pose if bone names and parent indices match and their bind poses
are compatible. For different rest poses, see
[retargeting](animation-graph.md#retarget-a-clip-to-another-rest-skeleton).

- Supply a weight in [0, 1]. Zero selects the first pose and one selects
  the second. Translations and scales interpolate linearly. Rotations use
  shortest-arc spherical interpolation between normalized quaternions.
- The output may also be an input. Keep independent endpoints for an
  absolute crossfade so successive frames always start from the same poses.
- Apply procedural corrections such as planted feet to the blended pose
  before calling `apply`. This writes all local bone matrices and marks the
  model dirty once. The next scene flush updates skinning and shadows.
- The application controls update order. If an animation action writes to
  the same bones after `apply`, its later writes take precedence.

## Layer upper-body motion

Bind two players to the same character at rest. Advance each clock
independently, combine local poses, then submit once. Here the second
player supplies a gesture from the spine down its descendant branches.
The head and its children retain their base local transforms.

```python
from kivyfn.three import AnimationGraph, BoneMask, SkeletonPose

skeleton = actor.skin.skeleton
mask = BoneMask(skeleton, {"Spine": 1, "Head": 0})
result = SkeletonPose(skeleton)
movement = AnimationGraph("walk")
movement.add_state("walk", clips["walk"], loop=True)
action = AnimationGraph("gesture")
action.add_state("gesture", clips["gesture"])
body = movement.bind(actor)
arms = action.bind(actor)


def update(dt, strength):
    base = body.tick(dt, apply=False)
    gesture = arms.tick(dt, apply=False)
    result.layer(base, gesture, mask, weight=strength)
    result.apply(actor)
```

Use exact unique bone names. Unspecified roots start at zero. Children
inherit the nearest explicit weight unless `descendants=False`. Weights
range from zero to one and multiply the layer strength. A zero mask
preserves local transforms. Children still follow a rotating parent.

For additive motion, pass `reference=rest` where `rest` is the matching
reference pose for the gesture. Translation and scale differences add
linearly. The shortest rotation from reference to overlay is applied
in the joint parent's axes. A neutral overlay leaves the base unchanged.
The caller controls fade strength and must keep scales appropriate for
the rig. Stack more layers with `result.layer(result, next_pose, mask)`.
Keep player outputs read-only. Layouts must match in names and parents.

## Bind a humanoid's legs

Resolve joint roles once per skeleton when loading a character. The
immutable indices address `SkeletonPose` in flat bone order, independent
of glTF node numbers and skin palette order.

```python
from kivyfn.three import HumanoidJointMap

joints = {
    "left_thigh": "upper.L",
    "left_shin": "lower.L",
    "left_foot": "ankle.L",
    "right_thigh": "upper.R",
    "right_shin": "lower.R",
    "right_foot": "ankle.R",
}
layout = HumanoidJointMap.resolve(actor.skin.skeleton, joints)
if layout is not None:
    thigh_index, shin_index, foot_index = layout.left_leg
```

`left_leg` and `right_leg` each contain a thigh, shin and foot in order.
Both legs must have direct links and share one pelvis. The resolver infers
the pelvis from the parents of the thighs. Supply the optional `pelvis`
role to require a particular bone. `pelvis_path` includes every index
from the skeleton root through `layout.pelvis`.

Applications can pass `aliases=` with a tuple of alternative names per leg
role. Only omitted roles use these defaults. Aliases ignore case and
the namespace before the last colon. Explicit names must match exactly,
including any namespace. Missing, ambiguous, reused or disconnected
bindings return `None`. Keep ordinary animation running in that case.
Scale, bind pose and terrain contact remain solver checks.

## Place a foot or hand with two-bone IK

Use `TwoBoneIK` on the blended pose before submitting it. The solver takes
five points in one coordinate system. For a leg these are the hip, knee,
ankle, ankle target and an optional point in front of the knee. Choose a
hint that stays clear of the line from the hip to the target.

This example uses three consecutive joints in the hierarchy. `hip_position`
and `parent_rotation` are the sampled hip position and the world rotation of
its parent. The example assumes unit scale. For uniform scaling, multiply
each translation by its accumulated parent scale before rotating it.

```python
from kivyfn.three import TwoBoneIK

hip, knee, ankle = pose[thigh_index], pose[shin_index], pose[foot_index]
thigh = parent_rotation * hip.rotation
shin = thigh * knee.rotation
knee_position = hip_position + thigh.rotate_vector(knee.translation)
ankle_position = knee_position + shin.rotate_vector(ankle.translation)
upper, lower = TwoBoneIK.solve(
    hip_position, knee_position, ankle_position, ankle_target, knee_hint
)
TwoBoneIK.apply(upper, lower, parent_rotation, hip, knee, ankle)
pose.apply(actor)
```

Each returned quaternion left-multiplies its bone's original world
rotation. `TwoBoneIK.apply` converts those deltas into local rotations.
Passing the ankle keeps its original world orientation. To tilt the sole
on a slope, also pass `tip_delta` as a world rotation adjustment. Omitting
the ankle lets it follow the shin. Apply all limb corrections before the
single `pose.apply(actor)` call. Sample a fresh pose on the next frame.

The solver clamps targets to the reachable distance without stretching
either bone. A missing or collinear hint uses the sampled bend plane when
possible. A straight chain has no bend plane, so supply a hint for reliable
knee direction across frames. Zero-length bones and nonfinite points raise
`ValueError`. Use rigid or positive uniformly scaled chains. Nonuniform
scale, reflection and shear require a different conversion to local space.
