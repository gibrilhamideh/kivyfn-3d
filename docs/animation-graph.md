# Skeletal animation graphs

An `AnimationGraph` holds reusable states and fade rules. Each
`AnimationPlayer` owns its playback position, transition and pose buffers.
Use the same graph for models with compatible skeletons and clip targets.
Configure the graph before binding. Its first successful binding freezes
the definitions.

## Play two clips

This example uses a loaded GLB blueprint called `asset` and its instantiated
`actor`. Replace the clip names with the ones in your asset.

```python
from kivyfn.three import AnimationGraph

clips = asset.animations.clips
model = actor.root.skinned_models()[0]
graph = AnimationGraph(initial="walk", default_fade=0.15)
graph.add_state("walk", clips["walk"], loop=True)
graph.add_state("run", clips["run"], loop=True, speed=1.1)
graph.add_transition("walk", "run", duration=0.25)
graph.add_transition("run", "walk", duration=0.2, curve="linear")
player = graph.bind(model)


def update(dt, running):
    player.play("run" if running else "walk")
    player.tick(dt)
```

Bind the model in its rest pose. Unanimated channels keep those values.
The default sampler resolves integer targets as glTF node IDs and strings
as exact bone names. It reads translation, rotation and scale channels
belonging to this skeleton. A clip with no matching skeletal channels
fails at bind time. Morph weights and independent node animations stay
with the existing animation controller.

Call `tick(dt)` once per update in seconds. The application owns the
clock. Avoid another writer on the same bones. A complete tick applies
one pose to the model and leaves the next skinning update to the renderer.

## Retarget a clip to another rest skeleton

Capture both skeletons in their rest poses. The two models in this
example use different names for the same joints.

```python
from kivyfn.three import AnimationGraph, AnimationRetargeter

mapping = {"Hips": "Pelvis", "LeftUpLeg": "LeftThigh"}
transfer = AnimationRetargeter(
    donor.skin.skeleton, model.skin.skeleton, mapping, translations={"Hips": 1}
)
walk = transfer.clip(clips["walk"])
graph = AnimationGraph("walk")
graph.add_state("walk", walk, loop=True)
player = graph.bind(model)
player.tick(1 / 60)
```

Omit the mapping for exact common names. An explicit map describes all
the source joints to convert. Names must be unique and the nearest
mapped ancestors must correspond. Static helper joints may intervene.
The output uses the target glTF node IDs. Reuse that clip across models
with the same rest pose and IDs. Conversion leaves both rigs and the
source clip untouched and adds no per-frame retargeting pass.

The converter expresses the rotation change in the target parent's
rest axes. Optional `alignment` is a quaternion from source to target
model space. Both skeletons need finite positive uniform rest scales.
Translation tracks are opt-in per source bone. Their displacements use
the parent axes, parent unit conversions and supplied positive factor.
Choose a factor for the desired stride length. The default leaves
bone lengths and root placement alone. Scale, morph and unmapped
tracks stay out of the converted clip. At least one track must survive.

Step, linear and imported glTF cubic tracks keep their timing. The
converted clip holds its last sample up to the original end time.
Check contact timing and foot IK when proportions differ. This method
does not infer joint roles or distribute motion along twist chains.

## Let inputs select the state

This example uses three authored clips. The gap between the two speed
thresholds keeps small changes near walking speed from reversing a fade.

```python
graph = AnimationGraph(initial="idle")
graph.add_parameter("speed", 0.0)
graph.add_parameter("grounded", True)
graph.add_trigger("wave")
graph.add_state("idle", clips["idle"], loop=True)
graph.add_state("walk", clips["walk"], loop=True)
graph.add_state("wave", clips["wave"], next_state="idle")
graph.add_transition("idle", "walk", condition=lambda p: p["speed"] > 0.2)
graph.add_transition("walk", "idle", condition=lambda p: p["speed"] < 0.1)
graph.add_transition(
    "idle",
    "wave",
    trigger="wave",
    condition=lambda p: p["grounded"],
    priority=1,
)
graph.add_transition("wave", "idle", duration=0.2)
player = graph.bind(model)


def update(dt, speed, grounded, wave_pressed):
    player.set_float("speed", speed)
    player.set_bool("grounded", grounded)
    if wave_pressed:
        player.set_trigger("wave")
    player.tick(dt)
```

The default sets the parameter type. Numbers become finite floats and
booleans stay booleans. `set_parameter(name, value)` also works for
both types. Misspelled names and mismatched types raise errors. Each
player owns its values and pending triggers. Conditions receive that
player's live, read-only `parameters` mapping. Keep callbacks free of
side effects. A missing key in a callback raises when the rule runs.

### Selection on each tick

1. A manual `play()` wins the next active tick, even when it repeats
   the current state. It uses the configured fade and bypasses the
   condition and trigger. Set `player.automatic = False` for continued
   manual control. Re-enable it to resume evaluation.
2. Otherwise, evaluate only the current state's outgoing rules before
   moving the clocks. Higher integer priority wins, with declaration
   order breaking ties. A rule needs its trigger (if specified) and a
   true condition (if specified). An edge with neither only configures
   the fade. Omitted durations use `default_fade`.
3. The first match wins. Only its trigger clears. Repeated signals
   coalesce until consumed or cancelled with `reset_trigger(name)`.
   Inspect a pending signal with `is_trigger_set(name)`. Pausing freezes
   selection. Resetting or stopping clears triggers and restores defaults.
4. If no rule wins, a completed one-shot can return via `next_state`.
   Its final pose and incoming fade finish before the next tick starts
   the return. That tick uses its full delta for the new state. A large
   delta never skips through several states. The return target must
   exist at bind time. Its fade can be configured without a condition.

At most one automatic change occurs per tick, including cuts. During
a fade the destination's rules can interrupt it. Automatic rules cannot
target their own state or the same state's unconditional return target.
Use one rule per ordered pair and combine tests inside the condition.

A finished one-shot without a return target holds its pose. Continue
calling `tick` to let new inputs release it even when `is_playing` is
false. For example, a landing trigger can end a jump after its clip
has finished. A scheduled automatic return keeps `is_playing` true.

## Blend continuously inside a state

Use a tree for motions that should vary with an input. A change of
speed updates the weights while keeping the same state and phase.
This example uses the two pilot clip names.

```python
from kivyfn.three import AnimationGraph, Blend1D, Blend2D

graph = AnimationGraph(initial="move")
graph.add_parameter("speed", 3.2)
graph.add_state("walk", clips["walk"], loop=True)
graph.add_state("run", clips["run"], loop=True)
gait = Blend1D("speed", [(3.2, "walk"), (6.4, "run")])
graph.add_state("move", gait, loop=True)
player = graph.bind(model)
player.set_float("speed", 4.8)
player.tick(1 / 60)
print(player.blend_weights)
```

At 4.8 m/s, each clip contributes 50%. A 1D tree sorts distinct
thresholds, interpolates between neighbors and clamps at the ends.
Only the selected clip is sampled at an exact threshold.

For two inputs use a character with matching directional clips. Here
the axis values are normalized inputs on the ground plane.

```python
graph = AnimationGraph(initial="move")
graph.add_parameter("strafe", 0.0)
graph.add_parameter("forward", 0.0)
points = [
    (0, 0, "idle"),
    (0, 1, "forward"),
    (0, -1, "back"),
    (-1, 0, "left"),
    (1, 0, "right"),
]
for _, _, name in points:
    graph.add_state(name, clips[name], loop=True)
plane = Blend2D("strafe", "forward", points)
graph.add_state("move", plane, loop=True)
player = graph.bind(model)
player.set_float("strafe", 0.25)
player.set_float("forward", 0.5)
player.tick(1 / 60)
```

The plane needs at least three unique, non-collinear points. It sorts
them by x then y and builds triangles once by extending the convex hull.
Each input uses the barycentric weights of one triangle. An input
outside the hull projects onto its nearest edge. Use comparable axis
scales, since that projection uses Euclidean distance. The example
mixes 25% idle, 25% right and 50% forward. Inspect `plane.weights(x, y)`
or `gait.weights(speed)` without binding a model.

### Tree playback

- Declare numeric parameters and source states before adding the tree.
  A source can be a clip or an earlier tree. Procedural states with
  unknown duration can still be used outside the tree. Custom samplers
  receive leaf names and local seconds.
- The tree has a cycle length in seconds, defaulting to `duration=1.0`.
  The active state's speed, loop flag and transitions control playback.
  Source states contribute only their poses. By default, at 25% phase
  each leaf samples 25% of its own clip, even when clip lengths differ.
  A sync group can adjust those sampling times to align contacts.
  Use `tick(dt, phase=stride_phase)` for a distance-driven loop.
- A player caches leaf weights until a numeric value changes. Shared
  leaves in a nested tree have their weights combined. Positive weights
  contribute in traversal order using successive proportional blends
  of local transforms and shortest-arc rotation interpolation.
- `player.blend_weights` returns the current tree's leaf names and
  weights before any state crossfade, or an empty tuple for a plain
  clip. A live fade evaluates both trees, so the sampling cost depends
  on the active leaves on each side. Snapshot fades sample just the
  destination after capturing the outgoing pose.

## Align contacts across looping clips

Use a sync group when corresponding events occur at different points
in a cycle. In this example, the left foot lands at 25% of the walk
and 28% of the run. Use the actual contact times from your clips.

```python
from kivyfn.three import AnimationGraph, Blend1D

graph = AnimationGraph(initial="move")
graph.add_parameter("speed", 3.2)
graph.add_state("walk", clips["walk"], loop=True)
graph.add_state("run", clips["run"], loop=True)
gait = Blend1D("speed", [(3.2, "walk"), (6.4, "run")])
graph.add_state("move", gait, loop=True)
stride = graph.add_sync_group(
    "stride",
    reference="walk",
    markers={
        "walk": {"left": 0.25, "right": 0.72},
        "run": {"left": 0.28, "right": 0.78},
    },
)
player = graph.bind(model)
player.set_float("speed", 4.8)
player.tick(0, phase=0.24)
player.tick(1 / 60, phase=0.25)
print(player.crossed_markers)  # ('left',)
print(stride.phase_for("run", player.phase))  # 0.28
```

Register each positive-duration looping clip state in at most one group
before binding. The returned `SyncGroup` copies its inputs. Each clip
needs the same labels in the same cyclic order at distinct normalized
positions in [0, 1). A clip can start anywhere in the sequence. With
one label the mapping is a constant offset. Empty marker dictionaries
share phase alone. A looping tree inherits the group if every leaf
belongs to it, including leaves inside nested trees. Other trees keep
their original timing.

The destination controls playback speed. `player.phase` is the position
on the reference cycle and `player.time` uses the active state's duration.
Sampling interpolates between matching markers, including across the
loop boundary. Custom samplers receive the mapped clip time in seconds.
Cuts and fades within a group carry phase and live sources follow the
destination. Changing group or using `restart=True` resets the clock.

Inspect `player.sync_group` and `player.current_marker` for the active
group and the label starting the current interval. Either can be
`None`. After each tick, read `player.crossed_markers` once for the
destination's labels in traversal order. A step excludes its start
and includes its end. Paused ticks report an empty tuple. Long timed
steps report each label at most once, even across several cycles.
When driving phase externally, the first position in a fresh group
sets the clock silently. Advance by less than one cycle per tick.
A lower fractional position means forward wrap.

## Transitions and timing

- `play(name)` requests a state. Repeating the current name keeps its
  clock, even for a completed one-shot. Use `restart=True` to replay it.
- Transitions are directional. An unlisted pair uses the graph defaults.
  `fade=` overrides the duration for one request. Zero cuts on the next tick.
- A live fade samples both states as their clocks advance. Set
  `source="snapshot"` on a transition to start from a single saved pose.
  Set `default_source="snapshot"` for the entire graph to opt into this
  behavior by default. Set `source="inertial"` to carry velocity too.
- An interruption or restart fades from the last blended pose before IK.
  Interruptions need no stack of outgoing clips. A tick evaluates at most
  two top-level states. Each tree can sample multiple leaves.
- The default weight is smoothstep. The `linear` curve uses elapsed fade
  fraction directly. The player blends local transforms with
  `SkeletonPose.blend`, including shortest-arc rotation interpolation.
- `tick(dt, phase=phase)` lets an external clock drive all looping clips
  in the blend. The fractional part of the supplied phase sets each clip's
  normalized position. Non-looping clips, procedural sources and the fade
  clock keep using seconds. Without the override, independent states
  advance at their own speed and synchronized states share a clock.
- A non-looping clip reaches its last pose. If it ends during a fade, the
  fade still completes. `pause()` and `resume()` preserve both clocks.
  `reset()` starts the initial state. `stop()` resets playback and leaves
  the model as drawn until the next `play()` or `reset()`.

Inspect `state`, `previous_state`, `time`, `duration`, `phase`, `is_playing`,
`paused`, `finished`, `is_transitioning` and `transition_weight`. During a
fade, `state` names the destination. The previous name clears at completion.

### Carry motion through a transition

Inertialization keeps a moving joint from freezing when the outgoing
clip stops. Here a walking character can go to idle and start walking
again before the first fade ends.

```python
from kivyfn.three import AnimationGraph

graph = AnimationGraph("walk", default_fade=0.15, default_source="inertial")
graph.add_state("walk", clips["walk"], loop=True)
graph.add_state("idle", clips["idle"], loop=True)
player = graph.bind(model)
player.tick(1 / 60)
player.tick(1 / 60)
player.play("idle")
player.tick(1 / 60)
player.play("walk")
player.tick(1 / 60)
```

To enable one edge on a live graph, use
`graph.add_transition("walk", "idle", source="inertial")` before binding.
Inertial edges require the default smoothstep curve. Use a zero fade for
a cut. Graphs with only live and snapshot transitions keep their original
pose storage.

An opted-in player keeps one extra local pose. On entry it estimates
translation, rotation and scale velocities from the last two pre-IK
outputs, including an interrupted blend. It samples only the destination
during the fade. The remaining pose difference and the carried velocity
decay smoothly. Rotation uses the shortest quaternion delta in the
parent frame. The correction cannot flip the predicted scale's sign.
The final pose comes directly from the destination.

Prediction lasts at most the fade duration, 200 ms or 20 previous frame
intervals, whichever is shortest. A missing sample, a previous step
under one microsecond or over 200 ms gives a snapshot fade. Supply the
elapsed seconds between samples even with an external phase clock.
Reset after a teleport or a discontinuous seek to clear motion history.
Pausing preserves a fade. An instant cut clears the history.

Set `player.inertialization_enabled = False` for a per-player comparison.
The current fade finishes normally. Subsequent inertial edges use a
snapshot until re-enabled. State selection, gait weights, marker timing
and motion of the character controller remain independent of this switch.

## Procedural poses and foot IK

Pass `sample=callback` to `graph.bind(model, sample=callback)` to supply
the player's raw poses for all states. The callback takes a state name
and local time in seconds and returns a compatible `SkeletonPose`.
Use separate buffers for concurrently sampled states. A state with
`clip=None` requires this callback and has no intrinsic duration. Its
clock advances until the application requests a different state.

For IK, call `raw = player.tick(dt, apply=False)`. The result is a borrowed,
read-only pose, or `None` before a stopped player has produced one. Copy
it into a reusable working pose with `work.blend(raw, raw, 1)`, apply
corrections there, then call `work.apply(model)` once. This keeps corrected
foot positions out of later transitions. See [skeleton poses](skeleton-pose.md).
