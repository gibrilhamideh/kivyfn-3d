# Cinematic camera tracks and timed events

A `CameraTrack` stores a sequence of world-space perspective shots.
`SequencePlayer` runs timed events on an explicit clock. The existing
`kivyfn.three.timeline.Timeline` tween and loop API remains available.

```python
from kivyfn.three import (
    Camera,
    CameraKeyframe,
    CameraTrack,
    SequencePlayer,
    TimelineEvent,
)
from kivyfn.three.math.vector import Vector3

camera = Camera()
saved = CameraKeyframe(0, camera.position, camera.target, camera.fov)
focus = Vector3(0, 1, 0)
track = CameraTrack(
    [
        CameraKeyframe(0, Vector3(0, 2, 8), focus, 60),
        CameraKeyframe(2, Vector3(0, 1, 4), focus, 45),
        CameraKeyframe(3, Vector3(4, 2, 0), focus, 55, "cut"),
        CameraKeyframe(5, Vector3(8, 3, 0), focus, 60, "linear"),
    ]
)
player = SequencePlayer(
    track.duration,
    [
        TimelineEvent(0, "intro"),
        TimelineEvent(3, "side view"),
        TimelineEvent(track.duration, "restore", required=True),
    ],
)


def update(dt, skip=False):
    cues = player.skip() if skip else player.advance(dt)
    for cue in cues:
        if cue.name == "restore":
            saved.apply(camera)
        else:
            print(cue.name)
    if not player.finished:
        track.sample(player.time).apply(camera)


update(0)
update(3.5)
update(0, skip=True)
assert player.finished and camera.position == saved.position
```

Call `update` once each simulation step with elapsed seconds. Pause by
withholding updates. To replay, call `player.reset()` and `update(0)`.
The example holds the last pose before the cut until the three-second key.
The application owns input capture and release. Route interruptions and
scene teardown through the same cleanup as completion.

## Sampling

- Begin at time zero with at least two strictly increasing keys. Camera
  positions and targets are copied into the track. Returned samples may be
  edited independently. Samples outside the track clamp to its endpoints.
- The destination key chooses the incoming transition. The default
  `smoothstep` eases both ends. `linear` maintains uniform progress.
  `cut` holds the preceding pose until the exact destination time.
- Position, distance to target and field of view in degrees are interpolated.
  Orientation uses pitch and the shortest yaw arc. Use a Y-up perspective
  camera. Vertical sight lines, roll, collision avoidance and automatic
  subject tracking are outside this API. Applying a sample leaves the
  clipping planes, projection mode and up vector unchanged.

## Timing and skipping

The first advance includes time-zero events. A large step returns all crossed
events in time order, preserving insertion order for ties. The returned tuple
is consumed once. Sampling a camera never fires an event. A skip returns only
outstanding events marked `required=True`, including a required final cue.
Repeated skips and updates after completion return no events. Use required
cues for persistent state changes and ordinary cues for transient effects.
The application handles the returned events in both cases.
