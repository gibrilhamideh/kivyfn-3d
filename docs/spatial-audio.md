# Spatial audio

`SpatialAudio` mixes point sources into stereo on the CPU. The engine
opens no audio device on import or scene creation. You can play the mix
through Kivy's loaded SDL2 library or take the PCM blocks yourself.

## Play a sound in a scene

On the Kivy thread, after a window exists, create one mixer and open
its output. Use a short PCM WAV file that you have permission to use.

```python
from kivyfn.three import AudioClip, SpatialAudio
from kivyfn.three.math.vector import Vector3

audio = SpatialAudio(max_voices=24, sample_rate=48000, volume=0.7)
clip = AudioClip.from_wav("water.wav").resampled(audio.sample_rate)
source = Vector3(4, 0, -6)
if audio.open_output():
    stream = audio.play(clip, source, loop=True, max_distance=20)
else:
    print(audio.output_error)


def update(camera):
    audio.listen(camera)
    audio.pump()
```

Call `update` after moving the camera on each frame. For a moving source,
assign a new world position to `stream.position`. The mixer takes snapshots
of vectors. To use a listener independent of the camera, call
`audio.set_listener(position, forward, up)`. Supply a direction for
`forward` and a nonparallel up vector. The default listener faces
negative Z at the origin with positive Y up.

Play a one-shot with `audio.play(clip, source, volume=0.5)`. Omitting
the position centers a sound and bypasses distance attenuation. A voice
owns its playback cursor. Sharing a clip between voices is safe.
Set master and voice volumes independently in [0, 1].

- `audio.play()` returns an `AudioVoice` or `None` if the budget is full.
  The default limit is 32. A higher integer priority replaces the oldest
  voice among those with the lowest priority. Ties keep existing voices.
  The default priority is zero. Inspect `active_count`, `rejected` and
  `stolen` on the mixer.
- `voice.pause()` preserves the cursor and reserves the slot.
  `voice.resume()` resumes it. `voice.stop()` releases the slot. Read
  `voice.playing`, `voice.stopped` and `voice.cursor` to track its state.
  Cursor units are sample frames at the mixer rate, ahead of the device
  by the queued frames.
- `audio.pause()` freezes both the queue and the mixer. `audio.resume()`
  retains individually paused voices. `audio.stop_all()` clears voices
  and queued audio. Call `audio.close()` when leaving a scene. This
  releases its device and balances its SDL audio subsystem reference.

## Stereo and distance

Within `min_distance` the source has full gain. Between `min_distance`
and `max_distance` it fades with a cubic smoothstep to zero. The
defaults are 1 and 30 world units. Silent voices still advance. The
projection of the normalized source direction onto the listener's right
axis drives equal-power panning. A centered sound has equal left and
right energy. Gain changes ramp over five milliseconds.

This is a stereo approximation. Positions directly in front and behind
share the same pan. Height affects distance and lateral projection.
There is no HRTF or direct-path propagation delay.
The final summed signal is clamped to signed 16-bit range. Leave enough
headroom when many loud sources overlap.

## Optional occlusion and reverb

Both effects default to zero. The same processing runs in offline blocks
and queued playback. This example uses the existing collision world.
Choose layers for solid scenery and exclude the listener's own collider.

```python
audio = SpatialAudio(volume=0.7, reverb=0.55, reverb_decay=0.72)
stream = audio.play(clip, source, loop=True, reverb_send=0.4)


def update_audio(camera, world, player, scenery_mask, check_paths):
    audio.listen(camera)
    if check_paths:
        audio.update_occlusion(world, layer_mask=scenery_mask, ignore=player)
    audio.pump()
```

Open output once before pumping, or call `mix(frames)` instead of
`pump()` for offline playback. Keep these calls on the same thread.
Set `check_paths` after a camera cut and at a chosen interval, such as
every 100 ms. The mixer never queries the scene on its own.

- `update_occlusion(world)` returns the number of rays cast. It checks
  each playing point source in range with nonzero gain, trimming 0.01
  world units from each end. It skips triggers, excludes `ignore` and
  respects `layer_mask`. A solid hit sets the voice's `occlusion` to 1.
  A clear path sets it to 0. Exclude a source's own container by layer.
  Pass `None` as the world to clear all positional obstruction.
- For manual control set `voice.occlusion` in [0, 1]. This blends toward
  an 850 Hz low-pass signal with a low-frequency gain of 0.32. A new
  positional query replaces the manual value. Centered sounds, such as
  weather, keep their manual values. The filter retains history across
  blocks. Changes ramp over five milliseconds.
- Each voice contributes its filtered mono signal through `reverb_send`
  after voice volume and distance attenuation, before stereo panning.
  `audio.reverb` controls one shared stereo return. Both levels range
  from 0 to 1. Master volume applies to the direct sound and return.
  Silence the room with `audio.reverb = 0`. Its tail clears after a
  short fade. The delay buffers allocate on the first nonzero send.
- The room uses eight unequal delays with damped feedback. Set
  `reverb_decay` at construction to 0.1–5 seconds for the approximate
  time to decay by 60 dB at low frequencies. The default is 0.72 seconds.
  The first reflections arrive after about 15 ms. This is a shared
  algorithmic effect. It does not calculate reflections from mesh faces,
  path diffraction or transmission through different materials.
- A finished or stopped voice frees its slot immediately. Keep mixing
  while `audio.reverb_active` is true to capture the tail. Pausing the
  mixer freezes it. `stop_all()` and `close()` discard all effect state.

## Clips and output clocks

`AudioClip(samples, sample_rate=48000)` takes a nonempty normalized mono
array in [-1, 1]. The clip owns read-only float32 samples in memory.
`AudioClip.from_wav(path)` accepts little-endian integer PCM WAV files
with 8, 16, 24 or 32 bits per sample. Stereo channels are averaged.
Resampling uses linear interpolation. Preconvert frequently reused
clips to the mixer rate to avoid repeated conversion during playback.

Choose one clock per mixer.

- For playback, call `open_output(buffer_ms=60)` and then `pump()`
  frequently on the same thread. The queue starts paused until primed.
  The pump only replaces frames the device consumed. Smaller buffers
  respond faster, while a stalled application can exhaust the queue.
  Use `close_output()` to release just the device. If SDL2 symbols or
  a device are unavailable, opening returns false. A detected runtime
  failure also closes the output. Inspect `output_active` and
  `output_error` before explicitly retrying. No global SDL shutdown runs.
- For offline or application-managed output, call `mix(frames)` for
  a contiguous NumPy array of shape `(frames, 2)` and native int16
  samples. Each call advances playback. A paused mixer returns zeros
  without advancing. At 48 kHz and 60 updates per second, one update
  corresponds to 800 stereo frames. This path requires no sound device.

See the Wilderness showcase and `playground benchmarks audio` in
KivyFN Playground for integration and reproducible checks.
