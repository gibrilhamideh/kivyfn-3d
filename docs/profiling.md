# Profiling a scene

Use one FrameProfiler per update thread. No scene is instrumented by
default. The profiler retains the last capacity completed frames. It
uses thread CPU time where available and otherwise process CPU time.
The report names the clock. Neither clock measures time waiting for a
display refresh.

```python
from kivyfn.three import FrameProfiler

with FrameProfiler(capacity=300) as profiler:
    profiler.watch(actor, "update", "animation")
    for _ in range(300):
        profiler.begin_frame()
        with profiler.scope("simulation"):
            actor.update(1 / 60)
        profiler.end_frame()
    report = profiler.summary()
```

The example assumes an application-owned actor with an update(dt)
method. For event loops, use begin_frame and end_frame from callbacks
and close the profiler at teardown. Closing discards an unfinished frame
and restores instance methods. Summaries remain available after close.

CPU timings are inclusive. Do not add nested sections together. Repeated
calls with the same label are summed within a frame. A frame without that
label contributes zero. Check calls and active_frames before interpreting
means, medians, p95 and maxima. Use distinct labels for nested operations.

Watch only synchronous Python methods on writable instances. Existing
bound method references, such as a callback already stored by Clock,
bypass the wrapper. Instrument a method it calls instead. Do not stack
profilers on the same method. Prefer scope for local work. Keep scopes
inside one frame and close hooks before discarding scene objects.

## GPU timestamp sampling

Create GpuTimer(capacity=300) on the graphics thread with a current SDL2
desktop OpenGL 3.3 or newer context. Call begin() immediately before
submitting a draw and end() after the draw. Use summary() for completed
intervals. Call close() before destroying the context. Create a fresh
timer after a context change.

Eight timestamp pairs are recycled. The timer checks availability before
reading results and skips a sample if all pairs are in flight. Pending
results are never forced to finish. Samples are GPU command timestamps,
which can include idle gaps between commands. A software GL driver may
also report timestamps. These do not represent physical GPU measurements.
A missing backend, unsupported context or missing function produces
supported=false, a reason and no fabricated duration. The OpenGL ES path
uses CPU profiling only. Negative intervals are excluded and counted.

Both profilers add overhead while active. For throughput comparisons,
disable profiling and replay the identical workload.
