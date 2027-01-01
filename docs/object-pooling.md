# Object pooling

Use ObjectPool for transient objects that have one exclusive user at
a time. AssetManager handles sharing a single resource among concurrent
users. The two can be combined when pooled instances share an asset.

```python
from kivyfn.three import ObjectPool, ParticleEffect, ParticleEmitter3D

effect = ParticleEffect(rate=0, lifetime=0.25)


def build():
    return ParticleEmitter3D(effect, max_particles=128, seed=713)


def reset(emitter):
    emitter.stop()
    emitter.clear(reset_seed=True)


with ObjectPool(build, capacity=8, reset=reset) as pool:
    pool.prewarm(4)
    emitter = pool.try_acquire()
    if emitter is not None:
        try:
            emitter.emit(24)
            emitter.tick(1 / 60)
            snapshot = emitter.render_data().copy()
        finally:
            pool.release(emitter)
```

Capacity includes active and idle members. Prewarming grows to the
requested total. A partial prewarm remains usable if creation fails.
Acquire raises RuntimeError when full. Use try_acquire for effects you
can skip. Both propagate factory exceptions. Counters report created,
reused (including draws from prewarmed stock), peak_active, active_count
and idle_count.

Use one owning thread. A factory must create independent objects. For a
scene effect, hold the object until the effect finishes and detach it
before returning it. The reset function owns all state you mutate, such
as transforms, timers, callbacks, tags and playback. A failed reset
discards the object and calls the optional dispose handler. Never call
back into the same pool during factory, reset or disposal.

Release exactly once. A foreign or already idle object raises ValueError.
Objects are returned directly. A stale alias cannot be distinguished
after another user checks out the same object. Drop all references and
borrowed buffers on return. Do not dispose shared textures on reset.

Clear disposes the idle stock. Close also prevents future checkouts and
disposes live objects when returned. Closing the pool does not reclaim
objects you never return. Reset runs on normal returns only. A disposal
handler must accept both idle and active state.
