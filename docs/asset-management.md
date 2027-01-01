# Asset ownership

Use one AssetManager per graphics context on its owning thread. A lease
keeps a resource alive. Closing a lease twice is safe. Remove scene nodes
using a resource before closing the final lease. There is no global cache
and no background GL thread.

```python
from kivyfn.three import AssetManager

assets = AssetManager(idle_limit=2)
model = assets.load_glb("traveler.glb")
player = model.value.instantiate()
other = model.share()
patrol = other.value.instantiate()

# After removing the two actors from their scenes
other.close()
model.close()
assets.close()
```

Embedded GLBs share parsed blueprints and textures. Instances have their
own poses. Keys include the resolved path, file metadata and import flags.
Reacquire after a file change. Use clear() if metadata did not change.
Live instances keep their original generation. Textures use the existing
Kivy context reload support. A failed load leaves the key free for retry.

For custom assets use `lease = assets.acquire(key, load, dispose=release)`.
The loader takes no arguments. The releaser receives the loaded object.
Use distinct keys for different resource types, settings or revisions.
On a hit the existing loader result and release policy apply. Custom GPU
assets remain responsible for their own context reload handling.

The default idle limit is zero. A positive limit retains that many unused
entries and evicts the least recently used first. Live entries never count
against this limit. Use unload(key) for a custom key, clear() for all keys
or close() for final shutdown. These retire live entries until their last
lease closes. cached_count counts current keys and references counts live
leases including those from retired entries. Close every lease explicitly
or use a with block. Release callbacks should avoid mutating this manager.
