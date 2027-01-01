# Navigation on a height field

Use one `NavigationGrid` per terrain and agent size. Share it between
queries. Each `NavigationAgent` keeps its own progress along a path.

```python
import numpy as np
from kivyfn.three import (
    BoxCollider,
    CollisionWorld3D,
    NavigationAgent,
    NavigationGrid,
    Terrain3D,
)
from kivyfn.three.math.vector import Vector3

ground = Terrain3D(np.zeros((33, 33)), cell_size=0.5)
world = CollisionWorld3D()
wall = BoxCollider(Vector3(8, 1, 8), Vector3(1, 2, 6))
world.add(wall)
grid = NavigationGrid(ground, world.colliders, radius=0.34, height=1.8)

start = Vector3(2, 0, 8)
goal = Vector3(14, 0, 8)
path = grid.find_path(start, goal)
if path is None:
    raise RuntimeError("No safe route to the requested destination.")

walker = NavigationAgent(path, speed=3.2)
while not walker.arrived:
    feet = walker.advance(1 / 60)
    forward = walker.direction

assert feet == goal
assert grid.find_path(start, wall.center) is None
```

In an interactive scene, call `advance(dt)` once per simulation update and
use the returned world position and horizontal direction to place the
actor. Use the change in `distance` to drive stride animation. The follower
does not move a scene node or a physics body on its own.

## Grid and clearance

- Ground is Y-up. Each square between four terrain samples is one cell.
  A flat height field works for planar scenes. Each triangle must meet
  `slope_limit` in degrees, default 45, valid from 0 inclusive to 90
  exclusive. Radius defaults to 0.3 and height to 1.8 in world units.
- The grid treats the agent as an upright cylinder. A whole cell must
  fit inside the terrain margin and clear the enabled, solid boxes,
  spheres and upright capsules supplied to the constructor. The vertical
  test uses the full range of ground heights in that cell. Triggers,
  disabled shapes and terrain colliders are ignored. Conservative cells
  may close narrow passages. Use a finer terrain for more precision.
- `world.colliders` returns a tuple of the registered collider references.
  Filter out the moving actors and any irrelevant layers before baking.
  The grid snapshots walkability. Build a new grid after geometry or
  collider changes and query again from each actor's current position.
  Existing paths do not change automatically.

## Queries and playback

- `is_walkable(point)` checks a single cell. `can_travel(a, b)` tests a
  straight line. Both use XZ. A diagonal crossing requires both side
  cells to be open. `walkable_count` includes disconnected areas.
- `find_path(start, goal)` projects the exact endpoints onto the terrain.
  It returns `None` for blocked, outside or disconnected endpoints. An
  actor can keep its current route if a new request fails.
- The search uses eight-way A* with horizontal distance costs and an
  octile heuristic. Visible endpoints take a direct shortcut. Smoothing
  removes intermediate points using the same traversal rules. Pass
  `smooth=False` to keep every intermediate cell center. Inspect
  `last_expanded` for the last query's search effort.
- A `NavigationPath` snapshots its points. `sample(distance)` clamps to
  the endpoints and follows the terrain between turns. You can also
  construct `NavigationPath(points)` directly for linear interpolation
  of Y, or pass `terrain=ground` for projection. Vertical-only segments
  are unsupported. `length` and `distance` measure XZ travel.
- Agent speed uses world units per second. A speed of zero holds the
  current position. A large time step can cross multiple turns and stops
  at the end. Call `walker.set_path(path.reversed())` for a return trip.
  A single-point route starts in the arrived state.

This API handles one ground surface. Dynamic avoidance, multiple floors,
jump links and crowd separation require separate logic. The grid uses
the existing NumPy dependency and requires no rendering backend.
