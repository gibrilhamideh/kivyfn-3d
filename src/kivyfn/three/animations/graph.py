"""Shared skeletal animation graphs and independent playback controls."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Literal

from ..skinning.pose import SkeletonPose
from ..skinning.skinned_model import SkinnedModel3D
from .blend import Blend1D, Blend2D, Weights, _number
from .clip import AnimationClip
from .inertia import PoseHistory, carry_velocity
from .sync import SyncGroup

Curve = Literal["linear", "smoothstep"]
Source = Literal["live", "snapshot", "inertial"]
PoseSampler = Callable[[str, float], SkeletonPose]
Condition = Callable[[Mapping[str, float | bool]], bool]


def _seconds(value: float) -> float:
    if not isfinite(value) or value < 0:
        raise ValueError("Expected finite, nonnegative seconds.")
    return value


@dataclass(frozen=True, slots=True)
class AnimationState:
    """A clip, blend tree or procedural source supplied at bind time."""

    name: str
    clip: AnimationClip | Blend1D | Blend2D | None
    loop: bool = False
    speed: float = 1.0
    next_state: str | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("A state needs a nonempty name.")
        if not isfinite(self.speed) or self.speed <= 0:
            raise ValueError("State speed must be finite and positive.")
        if self.clip is not None:
            _seconds(self.clip.duration)
        if self.next_state is not None:
            if self.loop or self.clip is None:
                raise ValueError("Only a one-shot clip can have a next state.")
            if self.next_state == self.name:
                raise ValueError("Use loop=True to repeat a clip.")

    @property
    def duration(self) -> float | None:
        return None if self.clip is None else self.clip.duration


@dataclass(frozen=True, slots=True)
class _Transition:
    duration: float
    curve: Curve
    source: Source

    def __post_init__(self):
        _seconds(self.duration)
        if self.curve not in ("linear", "smoothstep"):
            raise ValueError(f"Unknown blend curve {self.curve!r}.")
        if self.source not in ("live", "snapshot", "inertial"):
            raise ValueError(f"Unknown blend source {self.source!r}.")
        if self.source == "inertial" and self.curve != "smoothstep":
            raise ValueError("Inertial transitions require smoothstep.")


@dataclass(frozen=True, slots=True)
class _Rule:
    end: str
    condition: Condition | None
    trigger: str | None
    priority: int


class AnimationGraph:
    """Define once, then bind independent players to compatible models."""

    def __init__(
        self,
        initial: str,
        default_fade: float = 0.15,
        *,
        default_source: Source = "live",
    ):
        self._initial = initial
        self._default = _Transition(default_fade, "smoothstep", default_source)
        self._states: dict[str, AnimationState] = {}
        self._edges: dict[tuple[str, str], _Transition] = {}
        self._defaults: dict[str, float | bool] = {}
        self._triggers: set[str] = set()
        self._outgoing: dict[str, list[_Rule]] = {}
        self._trees: dict[str, Blend1D | Blend2D] = {}
        self._sync: dict[str, SyncGroup] = {}
        self._bound = False

    @property
    def initial(self) -> str:
        return self._initial

    def _require_editable(self):
        if self._bound:
            raise RuntimeError("Animation graph already bound to a player.")

    def require(self, name: str) -> AnimationState:
        try:
            return self._states[name]
        except KeyError:
            raise ValueError(f"Unknown animation state {name!r}.") from None

    def _check_new_parameter(self, name: str) -> None:
        self._require_editable()
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A parameter needs a nonempty name.")
        if name in self._defaults or name in self._triggers:
            raise ValueError(f"Duplicate animation parameter {name!r}.")

    def add_parameter(self, name: str, default: float | bool) -> None:
        """Declare a boolean or a finite numeric value for each player."""
        self._check_new_parameter(name)
        value = default if isinstance(default, bool) else _number(default)
        self._defaults[name] = value

    def add_trigger(self, name: str) -> None:
        """Declare a one-shot signal, initially clear on every player."""
        self._check_new_parameter(name)
        self._triggers.add(name)

    def _require_trigger(self, name: str) -> None:
        if name not in self._triggers:
            raise ValueError(f"Unknown animation trigger {name!r}.")

    def add_state(
        self,
        name: str,
        clip: AnimationClip | Blend1D | Blend2D | None,
        *,
        loop: bool = False,
        speed: float = 1.0,
        next_state: str | None = None,
    ) -> AnimationState:
        self._require_editable()
        state = AnimationState(name, clip, loop, speed, next_state)
        if name in self._states:
            raise ValueError(f"Duplicate animation state {name!r}.")
        if isinstance(clip, (Blend1D, Blend2D)):
            axes = (
                (clip.parameter,)
                if isinstance(clip, Blend1D)
                else (clip.x, clip.y)
            )
            for axis in axes:
                if not isinstance(self._defaults.get(axis), float):
                    raise ValueError(f"Expected a numeric parameter {axis!r}.")
            # Requiring existing sources also rules out cycles.
            for point in clip.samples:
                source = self.require(point[-1])
                if source.duration is None:
                    raise ValueError("Blend sources need a clip duration.")
            self._trees[name] = clip
        self._states[name] = state
        return state

    def add_sync_group(
        self,
        name: str,
        *,
        reference: str,
        markers: Mapping[str, Mapping[str, float]],
    ) -> SyncGroup:
        """Synchronize looping clips by normalized position or markers."""
        self._require_editable()
        if any(group.name == name for group in self._sync.values()):
            raise ValueError(f"Duplicate sync group {name!r}.")
        group = SyncGroup(name, reference, markers)
        for member in group.markers:
            state = self.require(member)
            if member in self._sync:
                raise ValueError(f"State {member!r} already synchronized.")
            if member in self._trees or not state.loop or not state.duration:
                raise ValueError("Sync members need positive looping clips.")
        for member in group.markers:
            self._sync[member] = group
        return group

    def _sync_trees(self) -> None:
        # Children precede their parents. Only a complete group can drive
        # a tree, so changing weights never changes its reference clock.
        resolved = self._sync.copy()
        for name, tree in self._trees.items():
            group = resolved.get(tree.samples[0][-1])
            if group is None:
                continue
            if all(resolved.get(p[-1]) is group for p in tree.samples):
                # Only the active state's loop flag controls playback.
                resolved[name] = group
                if self._states[name].loop:
                    self._sync[name] = group

    def add_transition(
        self,
        start: str,
        end: str,
        *,
        duration: float | None = None,
        curve: Curve = "smoothstep",
        source: Source | None = None,
        condition: Condition | None = None,
        trigger: str | None = None,
        priority: int = 0,
    ) -> None:
        """A condition or trigger enables automatic selection of this edge."""
        self._require_editable()
        state = self.require(start)
        self.require(end)
        if (start, end) in self._edges:
            raise ValueError(f"Duplicate transition {start!r} to {end!r}.")
        if duration is None:
            duration = self._default.duration
        if source is None:
            source = self._default.source
        edge = _Transition(duration, curve, source)
        if type(priority) is not int:
            raise TypeError("Transition priority must be an integer.")
        if condition is not None or trigger is not None:
            if start == end:
                raise ValueError("An automatic rule cannot target itself.")
            if state.next_state == end:
                raise ValueError("The completion target is unconditional.")
            if condition is not None and not callable(condition):
                raise TypeError("Transition condition must be callable.")
            if trigger is not None:
                self._require_trigger(trigger)
            rules = self._outgoing.setdefault(start, [])
            rules.append(_Rule(end, condition, trigger, priority))
            rules.sort(key=lambda rule: rule.priority, reverse=True)
        self._edges[start, end] = edge

    def bind(
        self, model: SkinnedModel3D, *, sample: PoseSampler | None = None
    ) -> AnimationPlayer:
        """Bind at rest. A custom sampler receives name and seconds."""
        return AnimationPlayer(self, model, sample=sample)


class _ClipSampler:
    """Resolve targets once and preserve each clip's unanimated channels."""

    def __init__(self, graph, skeleton):
        self.tracks = {}
        for name, state in graph._states.items():
            if name in graph._trees:
                continue
            clip = state.clip
            if clip is None:
                raise ValueError(f"State {name!r} requires a custom sampler.")
            pose = SkeletonPose(skeleton)
            channels = []
            for channel in clip.channels:
                if channel.path not in ("translation", "rotation", "scale"):
                    continue
                target = channel.target
                if isinstance(target, str):
                    names = skeleton.bone_names
                    if names.count(target) > 1:
                        raise ValueError(f"Ambiguous bone name {target!r}.")
                    index = names.index(target) if target in names else None
                else:
                    index = skeleton.index_of_bone(target)
                if index is not None:
                    channels.append(
                        (pose[index], channel.path, channel.sampler)
                    )
            if not channels:
                raise ValueError(f"No skeletal channels for state {name!r}.")
            self.tracks[name] = pose, channels

    def __call__(self, name, time):
        pose, channels = self.tracks[name]
        for bone, path, sampler in channels:
            setattr(bone, path, sampler.sample(time))
        return pose


class _TreeSampler:
    """Cache the active leaves until a numeric input changes."""

    def __init__(self, graph, values, sample, skeleton):
        self.trees = graph._trees
        self.sync = graph._sync
        self.states = graph._states
        self.values = values
        self.sample = sample
        self.cache: dict[str, Weights] = {}
        self.pose = SkeletonPose(skeleton)

    def weights(self, name):
        if name in self.cache:
            return self.cache[name]
        tree = self.trees[name]
        if isinstance(tree, Blend1D):
            weights = tree.weights(self.values[tree.parameter])
        else:
            weights = tree.weights(self.values[tree.x], self.values[tree.y])
        # A leaf shared across nested branches needs only one sample.
        leaves = {}
        for child, weight in weights:
            if child in self.trees:
                for leaf, part in self.weights(child):
                    leaves[leaf] = leaves.get(leaf, 0.0) + part * weight
            else:
                leaves[child] = leaves.get(child, 0.0) + weight
        result = tuple(leaves.items())
        self.cache[name] = result
        return result

    def __call__(self, name, time):
        if name not in self.trees:
            return self.sample(name, time)
        phase = time / self.trees[name].duration
        group = self.sync.get(name)
        total = 0.0
        for leaf, weight in self.weights(name):
            position = group._map(leaf, phase) if group else phase
            local = position * self.states[leaf].duration
            pose = self.sample(leaf, local)
            if total == 0:
                result = pose
            else:
                self.pose.blend(result, pose, weight / (total + weight))
                result = self.pose
            total += weight
        return result


class AnimationPlayer:
    """Own one model's clocks and pose buffers. The caller drives tick()."""

    def __init__(
        self,
        graph: AnimationGraph,
        model: SkinnedModel3D,
        *,
        sample: PoseSampler | None = None,
    ):
        self.graph = graph
        self.model = model
        if not graph._bound:
            for state in graph._states.values():
                if state.next_state is not None:
                    graph.require(state.next_state)
        self.automatic = True
        self._values: dict[str, float | bool] = {}
        self._parameters = MappingProxyType(self._values)
        self._armed: set[str] = set()
        skeleton = model.skin.skeleton
        if sample is None:
            sample = _ClipSampler(graph, skeleton)
        if not graph._bound and graph._sync:
            graph._sync_trees()
        self._tree = None
        if graph._trees:
            self._tree = _TreeSampler(graph, self._values, sample, skeleton)
        self._sample = self._tree or sample
        self._snapshot = SkeletonPose(skeleton)
        self._mix = SkeletonPose(skeleton)
        self._history = None
        if graph._default.source == "inertial" or any(
            edge.source == "inertial" for edge in graph._edges.values()
        ):
            self._history = PoseHistory(skeleton)
        self.inertialization_enabled = self._history is not None
        self.reset()
        graph._bound = True

    @property
    def parameters(self) -> Mapping[str, float | bool]:
        """Live, read-only values shared with this player's conditions."""
        return self._parameters

    @property
    def blend_weights(self) -> Weights:
        """Current tree inputs as (leaf name, weight) pairs, before fading."""
        if self._tree and self.state in self.graph._trees:
            return self._tree.weights(self.state)
        return ()

    def _require_parameter(self, name: str, kind: type) -> None:
        if name not in self._values:
            raise ValueError(f"Unknown animation parameter {name!r}.")
        if not isinstance(self._values[name], kind):
            raise TypeError(f"Parameter {name!r} is not a {kind.__name__}.")

    def set_parameter(self, name: str, value: float | bool) -> None:
        if isinstance(value, bool):
            self.set_bool(name, value)
        else:
            self.set_float(name, value)

    def set_float(self, name: str, value: float) -> None:
        self._require_parameter(name, float)
        value = _number(value)
        if self._tree and self._values[name] != value:
            self._tree.cache.clear()
        self._values[name] = value

    def set_bool(self, name: str, value: bool) -> None:
        self._require_parameter(name, bool)
        if not isinstance(value, bool):
            raise TypeError("Expected a boolean animation parameter.")
        self._values[name] = value

    def set_trigger(self, name: str) -> None:
        self.graph._require_trigger(name)
        self._armed.add(name)

    def reset_trigger(self, name: str) -> None:
        self.graph._require_trigger(name)
        self._armed.discard(name)

    def is_trigger_set(self, name: str) -> bool:
        self.graph._require_trigger(name)
        return name in self._armed

    @property
    def state(self) -> str:
        return self._current.name

    @property
    def previous_state(self) -> str | None:
        return self._previous.name if self._previous is not None else None

    @property
    def sync_group(self) -> SyncGroup | None:
        """The group driving the current state, including a grouped tree."""
        return self._group

    @property
    def current_marker(self) -> str | None:
        """Start of the active reference interval, including loop wrap."""
        if self._group is not None:
            return self._group._previous(self.phase)
        return None

    @property
    def duration(self) -> float | None:
        return self._current.duration

    @property
    def phase(self) -> float:
        return self.time / self.duration if self.duration else 0.0

    @property
    def is_transitioning(self) -> bool:
        return self._previous is not None

    @property
    def is_playing(self) -> bool:
        if self._stopped or self.paused:
            return False
        return not self.finished or (
            self.automatic and self._current.next_state is not None
        )

    def reset(self) -> None:
        """Restore the initial state and defaults, including clear triggers."""
        self._current = self.graph.require(self.graph.initial)
        self._group = self.graph._sync.get(self.state)
        self._primed = False
        self.crossed_markers: tuple[str, ...] = ()
        self._rules = self.graph._outgoing.get(self.state, ())
        self._values.update(self.graph._defaults)
        if self._tree:
            self._tree.cache.clear()
        self._armed.clear()
        self._manual = False
        self._previous = self._last = None
        self._motion = None
        if self._history is not None:
            self._history.dt = 0.0
        self._stopped = self.paused = self.finished = False
        self.time = 0.0
        self.transition_weight = 1.0

    def stop(self) -> None:
        self.reset()
        self._stopped = True

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def play(
        self, name: str, *, fade: float | None = None, restart: bool = False
    ) -> None:
        """Request a state. Interruptions start from the last pre-IK pose."""
        state = self.graph.require(name)
        if fade is not None:
            _seconds(fade)
        if state is not self._current or restart or self._stopped:
            self._enter(state, fade, restart)
        self._manual = True

    def _pose(self, state: AnimationState, time: float) -> SkeletonPose:
        group = self.graph._sync.get(state.name)
        if group and state.name in group.markers:
            phase = group._map(state.name, time / state.duration)
            time = phase * state.duration
        return self._sample(state.name, time)

    def _enter(
        self,
        state: AnimationState,
        fade: float | None = None,
        restart: bool = False,
    ) -> None:
        name = state.name
        group = self.graph._sync.get(name)
        carry = (
            group is not None
            and group is self._group
            and not restart
            and not self._stopped
        )
        start = self.phase * state.duration if carry else 0.0
        rule = self.graph._edges.get((self.state, name), self.graph._default)
        duration = rule.duration if fade is None else fade
        self._motion = None
        if self._stopped:
            duration = 0.0
        if duration:
            self._live = (
                rule.source == "live"
                and not self.is_transitioning
                and state is not self._current
            )
            if not self._live:
                pose = self._last
                if pose is None and self._previous is not None:
                    # Two live requests arrived before the very first tick.
                    pose = self._pose(self._previous, self._old_time)
                elif pose is None:
                    pose = self._pose(self._current, self.time)
                self._snapshot.blend(pose, pose, 1)
                self._last = self._snapshot
                if rule.source == "inertial" and self.inertialization_enabled:
                    self._motion = self._history.capture(
                        self._snapshot, duration
                    )
            self._previous = self._current
            self._sync_live = carry
            self._old_time = self.time
            self._fade_duration = duration
            self._fade_time = 0.0
            self._curve = rule.curve
            self.transition_weight = 0.0
        else:
            self._previous = self._last = None
            if self._history is not None:
                self._history.dt = 0.0
            self.transition_weight = 1.0
        self._current = state
        self._group = group
        self._primed = carry and self._primed
        self.crossed_markers = ()
        self._rules = self.graph._outgoing.get(name, ())
        self.time = start
        self._stopped = self.paused = self.finished = False

    def _evaluate(self) -> None:
        for rule in self._rules:
            trigger = rule.trigger
            if trigger is not None and trigger not in self._armed:
                continue
            test = rule.condition
            if test is not None and not test(self._parameters):
                continue
            self._enter(self.graph.require(rule.end))
            if trigger is not None:
                self._armed.remove(trigger)
            return
        if self.finished and self._current.next_state is not None:
            self._enter(self.graph.require(self._current.next_state))

    @staticmethod
    def _advance(state, time, dt, phase):
        duration = state.duration
        if duration is None:
            return time + dt * state.speed
        if state.loop and phase is not None:
            return duration * (phase % 1.0)
        elapsed = time + dt * state.speed
        if state.loop and duration:
            elapsed %= duration
        if elapsed >= duration * (1.0 - 1e-12):
            return 0.0 if state.loop else duration
        return elapsed

    def tick(
        self, dt: float, *, phase: float | None = None, apply: bool = True
    ) -> SkeletonPose | None:
        """Select at most one automatic transition, then advance in seconds.

        A manual play request takes precedence. Phase drives looping clips.
        With apply=False the caller can run IK before a single pose write.
        The returned pose is borrowed and must be treated as read-only.
        """
        _seconds(dt)
        if phase is not None and not isfinite(phase):
            raise ValueError("Animation phase must be finite.")
        self.crossed_markers = ()
        if self._stopped or self.paused:
            return self._last
        if self._manual:
            self._manual = False
        elif self.automatic and (self._rules or self.finished):
            self._evaluate()
        if self.finished:
            if self._history is not None:
                self._history.dt = 0.0
            return self._last
        # Save before a tree, a sampler or the blend reuses the last pose.
        if self._history is not None:
            if self.inertialization_enabled:
                self._history.remember(self._last, dt)
            else:
                self._history.dt = 0.0
        before = self.time
        self.time = self._advance(self._current, before, dt, phase)
        if self._group is not None:
            # An externally supplied initial position is a seek, not a step.
            if phase is None or self._primed:
                length = self.duration
                lap = phase is None and dt * self._current.speed >= length
                self.crossed_markers = self._group._crossed(
                    before / length, self.time / length, lap
                )
            self._primed = True
        pose = self._pose(self._current, self.time)
        if self._previous is not None:
            self._fade_time += dt
            t = self._fade_time / self._fade_duration
            # Accumulated fractional steps may end just shy of one.
            if t >= 1.0 - 1e-12:
                self._previous = None
                self._motion = None
                self.transition_weight = 1.0
            else:
                weight = t if self._curve == "linear" else t * t * (3 - 2 * t)
                self.transition_weight = weight
                start = self._snapshot
                if self._live:
                    if self._tree:
                        # Both states can reuse the same leaf or tree pose.
                        self._mix.blend(pose, pose, 1)
                        pose = self._mix
                    source_phase = self.phase if self._sync_live else phase
                    self._old_time = self._advance(
                        self._previous, self._old_time, dt, source_phase
                    )
                    start = self._pose(self._previous, self._old_time)
                self._mix.blend(start, pose, weight)
                if self._motion is not None:
                    carry_velocity(self._mix, self._motion, self._fade_time)
                pose = self._mix
        self._last = pose
        if not self._current.loop and not self.is_transitioning:
            self.finished = self.time == self.duration
        if apply:
            pose.apply(self.model)
        return pose
