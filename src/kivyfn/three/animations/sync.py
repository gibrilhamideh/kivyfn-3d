"""Cyclic timing maps for looping animations sharing named markers."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .blend import _name, _number


def _track(markers):
    result = {}
    for label, value in markers.items():
        phase = _number(value)
        if not 0 <= phase < 1:
            raise ValueError("Marker phases must be in [0, 1).")
        result[_name(label)] = phase
    if len(set(result.values())) != len(result):
        raise ValueError("Marker phases on a clip must be distinct.")
    return MappingProxyType(result)


@dataclass(frozen=True, slots=True)
class SyncGroup:
    """Map reference phase to matching intervals on other looping clips."""

    name: str
    reference: str
    markers: Mapping[str, Mapping[str, float]]
    _labels: tuple[str, ...] = field(init=False, repr=False)
    _keys: tuple[float, ...] = field(init=False, repr=False)
    _segments: Mapping = field(init=False, repr=False)

    def __post_init__(self):
        _name(self.name)
        _name(self.reference)
        tracks = {_name(k): _track(v) for k, v in self.markers.items()}
        if self.reference not in tracks:
            raise ValueError("Missing reference track in sync group.")
        base = tracks[self.reference]
        labels = tuple(sorted(base, key=base.get))
        keys = tuple(base[label] for label in labels)
        segments = {}
        for member, track in tracks.items():
            if track.keys() != base.keys():
                raise ValueError("All tracks need the same marker names.")
            order = tuple(sorted(track, key=track.get))
            if labels:
                start = order.index(labels[0])
                if order[start:] + order[:start] != labels:
                    raise ValueError(
                        "Markers must have the same cyclic order."
                    )
            spans = []
            for i, label in enumerate(labels):
                # The last interval continues across the loop seam.
                j = (i + 1) % len(keys)
                width = (keys[j] - keys[i]) % 1.0 or 1.0
                length = (track[labels[j]] - track[label]) % 1.0 or 1.0
                spans.append((track[label], length / width))
            segments[member] = tuple(spans)
        object.__setattr__(self, "markers", MappingProxyType(tracks))
        object.__setattr__(self, "_labels", labels)
        object.__setattr__(self, "_keys", keys)
        object.__setattr__(self, "_segments", MappingProxyType(segments))

    def phase_for(self, member: str, phase: float) -> float:
        """Convert normalized reference phase to the named clip's phase."""
        if member not in self.markers:
            raise ValueError(f"Unknown sync group member {member!r}.")
        return self._map(member, _number(phase) % 1.0)

    def _map(self, member, phase):
        if member == self.reference or not self._keys:
            return phase
        i = bisect_right(self._keys, phase) - 1
        offset, rate = self._segments[member][i]
        elapsed = (phase - self._keys[i]) % 1.0
        return (offset + elapsed * rate) % 1.0

    def _previous(self, phase):
        if self._keys:
            return self._labels[bisect_right(self._keys, phase + 1e-12) - 1]
        return None

    def _crossed(self, before, after, full_cycle):
        # Forward motion, open at the start and closed at the end.
        # Coalesce repeated laps so even a long stall has a bounded cost.
        if not self._keys:
            return ()
        start = bisect_right(self._keys, before + 1e-12)
        if full_cycle:
            return self._labels[start:] + self._labels[:start]
        end = bisect_right(self._keys, after + 1e-12)
        if after < before - 1e-12:
            return self._labels[start:] + self._labels[:end]
        return self._labels[start:end]
