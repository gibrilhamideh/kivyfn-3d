"""Immutable graphics policy. Each scene chooses how to apply its budget."""

from __future__ import annotations

from dataclasses import dataclass, replace

_PRESETS = {
    # Shadow edge, LOD bias, particle density, FXAA, planar mirrors, decals.
    "low": (0, 0.55, 0.35, False, False, False),
    "medium": (1024, 0.8, 0.65, True, False, True),
    "high": (2048, 1.0, 1.0, True, True, True),
    "ultra": (4096, 1.35, 1.5, True, True, True),
}


@dataclass(frozen=True, slots=True)
class QualitySettings:
    """Per-scene starting values independent of the graphics context."""

    shadow_size: int = 2048
    lod_bias: float = 1.0
    particle_scale: float = 1.0
    fxaa: bool = True
    planar_reflections: bool = True
    decals: bool = True

    def __post_init__(self):
        size = self.shadow_size
        if type(size) is not int or size not in (0, 512, 1024, 2048, 4096):
            raise ValueError("Use shadow size 0, 512, 1024, 2048 or 4096.")
        for value in (self.lod_bias, self.particle_scale):
            if type(value) not in (int, float) or not 0.25 <= value <= 2:
                raise ValueError("Expected a scale between 0.25 and 2.")
        for flag in (self.fxaa, self.planar_reflections, self.decals):
            if type(flag) is not bool:
                raise TypeError("Expected boolean feature flags.")

    @classmethod
    def preset(cls, name="high", **overrides):
        """Select a known baseline and apply explicit feature overrides."""
        if not isinstance(name, str) or name not in _PRESETS:
            raise ValueError("Expected low, medium, high or ultra.")
        return replace(cls(*_PRESETS[name]), **overrides)

    def shadow_sizes(self, limit: int) -> tuple[int, ...]:
        """Candidate map edges, largest first. Empty means no shadow pass."""
        if type(limit) is not int or limit < 0:
            raise ValueError("Expected a nonnegative device limit.")
        edge = min(self.shadow_size, limit)
        return tuple(n for n in (4096, 2048, 1024, 512) if n <= edge)

    def particle_budget(self, count: int) -> int:
        """Scale a nonnegative allocation while preserving nonempty pools."""
        if type(count) is not int or count < 0:
            raise ValueError("Expected a nonnegative particle count.")
        return max(1, round(count * self.particle_scale)) if count else 0
