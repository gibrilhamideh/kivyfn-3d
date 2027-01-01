"""Scene-wide wind and a local, moving contact volume for foliage."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite, tau
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kivyfn.three.math.vector import Vector3

    from .stage import RenderStage

_UNIFORMS = ("wind_flow", "wind_contact", "wind_trail")


def copy_wind(receiver: RenderStage, caster: RenderStage) -> None:
    """A newly created shadow map needs the current pose before its draw."""
    for name in _UNIFORMS:
        value = receiver.uniforms.get(name)
        if value is not None and caster.uniforms.get(name) != value:
            caster.apply_uniform(name, value)


@dataclass(frozen=True, slots=True)
class WindZone:
    """A horizontal wind field. Direction is (x, z) in world space."""

    direction: tuple[float, float] = (1.0, 0.0)
    strength: float = 1.0
    speed: float = 1.0

    def __post_init__(self):
        x, z = self.direction
        size = hypot(x, z)
        if not isfinite(size) or size == 0:
            raise ValueError("Wind needs a finite, nonzero direction.")
        if not 0 <= self.strength <= 1:
            raise ValueError("Wind strength must be between 0 and 1.")
        if not isfinite(self.speed) or self.speed < 0:
            raise ValueError("Wind speed must be finite and nonnegative.")
        object.__setattr__(self, "direction", (x / size, z / size))

    def apply(
        self,
        stage: RenderStage,
        time: float,
        *,
        center: Vector3 | None = None,
        radius: float = 0.7,
        trail: Vector3 | None = None,
    ) -> None:
        """Sample at absolute seconds. Omit center to clear local contact."""
        if not getattr(stage.shader, "wind", False) or not stage.use_material:
            raise ValueError("Enable wind and material bindings on the stage.")
        phase = time * self.speed
        if not isfinite(phase):
            raise ValueError("Wind phase must be finite.")
        # All wave frequencies are multiples of 1/20 radian per second.
        flow = [*self.direction, float(self.strength), phase % (20 * tau)]
        contact = tail = [0.0] * 4
        if center is not None:
            if not isfinite(radius) or radius <= 0:
                raise ValueError("Contact radius must be finite and positive.")
            contact = [*map(float, center), 1.0 / radius]
            if len(contact) != 4 or not all(map(isfinite, contact)):
                raise ValueError("Expected three finite contact coordinates.")
            if trail is not None:
                delta = trail - center
                length = delta.dot(delta)
                if not isfinite(length):
                    raise ValueError("Trail coordinates must be finite.")
                if length > 1e-8:
                    tail = [*map(float, delta), 1.0 / length]
        elif trail is not None:
            raise ValueError("A trail requires a contact center.")
        for name, value in zip(_UNIFORMS, (flow, contact, tail)):
            if stage.uniforms.get(name) != value:
                stage.apply_uniform(name, value)
        shadow = stage.shadow_map
        if shadow is not None and shadow.stage is not None:
            copy_wind(stage, shadow.stage)
