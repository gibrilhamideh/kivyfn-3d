"""Developer-authored levels of detail for rigid instanced models."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING

from kivyfn.three.assets.instanced_model import InstancedModel3D
from kivyfn.three.graphics.capabilities import get_graphics_capabilities

if TYPE_CHECKING:
    from kivyfn.three.assets.geometry import Geometry
    from kivyfn.three.assets.instanced_mesh import InstancedMesh3D
    from kivyfn.three.assets.material import Material
    from kivyfn.three.parsers.glb import GlbBlueprint, GlbScene
    from kivyfn.three.parsers.obj import ObjBlueprint


def _number(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    if not isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return float(value)


@dataclass(frozen=True, slots=True)
class LOD:
    """One rigid blueprint and its minimum fraction of viewport height."""

    screen_height: float
    blueprint: GlbBlueprint | ObjBlueprint
    scene: int | GlbScene | None = None

    def __post_init__(self) -> None:
        height = _number("screen_height", self.screen_height)
        if not 0 <= height <= 1:
            raise ValueError("screen_height must be between 0 and 1.")
        object.__setattr__(self, "screen_height", height)

    @classmethod
    def from_mesh(
        cls, screen_height: float, geometry: Geometry, material: Material
    ) -> LOD:
        """Use a single mesh with its pivot at the group's local origin."""
        from kivyfn.three.parsers.obj import ObjAsset, ObjBlueprint

        mesh = ObjAsset("mesh", geometry, material)
        return cls(screen_height, ObjBlueprint({"mesh": mesh}))


class LODGroup3D(InstancedModel3D):
    """One handle per copy, with independent detail selection per stage.

    List levels from finest to coarsest, ending at zero. A stage bias below
    one favors cheaper geometry. Hysteresis is relative to each boundary.
    A positive fade_width replaces hysteresis on compatible screen stages
    with a dithered transition extending that fraction either side.
    """

    def __init__(
        self,
        levels: Iterable[LOD],
        name: str = "",
        *,
        hysteresis: float = 0.08,
        fade_width: float = 0.0,
        stage_lod_bias: Mapping[str, float] | None = None,
        tags: set[str] | None = None,
        new_material: bool = True,
        frustum_culling: bool = False,
        cell_size: float | None = None,
        culling_margin: float = 0.0,
        **kwargs,
    ) -> None:
        from kivyfn.three.assets.model_parts import build_parts

        self._levels = tuple(levels)
        if not all(isinstance(level, LOD) for level in self._levels):
            raise TypeError("Expected LOD entries.")
        if len(self._levels) < 2 or self._levels[-1].screen_height != 0:
            raise ValueError("Supply at least two levels ending at 0.")
        for a, b in zip(self._levels, self._levels[1:]):
            if a.screen_height <= b.screen_height:
                raise ValueError("LOD thresholds must strictly decrease.")
        self._hysteresis = _number("hysteresis", hysteresis)
        if not 0 <= self._hysteresis < 1:
            raise ValueError("hysteresis must be in [0, 1).")
        self._fade_width = _number("fade_width", fade_width)
        if not 0 <= self._fade_width < 1:
            raise ValueError("fade_width must be in [0, 1).")

        self._lod_bias = 1.0
        biases = {}
        if stage_lod_bias is not None:
            if not isinstance(stage_lod_bias, Mapping):
                raise TypeError("stage_lod_bias must map stage names to bias.")
            for stage, value in stage_lod_bias.items():
                if not isinstance(stage, str) or not stage:
                    raise ValueError("Expected a nonempty stage name.")
                biases[stage] = _number("LOD bias", value)
                if biases[stage] <= 0:
                    raise ValueError("LOD bias must be positive.")
        self._stage_lod_bias = MappingProxyType(biases)

        get_graphics_capabilities().require_instancing()
        parts = tuple(
            build_parts(
                level.blueprint, level.scene, new_material=new_material
            )
            for level in self._levels
        )
        self._init_model(
            parts,
            name,
            tags,
            frustum_culling,
            cell_size,
            culling_margin,
            lod=self,
            **kwargs,
        )

    @property
    def levels(self) -> tuple[LOD, ...]:
        return self._levels

    @property
    def level_count(self) -> int:
        return len(self._levels)

    def level_parts(self, level: int) -> tuple[InstancedMesh3D, ...]:
        if not 0 <= level < self.level_count:
            raise IndexError("LOD level out of range.")
        return tuple(p for p in self.parts if p.lod_level == level)

    @property
    def hysteresis(self) -> float:
        return self._hysteresis

    @property
    def fade_width(self) -> float:
        """Relative half-width of each screen fade, or zero to switch."""
        return self._fade_width

    @property
    def lod_bias(self) -> float:
        """Live multiplier for every stage's configured detail bias."""
        return self._lod_bias

    @lod_bias.setter
    def lod_bias(self, value: float) -> None:
        bias = _number("LOD bias", value)
        if bias <= 0:
            raise ValueError("LOD bias must be positive.")
        self._lod_bias = bias

    @property
    def stage_lod_bias(self) -> Mapping[str, float]:
        return self._stage_lod_bias
