"""Shareable full-screen effects. GPU resources belong to the screen stage."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from kivyfn.three.assets.water import WaterBody
from kivyfn.three.math._validation import number
from kivyfn.three.paths import THREE_SHADER_PATH

from .wetness import RainRings, RippleField

_SSAO_SAMPLES = {"low": 8, "medium": 12, "high": 16, "ultra": 24}
_BLOOM_LEVELS = {"low": 2, "medium": 3, "high": 4, "ultra": 5}


@dataclass(frozen=True, slots=True)
class PostProcessEffect:
    """Filter texture0 with tex_coord0 and the two-component texel_size."""

    fragment_source: str

    @property
    def passes(self) -> int:
        """Number of post-processing draws made by this effect."""
        return 1

    def __post_init__(self) -> None:
        if not isinstance(self.fragment_source, str):
            raise TypeError("A fragment shader must be a string.")
        if not self.fragment_source.strip():
            raise ValueError("A fragment shader cannot be empty.")


class FXAA(PostProcessEffect):
    """Fast approximate anti-aliasing for a screen stage."""

    __slots__ = ()

    def __init__(self) -> None:
        path = THREE_SHADER_PATH / "post/fxaa.frag"
        super().__init__(path.read_text(encoding="utf-8"))


@dataclass(frozen=True, slots=True)
class SSAO(PostProcessEffect):
    """Depth-based screen-space ambient occlusion, before color filters.

    Radius uses scene units. Bias is a cosine threshold above the local
    tangent plane. Zero intensity leaves the captured color unchanged.
    Low and medium use a single pass. High (default) and ultra add
    a depth-aware spatial filter without storing previous frames.
    """

    fragment_source: str = field(init=False, repr=False)
    radius: float = 0.65
    intensity: float = 1.25
    bias: float = 0.035
    quality: str = "high"

    @property
    def samples(self) -> int:
        """Occlusion samples, excluding the center and normal taps."""
        return _SSAO_SAMPLES[self.quality]

    @property
    def passes(self) -> int:
        return 2 if self.quality in ("high", "ultra") else 1

    def __post_init__(self) -> None:
        if number(self.radius) <= 0:
            raise ValueError("SSAO radius must be positive.")
        if number(self.intensity) < 0:
            raise ValueError("SSAO intensity cannot be negative.")
        if not 0 <= number(self.bias) < 1:
            raise ValueError("SSAO bias must be in [0, 1).")
        if not isinstance(self.quality, str):
            raise TypeError("SSAO quality must be a string.")
        if self.quality not in _SSAO_SAMPLES:
            raise ValueError("Choose low, medium, high or ultra for SSAO.")
        path = THREE_SHADER_PATH / "post/ssao.frag"
        # Static loop bounds let small GPUs compile only the chosen tier.
        defines = f"#define AO_PAIRS {self.samples // 2}\n"
        if self.passes == 2:
            defines += "#define AO_FILTERED 1\n"
        source = defines + path.read_text(encoding="utf-8")
        object.__setattr__(self, "fragment_source", source)


@dataclass(frozen=True, slots=True)
class Bloom(PostProcessEffect):
    """Local glow from bright pixels in the captured display-range color.

    Threshold selects highlights. Radius controls the contribution from
    broader scales. Quality chooses how many half-size steps to build.
    A zero intensity preserves the input. Remove the effect to skip work.
    """

    fragment_source: str = field(init=False, repr=False)
    intensity: float = 0.8
    threshold: float = 0.8
    radius: float = 1.0
    quality: str = "high"

    @property
    def levels(self) -> int:
        return _BLOOM_LEVELS[self.quality]

    @property
    def passes(self) -> int:
        return self.levels * 2

    def __post_init__(self) -> None:
        if not 0 <= number(self.intensity) <= 4:
            raise ValueError("Bloom intensity must be in [0, 4].")
        if not 0 <= number(self.threshold) <= 1:
            raise ValueError("Bloom threshold must be in [0, 1].")
        if not 0.25 <= number(self.radius) <= 3:
            raise ValueError("Bloom radius must be in [0.25, 3].")
        if not isinstance(self.quality, str):
            raise TypeError("Bloom quality must be a string.")
        if self.quality not in _BLOOM_LEVELS:
            raise ValueError("Choose low, medium, high or ultra for Bloom.")
        path = THREE_SHADER_PATH / "post/bloom.frag"
        source = path.read_text(encoding="utf-8")
        object.__setattr__(self, "fragment_source", source)


_TIERS = ("low", "medium", "high", "ultra")


def _tier(quality: str) -> int:
    if not isinstance(quality, str):
        raise TypeError("Effect quality must be a string.")
    if quality not in _TIERS:
        raise ValueError("Choose low, medium, high or ultra for quality.")
    return _TIERS.index(quality)


def _shader(effect, filename, directive, value):
    path = THREE_SHADER_PATH / "post" / filename
    source = f"#define {directive} {value}\n" + path.read_text("utf-8")
    object.__setattr__(effect, "fragment_source", source)


@dataclass(frozen=True, slots=True)
class DepthOfField(PostProcessEffect):
    """Keep a band in focus around a positive axial camera distance.

    Focus range is the half-width in scene units, radius the maximum
    circle of confusion in pixels. A zero radius preserves the input.
    """

    fragment_source: str = field(init=False, repr=False)
    focus_distance: float = 5.0
    focus_range: float = 2.0
    radius: float = 6.0
    quality: str = "high"

    @property
    def samples(self) -> int:
        return (8, 12, 16, 24)[_tier(self.quality)]

    def __post_init__(self) -> None:
        if number(self.focus_distance) <= 0:
            raise ValueError("Focus distance must be positive.")
        if number(self.focus_range) < 0:
            raise ValueError("Focus range cannot be negative.")
        if not 0 <= number(self.radius) <= 32:
            raise ValueError("Depth of field radius must be in [0, 32].")
        _shader(self, "dof.frag", "DOF_SAMPLES", self.samples)


@dataclass(frozen=True, slots=True)
class MotionBlur(PostProcessEffect):
    """Integrate a fraction of inter-frame displacement in screen pixels."""

    fragment_source: str = field(init=False, repr=False)
    strength: float = 0.5
    max_radius: float = 24.0
    quality: str = "high"

    @property
    def samples(self) -> int:
        return (5, 7, 11, 15)[_tier(self.quality)]

    def __post_init__(self) -> None:
        if not 0 <= number(self.strength) <= 2:
            raise ValueError("Motion blur strength must be in [0, 2].")
        if not 0 <= number(self.max_radius) <= 64:
            raise ValueError("Motion blur radius must be in [0, 64].")
        _shader(self, "motion_blur.frag", "BLUR_SAMPLES", self.samples)


@dataclass(frozen=True, slots=True)
class TAA(PostProcessEffect):
    """Temporal anti-aliasing. Blend limits the retained history weight."""

    fragment_source: str = field(init=False, repr=False)
    blend: float = 0.9
    quality: str = "high"

    @property
    def phases(self) -> int:
        return (4, 8, 12, 16)[_tier(self.quality)]

    def __post_init__(self) -> None:
        if not 0 <= number(self.blend) <= 0.98:
            raise ValueError("TAA blend must be in [0, 0.98].")
        _shader(self, "taa.frag", "TAA_TIER", _tier(self.quality))


class WaterState:
    """Animation and optional planar reflection shared by water tiers."""

    def __init__(self):
        self.time = 0.0
        self.ripples = RippleField(capacity=8, lifetime=1.25)
        self.rain = RainRings()
        self.reflection = None
        self.overcast = 0.0
        self.sun = (0.36, 0.81, -0.46)

    def tick(self, dt):
        dt = number(dt)
        if dt < 0:
            raise ValueError("Water time cannot run backwards.")
        self.time += dt
        self.ripples.tick(dt)
        self.rain.tick(dt)


@dataclass(frozen=True, slots=True)
class WaterSurface(PostProcessEffect):
    """Intersect camera rays with a bounded surface and the scene depth.

    Install after SSAO/TAA and before lens blur and Bloom. Tick state
    once per simulation frame, including when sharing a view across eyes.
    """

    fragment_source: str = field(init=False, repr=False)
    body: WaterBody
    quality: str = "high"
    waves: float = 0.065
    absorption: float = 1.0
    foam: float = 1.0
    refraction: bool = True
    state: WaterState = field(default_factory=WaterState, repr=False)

    def __post_init__(self):
        if not isinstance(self.body, WaterBody):
            raise TypeError("Expected a WaterBody.")
        if not isinstance(self.state, WaterState):
            raise TypeError("Expected a WaterState.")
        if type(self.refraction) is not bool:
            raise TypeError("Water refraction must be a bool.")
        if not 0 <= number(self.waves) <= 0.5:
            raise ValueError("Water wave amplitude must be in [0, 0.5].")
        if number(self.absorption) < 0 or number(self.foam) < 0:
            raise ValueError("Water absorption and foam must be nonnegative.")
        _shader(self, "water.frag", "WATER_TIER", _tier(self.quality))


TEMPORAL_EFFECTS = (MotionBlur, TAA)
DEPTH_EFFECTS = (SSAO, DepthOfField, WaterSurface, *TEMPORAL_EFFECTS)


def post_process_passes(effects: Sequence[PostProcessEffect]) -> int:
    """Count filter draws, including shared motion and final presentation."""
    count = sum(effect.passes for effect in effects)
    if any(isinstance(e, TEMPORAL_EFFECTS) for e in effects):
        count += 1
        if isinstance(effects[-1], TAA):
            # A final temporal resolve needs its own persistent output.
            count += 1
    return count
