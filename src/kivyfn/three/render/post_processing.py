"""Shareable full-screen effects. GPU resources belong to the screen stage."""

from dataclasses import dataclass

from kivyfn.three.paths import THREE_SHADER_PATH


@dataclass(frozen=True, slots=True)
class PostProcessEffect:
    """Filter texture0 with tex_coord0 and the two-component texel_size."""

    fragment_source: str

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
