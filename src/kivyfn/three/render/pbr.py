"""Opt-in glTF metallic-roughness lighting for opaque and masked surfaces."""

from typing import ClassVar

from kivyfn.three.paths import THREE_SHADER_PATH

from .config import TEXTURE_SLOTS
from .shader import Shader


class PBRShader(Shader):
    """Single directional light, linear lighting and sRGB output.

    Set lighting with stage.apply_uniform(). Light direction follows the
    rays. Factors are linear. Color and emission textures are sRGB. Normal
    maps require v_uv and v_tangent, including the handedness component.
    """

    texture_slots: ClassVar[dict[str, int]] = {
        name: TEXTURE_SLOTS[name]
        for name in (
            "base_color_texture",
            "normal_texture",
            "emissive_texture",
            "metallic_roughness_texture",
            "occlusion_texture",
        )
    }

    def __init__(self, *, vertex_colors: bool = False, **kwargs):
        self._flags = "#define KIVYFN_VERTEX_COLORS\n" if vertex_colors else ""
        super().__init__("pbr", THREE_SHADER_PATH / "lit/pbr", **kwargs)

    @property
    def vertex_source(self) -> str:
        return self._flags + super().vertex_source

    @property
    def fragment_source(self) -> str:
        return self._flags + super().fragment_source

    @property
    def fragment_library(self) -> str:
        """PBR functions without main, for a custom linear lighting pass."""
        prefix = "#define KIVYFN_CUSTOM_FRAGMENT\n"
        return prefix + self._flags + super().fragment_source + "\n"

    def environment_source(self, source: str) -> str:
        marker = "#pragma kivyfn environment"
        if source.count(marker) != 1:
            raise ValueError("Expected one environment pragma.")
        path = self.paths[1].with_name("environment.frag")
        return source.replace(marker, path.read_text(encoding="utf-8"))

    @property
    def default_uniforms(self):
        return {
            "light_direction": [0.35, -0.8, -0.5],
            "light_color": [1.0, 1.0, 1.0],
            "light_intensity": 3.0,
            "ambient_color": [0.12, 0.12, 0.12],
            "sky_specular": [0.0, 0.0, 0.0],
        }
